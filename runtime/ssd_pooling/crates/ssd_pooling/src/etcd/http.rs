// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Async HTTP/1.1 JSON client for the etcd v3 gRPC gateway, built on hyper's legacy client.
//!
//! Runs on a tokio `current_thread` runtime (hyper-util's `TokioExecutor` uses `tokio::spawn`).
//! hyper-util's pool keeps up to eight idle keep-alive connections per replica; failures
//! advance to the next replica and recreate the pool. `/v3/watch` streams newline-delimited
//! JSON through a chunked body that is read frame by frame. Plain `http://` only (no TLS).

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::rc::Rc;
use std::time::Duration;

use http_body_util::{BodyExt, Full};
use hyper::body::Bytes;
use hyper::header::CONTENT_TYPE;
use hyper::StatusCode;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::{TokioExecutor, TokioTimer};
use serde_json::Value;
use tokio::sync::watch;
use tokio::time::timeout;

use crate::error::{Error, Result};

const IO_TIMEOUT: Duration = Duration::from_secs(3);
const WATCH_IDLE: Duration = Duration::from_secs(60);
const MAX_IDLE: usize = 8;
const MAX_BODY: usize = 16 * 1024 * 1024;

/// One parsed etcd endpoint (`http://host[:port]`).
#[derive(Debug, Clone, PartialEq, Eq)]
struct Endpoint {
    /// Host name or IPv4 address.
    host: String,
    /// TCP port (default 2379).
    port: u16,
}

/// Parse `http://host[:port][/]`; no userinfo, query, fragment, path, IPv6 or zone.
fn parse_endpoint(url: &str) -> Result<Endpoint> {
    let invalid = || Error::invalid("invalid ETCD host URL");
    let rest = url.strip_prefix("http://").ok_or_else(invalid)?;
    let rest = rest.strip_suffix('/').unwrap_or(rest);
    if rest.is_empty() || rest.contains(['/', '?', '#', '@', '%', '[', ']']) {
        return Err(invalid());
    }
    let (host, port) = match rest.split_once(':') {
        Some((h, p)) => {
            let port: u16 = p.parse().map_err(|_| invalid())?;
            if port == 0 {
                return Err(Error::invalid("invalid ETCD port"));
            }
            (h, port)
        }
        None => (rest, 2379),
    };
    if host.is_empty()
        || !host
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'.' || c == b'-' || c == b'_')
    {
        return Err(invalid());
    }
    Ok(Endpoint {
        host: host.to_owned(),
        port,
    })
}

/// Internal failure of one exchange.
struct Fail {
    msg: String,
    canceled: bool,
}

impl Fail {
    fn msg(msg: impl Into<String>) -> Self {
        Fail {
            msg: msg.into(),
            canceled: false,
        }
    }
    fn canceled() -> Self {
        Fail {
            msg: "canceled".into(),
            canceled: true,
        }
    }
    /// Render an error with its `source()` chain (hyper reports the cause only there).
    fn err(e: &(dyn std::error::Error + 'static)) -> Self {
        let mut msg = e.to_string();
        let mut src = e.source();
        while let Some(s) = src {
            msg.push_str(": ");
            msg.push_str(&s.to_string());
            src = s.source();
        }
        Fail::msg(msg)
    }
}

type Hyper = Client<HttpConnector, Full<Bytes>>;

fn new_hyper() -> Hyper {
    let mut connector = HttpConnector::new();
    connector.set_nodelay(true);
    connector.set_connect_timeout(Some(IO_TIMEOUT));
    Client::builder(TokioExecutor::new())
        .pool_max_idle_per_host(MAX_IDLE)
        .pool_timer(TokioTimer::new())
        .build(connector)
}

struct Inner {
    endpoints: Vec<Endpoint>,
    index: Cell<usize>,
    generation: Cell<u64>,
    /// Pooled hyper client; replaced on failover/cancel so stale idle connections are dropped.
    client: RefCell<Hyper>,
    /// Cancel epoch; `cancel()` bumps it and wakes every in-flight call.
    epoch: watch::Sender<u64>,
}

/// Async etcd v3 JSON gateway transport. Cheap to clone (shared state).
#[derive(Clone)]
pub struct HttpClient(Rc<Inner>);

/// Run `fut` unless the cancel epoch changes first.
async fn guarded<T>(
    cancel: &mut watch::Receiver<u64>,
    fut: impl Future<Output = std::result::Result<T, Fail>>,
) -> std::result::Result<T, Fail> {
    tokio::select! {
        r = fut => r,
        _ = cancel.changed() => Err(Fail::canceled()),
    }
}

impl HttpClient {
    /// Create a client for `hosts` (`http://host:port`); starts at a random replica.
    pub fn new(hosts: &[String]) -> Result<Self> {
        if hosts.is_empty() {
            return Err(Error::invalid("ETCD hosts must not be empty"));
        }
        let endpoints = hosts
            .iter()
            .map(|h| parse_endpoint(h))
            .collect::<Result<Vec<_>>>()?;
        let mut seed = [0u8; 8];
        let _ = getrandom::fill(&mut seed);
        let index = (u64::from_le_bytes(seed) % endpoints.len() as u64) as usize;
        Ok(HttpClient(Rc::new(Inner {
            endpoints,
            index: Cell::new(index),
            generation: Cell::new(0),
            client: RefCell::new(new_hyper()),
            epoch: watch::channel(0).0,
        })))
    }

    /// Index of the replica currently used.
    pub fn current_endpoint(&self) -> usize {
        self.0.index.get()
    }

    /// POST `body` as JSON to `path`; returns the parsed JSON reply (HTTP 200, no `error`).
    ///
    /// hyper's pool retries (once, on a fresh connection) a request that a pooled connection
    /// closed before the request was written (`retry_canceled_requests`); every other failure
    /// advances to the next replica.
    pub async fn request(&self, path: &str, body: &Value) -> Result<Value> {
        let (generation, index, client, mut cancel) = self.begin();
        let outcome = guarded(&mut cancel, self.exchange(&client, index, path, body)).await;
        outcome.map_err(|fail| self.fail(generation, index, path, &fail))
    }

    /// Open `/v3/watch`-style streaming `POST path` and feed every JSON line to `on_message`.
    ///
    /// Returns `Ok` when the server ends the stream. An error from `on_message` is returned
    /// as is and does not count as a replica failure. 60 s without data aborts the watch.
    pub(super) async fn watch<F>(&self, body: &Value, mut on_message: F) -> Result<()>
    where
        F: FnMut(&Value) -> Result<()>,
    {
        let path = "/v3/watch";
        let (generation, index, client, mut cancel) = self.begin();
        let mut consumer: Option<Error> = None;
        let outcome = guarded(
            &mut cancel,
            self.watch_stream(&client, index, path, body, &mut on_message, &mut consumer),
        )
        .await;
        outcome.map_err(|fail| match consumer {
            Some(e) => e,
            None => self.fail(generation, index, path, &fail),
        })
    }

    /// Abort every in-flight request/watch and drop idle connections. Later requests work.
    pub(super) fn cancel(&self) {
        *self.0.client.borrow_mut() = new_hyper();
        self.0.epoch.send_modify(|e| *e += 1);
    }

    fn begin(&self) -> (u64, usize, Hyper, watch::Receiver<u64>) {
        let inner = &*self.0;
        (
            inner.generation.get(),
            inner.index.get(),
            inner.client.borrow().clone(),
            inner.epoch.subscribe(),
        )
    }

    fn fail(&self, generation: u64, index: usize, path: &str, fail: &Fail) -> Error {
        if !fail.canceled {
            self.on_failure(generation);
        }
        let e = &self.0.endpoints[index];
        Error::runtime(format!(
            "ETCD http://{}:{}{path}: {}",
            e.host, e.port, fail.msg
        ))
    }

    fn on_failure(&self, generation: u64) {
        let inner = &*self.0;
        // Concurrent failures against the same replica advance only once.
        if inner.generation.get() == generation {
            inner
                .index
                .set((inner.index.get() + 1) % inner.endpoints.len());
            inner.generation.set(generation + 1);
            *inner.client.borrow_mut() = new_hyper();
        }
    }

    fn build(&self, index: usize, path: &str, body: &Value) -> std::result::Result<Req, Fail> {
        let e = &self.0.endpoints[index];
        hyper::Request::post(format!("http://{}:{}{path}", e.host, e.port))
            .header(CONTENT_TYPE, "application/json")
            .body(Full::new(Bytes::from(body.to_string())))
            .map_err(|e| Fail::err(&e))
    }

    async fn exchange(
        &self,
        client: &Hyper,
        index: usize,
        path: &str,
        body: &Value,
    ) -> std::result::Result<Value, Fail> {
        let request = self.build(index, path, body)?;
        let io = async {
            let response = client.request(request).await.map_err(|e| Fail::err(&e))?;
            let status = response.status();
            let mut incoming = response.into_body();
            let mut data = Vec::new();
            while let Some(frame) = incoming.frame().await {
                let frame = frame.map_err(|e| Fail::err(&e))?;
                if let Ok(chunk) = frame.into_data() {
                    data.extend_from_slice(&chunk);
                    if data.len() > MAX_BODY {
                        return Err(Fail::msg("ETCD response exceeds limit"));
                    }
                }
            }
            Ok((status, data))
        };
        let (status, data) = timeout(IO_TIMEOUT, io)
            .await
            .map_err(|_| Fail::msg("timed out"))??;
        if status != StatusCode::OK {
            return Err(Fail::msg(format!(
                "HTTP {}: {}",
                status.as_u16(),
                clip(&String::from_utf8_lossy(&data))
            )));
        }
        let value: Value = serde_json::from_slice(&data)
            .map_err(|e| Fail::msg(format!("invalid JSON reply: {e}")))?;
        if value.get("error").is_some() {
            return Err(Fail::msg(format!(
                "gateway error: {}",
                clip(&value.to_string())
            )));
        }
        Ok(value)
    }

    async fn watch_stream<F>(
        &self,
        client: &Hyper,
        index: usize,
        path: &str,
        body: &Value,
        on_message: &mut F,
        consumer: &mut Option<Error>,
    ) -> std::result::Result<(), Fail>
    where
        F: FnMut(&Value) -> Result<()>,
    {
        let request = self.build(index, path, body)?;
        let response = timeout(IO_TIMEOUT, client.request(request))
            .await
            .map_err(|_| Fail::msg("timed out"))?
            .map_err(|e| Fail::err(&e))?;
        if response.status() != StatusCode::OK {
            return Err(Fail::msg(format!(
                "HTTP {} while opening watch",
                response.status().as_u16()
            )));
        }
        let mut incoming = response.into_body();
        let mut pending: Vec<u8> = Vec::new();
        loop {
            let frame = match timeout(WATCH_IDLE, incoming.frame()).await {
                Ok(Some(frame)) => frame.map_err(|e| Fail::err(&e))?,
                Ok(None) => return Ok(()),
                Err(_) => return Err(Fail::msg("watch idle timeout")),
            };
            let Ok(chunk) = frame.into_data() else {
                continue;
            };
            pending.extend_from_slice(&chunk);
            if pending.len() > MAX_BODY {
                return Err(Fail::msg("ETCD watch message exceeds limit"));
            }
            while let Some(nl) = pending.iter().position(|&c| c == b'\n') {
                let line: Vec<u8> = pending.drain(..=nl).collect();
                let line = &line[..line.len() - 1];
                if line.iter().all(u8::is_ascii_whitespace) {
                    continue;
                }
                let message: Value = serde_json::from_slice(line)
                    .map_err(|e| Fail::msg(format!("invalid JSON reply: {e}")))?;
                if let Err(e) = on_message(&message) {
                    *consumer = Some(e);
                    return Err(Fail::msg("consumer failed"));
                }
            }
        }
    }
}

type Req = hyper::Request<Full<Bytes>>;

fn clip(text: &str) -> String {
    text.chars().take(512).collect()
}

/// Run a future to completion on a fresh current-thread runtime (test helper).
#[cfg(test)]
fn block_on<F: std::future::Future>(f: F) -> F::Output {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&rt, f)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn endpoints() {
        let e = parse_endpoint("http://127.0.0.1:2380/").unwrap();
        assert_eq!((e.host.as_str(), e.port), ("127.0.0.1", 2380));
        assert_eq!(parse_endpoint("http://etcd.local").unwrap().port, 2379);
        for bad in [
            "",
            "127.0.0.1:1",
            "https://h:1",
            "http://",
            "http://h:0",
            "http://h:x",
            "http://u@h:1",
            "http://h:1/p",
            "http://h:1?q",
            "http://[::1]:1",
            "http://h%41:1",
            "http://:1",
        ] {
            assert!(parse_endpoint(bad).is_err(), "{bad}");
        }
        assert!(HttpClient::new(&[]).is_err());
    }

    /// Fake server: answers every request with `{"ok":N}`; `mode` selects the behaviour.
    async fn serve(listener: TcpListener, close_after_reply: bool, accepted: Rc<Cell<u32>>) {
        loop {
            let (mut s, _) = listener.accept().await.unwrap();
            accepted.set(accepted.get() + 1);
            tokio::task::spawn_local(async move {
                let mut n = 0;
                let mut buf = vec![0u8; 4096];
                loop {
                    let r = match s.read(&mut buf).await {
                        Ok(0) | Err(_) => return,
                        Ok(r) => r,
                    };
                    assert!(buf[..r].starts_with(b"POST /x HTTP/1.1"));
                    n += 1;
                    let body = format!("{{\"ok\":{n}}}");
                    let conn = if close_after_reply {
                        "Connection: close\r\n"
                    } else {
                        ""
                    };
                    let reply = format!(
                        "HTTP/1.1 200 OK\r\n{conn}Content-Length: {}\r\n\r\n{body}",
                        body.len()
                    );
                    s.write_all(reply.as_bytes()).await.unwrap();
                    if close_after_reply {
                        return;
                    }
                }
            });
        }
    }

    #[test]
    fn keep_alive_reuse_and_close() {
        block_on(async {
            for close in [false, true] {
                let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
                let port = l.local_addr().unwrap().port();
                let accepted = Rc::new(Cell::new(0));
                tokio::task::spawn_local(serve(l, close, accepted.clone()));
                let c = HttpClient::new(&[format!("http://127.0.0.1:{port}")]).unwrap();
                for _ in 0..3 {
                    let v = c.request("/x", &serde_json::json!({})).await.unwrap();
                    assert!(v.get("ok").is_some());
                }
                assert_eq!(accepted.get(), if close { 3 } else { 1 });
            }
        });
    }

    #[test]
    fn reconnects_when_server_drops_idle_connection() {
        block_on(async {
            let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = l.local_addr().unwrap().port();
            let accepted = Rc::new(Cell::new(0));
            let a = accepted.clone();
            // Replies once with keep-alive, then closes the socket without a byte.
            tokio::task::spawn_local(async move {
                loop {
                    let (mut s, _) = l.accept().await.unwrap();
                    a.set(a.get() + 1);
                    let mut buf = vec![0u8; 4096];
                    let _ = s.read(&mut buf).await.unwrap();
                    s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
                        .await
                        .unwrap();
                    drop(s);
                }
            });
            let c = HttpClient::new(&[format!("http://127.0.0.1:{port}")]).unwrap();
            c.request("/x", &serde_json::json!({})).await.unwrap();
            tokio::time::sleep(Duration::from_millis(50)).await;
            c.request("/x", &serde_json::json!({})).await.unwrap();
            assert_eq!(accepted.get(), 2);
        });
    }

    #[test]
    fn http_errors_and_failover() {
        block_on(async {
            let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = l.local_addr().unwrap().port();
            tokio::task::spawn_local(async move {
                loop {
                    let (mut s, _) = l.accept().await.unwrap();
                    let mut buf = vec![0u8; 4096];
                    let _ = s.read(&mut buf).await;
                    s.write_all(
                        b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\n\r\nnope",
                    )
                    .await
                    .unwrap();
                }
            });
            let dead = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let dead_port = dead.local_addr().unwrap().port();
            drop(dead);
            let c = HttpClient::new(&[
                format!("http://127.0.0.1:{port}"),
                format!("http://127.0.0.1:{dead_port}"),
            ])
            .unwrap();
            let before = c.current_endpoint();
            let e = c
                .request("/x", &serde_json::json!({}))
                .await
                .unwrap_err()
                .to_string();
            assert!(e.contains("/x"), "{e}");
            if before == 0 {
                assert!(e.contains("HTTP 503: nope"), "{e}");
            }
            assert_ne!(c.current_endpoint(), before);
        });
    }

    #[test]
    fn watch_streams_chunks_and_consumer_error_keeps_replica() {
        block_on(async {
            let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = l.local_addr().unwrap().port();
            tokio::task::spawn_local(async move {
                loop {
                    let (mut s, _) = l.accept().await.unwrap();
                    let mut buf = vec![0u8; 4096];
                    let _ = s.read(&mut buf).await;
                    s.write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
                        .await
                        .unwrap();
                    // One message split over two chunks, then a second message.
                    s.write_all(b"5\r\n{\"a\":\r\n").await.unwrap();
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    s.write_all(b"4\r\n1}\n{\r\n").await.unwrap();
                    s.write_all(b"6\r\n\"b\":2}\r\n").await.unwrap();
                    s.write_all(b"1\r\n\n\r\n0\r\n\r\n").await.unwrap();
                }
            });
            let c = HttpClient::new(&[format!("http://127.0.0.1:{port}")]).unwrap();
            let mut seen = Vec::new();
            c.watch(&serde_json::json!({}), |m| {
                seen.push(m.to_string());
                Ok(())
            })
            .await
            .unwrap();
            assert_eq!(seen, ["{\"a\":1}", "{\"b\":2}"]);
            let err = c
                .watch(&serde_json::json!({}), |_| Err(Error::runtime("boom")))
                .await
                .unwrap_err();
            assert_eq!(err.to_string(), "boom");
        });
    }

    #[test]
    fn cancel_aborts_request() {
        block_on(async {
            let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = l.local_addr().unwrap().port();
            tokio::task::spawn_local(async move {
                let (_s, _) = l.accept().await.unwrap();
                tokio::time::sleep(Duration::from_secs(30)).await;
            });
            let c = HttpClient::new(&[format!("http://127.0.0.1:{port}")]).unwrap();
            let c2 = c.clone();
            tokio::task::spawn_local(async move {
                tokio::time::sleep(Duration::from_millis(50)).await;
                c2.cancel();
            });
            let start = std::time::Instant::now();
            let e = c.request("/x", &serde_json::json!({})).await.unwrap_err();
            assert!(e.to_string().contains("canceled"));
            assert!(start.elapsed() < Duration::from_secs(2));
        });
    }
}
