// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! PyTorch TCPStore wire client: the `VALIDATE` and `COMPARE_SET` subset.
//!
//! Empty `expected`/`desired` reads a key without waiting for its creation (a missing key
//! becomes an empty value). Values are limited to 16 MiB. The three-second deadline is re-armed
//! on every progress (connect, each written slice, each reply part), so it bounds a stall, not
//! the duration of a large batch. Validated connections are kept (`TCP_NODELAY`) in a small idle
//! pool (at most 8) and lent to one exchange at a time; failed connections are dropped. When a
//! parked connection fails the whole idle pool is dropped, and if that happened before any reply
//! byte the exchange is resent once on a fresh connection. Timeouts are never retried.
//!
//! All state is single-threaded (`Cell`/`RefCell`): the transport lives on the agent thread.

use std::cell::{Cell, RefCell};
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::time::Duration;

use thiserror::Error as ThisError;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::time::Instant;

use crate::error::Error;

/// `VALIDATE` command byte.
const CMD_VALIDATE: u8 = 0;
/// `COMPARE_SET` command byte.
const CMD_COMPARE_SET: u8 = 2;
/// Magic number following `VALIDATE`.
const VALIDATE_MAGIC: u32 = 0x3C85_F7CE;
/// Largest key/value/reply.
const VALUE_LIMIT: usize = 16 * 1024 * 1024;
const MAX_IDLE: usize = 8;
const MAX_BATCH: usize = 512;
const MAX_BATCH_BYTES: usize = 4 << 20;
const IO_SLICE: usize = 1 << 20;
const TIMEOUT: Duration = Duration::from_secs(3);

/// Transport failure.
#[derive(Debug, ThisError)]
#[doc(hidden)] // test support
pub enum TransportError {
    /// Invalid configuration or request.
    #[error("{0}")]
    Invalid(String),
    /// No progress for three seconds.
    #[error("TCPStore request timed out")]
    Timeout,
    /// Socket failure.
    #[error("TCPStore I/O error: {0}")]
    Io(#[from] io::Error),
    /// The server sent something unexpected.
    #[error("{0}")]
    Protocol(String),
}

impl From<TransportError> for Error {
    fn from(e: TransportError) -> Self {
        match e {
            TransportError::Invalid(m) => Error::InvalidArgument(m),
            e => Error::Runtime(e.to_string()),
        }
    }
}

/// One compare-and-set request.
#[derive(Debug, Clone, PartialEq, Eq)]
#[doc(hidden)] // test support
pub struct CasRequest {
    /// Key (the wire adds a leading `/`).
    pub key: String,
    /// Expected current value (empty: read).
    pub expected: String,
    /// New value (empty: read).
    pub desired: String,
}

impl CasRequest {
    /// A read (`compare_set(key, "", "")`).
    pub fn read(key: String) -> Self {
        CasRequest {
            key,
            expected: String::new(),
            desired: String::new(),
        }
    }

    /// Request bytes of one wire command.
    fn wire_size(&self) -> usize {
        self.key.len() + 1 + self.expected.len() + self.desired.len() + 3 * 8 + 1
    }
}

/// Append the `VALIDATE` command.
fn encode_validate(out: &mut Vec<u8>) {
    out.push(CMD_VALIDATE);
    out.extend_from_slice(&VALIDATE_MAGIC.to_le_bytes());
}

fn encode_bytes(out: &mut Vec<u8>, value: &[u8]) -> Result<(), TransportError> {
    if value.len() > VALUE_LIMIT {
        return Err(TransportError::Invalid(
            "TCPStore value exceeds 16 MiB".into(),
        ));
    }
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value);
    Ok(())
}

/// Append one `COMPARE_SET` command (the key gets the wire-level `/` prefix).
fn encode_compare_set(out: &mut Vec<u8>, request: &CasRequest) -> Result<(), TransportError> {
    out.push(CMD_COMPARE_SET);
    let mut key = Vec::with_capacity(request.key.len() + 1);
    key.push(b'/');
    key.extend_from_slice(request.key.as_bytes());
    encode_bytes(out, &key)?;
    encode_bytes(out, request.expected.as_bytes())?;
    encode_bytes(out, request.desired.as_bytes())
}

/// Validate a reply length prefix.
fn decode_reply_length(prefix: [u8; 8]) -> Result<usize, TransportError> {
    let length = u64::from_le_bytes(prefix);
    if length > VALUE_LIMIT as u64 {
        return Err(TransportError::Protocol(
            "TCPStore reply exceeds 16 MiB".into(),
        ));
    }
    Ok(length as usize)
}

/// Split `requests` into chunks of at most 512 requests and about 4 MiB of payload (one oversized
/// request travels alone). Returns the chunk lengths.
fn chunk_lengths(requests: &[CasRequest]) -> Vec<usize> {
    let mut chunks = Vec::new();
    let mut first = 0;
    while first < requests.len() {
        let (mut count, mut bytes) = (0, 0);
        while first + count < requests.len() && count < MAX_BATCH {
            let size = requests[first + count].wire_size();
            if count > 0 && bytes + size > MAX_BATCH_BYTES {
                break;
            }
            bytes += size;
            count += 1;
        }
        chunks.push(count);
        first += count;
    }
    chunks
}

/// The TCPStore client connection pool.
#[doc(hidden)] // test support
pub struct Transport {
    endpoint: SocketAddr,
    idle: RefCell<Vec<TcpStream>>,
    generation: Cell<u64>,
    /// Woken by [`Transport::cancel`]: in-flight exchanges fail at once.
    cancelled: tokio::sync::Notify,
}

impl Transport {
    /// Validate the configuration (numeric IP host, nonzero port, 1-1024 byte namespace).
    pub fn new(host: &str, port: u16, namespace: &str) -> Result<Self, TransportError> {
        let ip: IpAddr = host.parse().map_err(|_| {
            TransportError::Invalid("TCPStore host must be a numeric IP address".into())
        })?;
        if port == 0 || namespace.is_empty() || namespace.len() > 1024 {
            return Err(TransportError::Invalid(
                "TCPStore requires a nonzero port and a 1-1024 byte namespace".into(),
            ));
        }
        Ok(Transport {
            endpoint: SocketAddr::new(ip, port),
            idle: RefCell::new(Vec::new()),
            generation: Cell::new(0),
            cancelled: tokio::sync::Notify::new(),
        })
    }

    /// One compare-and-set; returns the value after the operation.
    pub async fn compare_set(
        &self,
        key: String,
        expected: String,
        desired: String,
    ) -> Result<String, TransportError> {
        let request = [CasRequest {
            key,
            expected,
            desired,
        }];
        let mut replies = self.exchange(&request).await?;
        replies
            .pop()
            .ok_or_else(|| TransportError::Protocol("missing TCPStore reply".into()))
    }

    /// Pipeline `requests` on one connection per chunk; replies come back in request order. Not
    /// atomic: each request is an independent compare-and-set.
    pub async fn compare_set_many(
        &self,
        requests: &[CasRequest],
    ) -> Result<Vec<String>, TransportError> {
        let mut replies = Vec::with_capacity(requests.len());
        let mut first = 0;
        for count in chunk_lengths(requests) {
            replies.extend(self.exchange(&requests[first..first + count]).await?);
            first += count;
        }
        Ok(replies)
    }

    /// Drop the parked connections and abort the in-flight exchanges.
    pub fn cancel(&self) {
        self.generation.set(self.generation.get() + 1);
        self.idle.borrow_mut().clear();
        self.cancelled.notify_waiters();
    }

    fn drop_idle(&self) {
        self.idle.borrow_mut().clear();
    }

    async fn exchange(&self, requests: &[CasRequest]) -> Result<Vec<String>, TransportError> {
        let mut batch = Vec::new();
        for request in requests {
            encode_compare_set(&mut batch, request)?;
        }
        let generation = self.generation.get();
        let mut may_reuse = true;
        loop {
            let parked = if may_reuse {
                self.idle.borrow_mut().pop()
            } else {
                None
            };
            let reused = parked.is_some();
            let mut replying = false;
            match self
                .attempt(parked, &batch, requests.len(), &mut replying)
                .await
            {
                Ok((stream, results)) => {
                    if generation == self.generation.get() && self.idle.borrow().len() < MAX_IDLE {
                        self.idle.borrow_mut().push(stream);
                    }
                    return Ok(results);
                }
                Err(error) => {
                    let current = generation == self.generation.get();
                    if reused && current {
                        // A failed parked connection says the other parked ones are probably
                        // dead too: drop them all so they cannot each cost a 3 s timeout.
                        self.drop_idle();
                    }
                    // Only a reused connection that failed before any reply byte is retried,
                    // once, on a fresh connection; never a timeout. A lost reply to an applied
                    // compare-and-set reads back as "current == desired" to the caller.
                    if reused && current && !replying && !matches!(error, TransportError::Timeout) {
                        may_reuse = false;
                        continue;
                    }
                    return Err(error);
                }
            }
        }
    }

    /// One try of the exchange on `parked` or a new connection.
    async fn attempt(
        &self,
        parked: Option<TcpStream>,
        batch: &[u8],
        count: usize,
        replying: &mut bool,
    ) -> Result<(TcpStream, Vec<String>), TransportError> {
        // The deadline is re-armed on every progress, so it bounds a stall.
        let progress = Cell::new(Instant::now());
        let rearm = || progress.set(Instant::now());
        let work = async {
            let (mut stream, payload) = match parked {
                Some(stream) => (stream, batch.to_vec()),
                None => {
                    let stream = TcpStream::connect(self.endpoint).await?;
                    stream.set_nodelay(true)?;
                    rearm();
                    // VALIDATE, once per connection; it has no reply.
                    let mut payload = Vec::with_capacity(5 + batch.len());
                    encode_validate(&mut payload);
                    payload.extend_from_slice(batch);
                    (stream, payload)
                }
            };
            let results = {
                let (mut reader, mut writer) = stream.split();
                // The server answers in order. Writing and reading run concurrently so a large
                // batch cannot deadlock against a full reply buffer.
                let write = async {
                    for slice in payload.chunks(IO_SLICE) {
                        writer.write_all(slice).await?;
                        rearm();
                    }
                    Ok::<(), TransportError>(())
                };
                let read = async {
                    let mut results = Vec::with_capacity(count);
                    for _ in 0..count {
                        let mut prefix = [0u8; 8];
                        reader.read_exact(&mut prefix).await?;
                        *replying = true;
                        rearm();
                        let length = decode_reply_length(prefix)?;
                        let mut value = vec![0u8; length];
                        for slice in value.chunks_mut(IO_SLICE) {
                            reader.read_exact(slice).await?;
                            rearm();
                        }
                        results.push(String::from_utf8(value).map_err(|_| {
                            TransportError::Protocol("TCPStore reply is not UTF-8".into())
                        })?);
                    }
                    Ok::<Vec<String>, TransportError>(results)
                };
                let (written, read) = tokio::join!(write, read);
                // A read failure is the more informative one (it carries the lost reply).
                let results = read?;
                written?;
                results
            };
            Ok::<_, TransportError>((stream, results))
        };
        tokio::pin!(work);
        // Created before the first poll so a `cancel` during the exchange cannot be missed.
        let cancelled = self.cancelled.notified();
        tokio::pin!(cancelled);
        loop {
            let deadline = progress.get() + TIMEOUT;
            tokio::select! {
                result = &mut work => return result,
                _ = &mut cancelled => {
                    return Err(TransportError::Io(io::Error::new(
                        io::ErrorKind::ConnectionAborted,
                        "TCPStore transport cancelled",
                    )));
                }
                _ = tokio::time::sleep_until(deadline) => {
                    if progress.get() + TIMEOUT <= Instant::now() {
                        return Err(TransportError::Timeout);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_is_command_zero_with_magic() {
        let mut out = Vec::new();
        encode_validate(&mut out);
        assert_eq!(out, [0, 0xCE, 0xF7, 0x85, 0x3C]);
    }

    #[test]
    fn compare_set_frames_prefixed_key_and_values() {
        let mut out = Vec::new();
        let request = CasRequest {
            key: "ab".into(),
            expected: "x".into(),
            desired: String::new(),
        };
        encode_compare_set(&mut out, &request).unwrap();
        let mut want = vec![2u8];
        want.extend_from_slice(&3u64.to_le_bytes());
        want.extend_from_slice(b"/ab");
        want.extend_from_slice(&1u64.to_le_bytes());
        want.extend_from_slice(b"x");
        want.extend_from_slice(&0u64.to_le_bytes());
        assert_eq!(out, want);
    }

    #[test]
    fn oversized_value_is_rejected() {
        let mut out = Vec::new();
        let request = CasRequest {
            key: "k".into(),
            expected: String::new(),
            desired: "x".repeat(VALUE_LIMIT + 1),
        };
        assert!(matches!(
            encode_compare_set(&mut out, &request),
            Err(TransportError::Invalid(_))
        ));
    }

    #[test]
    fn reply_length_is_bounded() {
        assert_eq!(decode_reply_length(5u64.to_le_bytes()).unwrap(), 5);
        assert!(decode_reply_length(((VALUE_LIMIT as u64) + 1).to_le_bytes()).is_err());
    }

    #[test]
    fn batches_are_chunked_by_count_and_bytes() {
        let small: Vec<_> = (0..1100)
            .map(|i| CasRequest::read(format!("k{i}")))
            .collect();
        assert_eq!(chunk_lengths(&small), [512, 512, 76]);
        let big = |n: usize| CasRequest {
            key: "k".into(),
            expected: String::new(),
            desired: "v".repeat(n),
        };
        let requests = vec![big(1 << 20), big(1 << 20), big(5 << 20), big(10)];
        assert_eq!(chunk_lengths(&requests), [2, 1, 1]);
        assert!(chunk_lengths(&[]).is_empty());
    }

    #[test]
    fn configuration_is_validated() {
        assert!(Transport::new("127.0.0.1", 1, "ns").is_ok());
        assert!(Transport::new("::1", 1, "ns").is_ok());
        assert!(Transport::new("localhost", 1, "ns").is_err());
        assert!(Transport::new("127.0.0.1", 0, "ns").is_err());
        assert!(Transport::new("127.0.0.1", 1, "").is_err());
        assert!(Transport::new("127.0.0.1", 1, &"x".repeat(1025)).is_err());
        assert!(Transport::new("127.0.0.1", 1, &"x".repeat(1024)).is_ok());
    }
}
