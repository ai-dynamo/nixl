// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! etcd membership (publish / discover / expire), remote key lookup and key-change delegation.
//!
//! Runs on the agent thread (`current_thread` runtime inside a `LocalSet`): [`EtcdClient::start`]
//! spawns local tasks. Member records live at `<PF>/ssd_pooling/client-status/<name>`; the catalog
//! root is `<PF>/ssd_pooling/` (see `docs/etcdclient.md`).

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::time::{Duration, Instant};

use futures_core::future::LocalBoxFuture;
use serde_json::{json, Value};
use tokio::sync::Notify;
use tokio::task::JoinHandle;

use super::catalog::{DiskCatalog, EtcdDisk};
use super::codec::{disk_ids, encode_base64};
use super::http::HttpClient;
use super::kv::{
    b64, dec_bytes, dec_text, json_i64, lookup_request, prefix_range, responses, serializable,
};
use crate::directory::RemoteKeyLookup;
use crate::directory::{PeerDirectory, PeerDirectoryError};
use crate::error::{Error, Result};
use crate::events::{KeyChangeObserver, KeyChanges};
use crate::types::{unix_secs_now, DeviceId};
use crate::types::{LocalAgentInfo, LocationHints, ObjectIdentity, PeerEndpoint, TransferMetadata};

/// Client configuration.
#[derive(Debug, Clone)]
pub struct EtcdConfig {
    /// `http://host:port` endpoints.
    pub hosts: Vec<String>,
    /// Key prefix `PF`; `None`: env `NIXL_ETCD_NAMESPACE`, default `/nixl/agents`.
    pub namespace: Option<String>,
    /// Heartbeat period.
    pub heartbeat: Duration,
    /// Retry delay after failed publication / discovery.
    pub retry: Duration,
    /// Period of the stale peer sweep.
    pub expiry_interval: Duration,
    /// A peer whose heartbeat is older than this is dead.
    pub peer_ttl: Duration,
    /// Keep the key catalog: register the disks, announce stored keys, answer `find_remote`.
    /// `false`: membership only (peer discovery without key lookup); no `diskuuid/`,
    /// `diskid-*` or `keyloc/` record is written or read.
    pub key_catalog: bool,
}

impl EtcdConfig {
    /// Default timings for `hosts`.
    pub fn new(hosts: Vec<String>) -> Self {
        EtcdConfig {
            hosts,
            namespace: None,
            heartbeat: Duration::from_secs(300),
            retry: Duration::from_secs(1),
            expiry_interval: Duration::from_secs(15),
            peer_ttl: Duration::from_secs(600),
            key_catalog: true,
        }
    }
}

#[derive(Debug, Clone)]
struct PeerStatus {
    endpoint: PeerEndpoint,
    instance: String,
    heartbeat: i64,
}

#[derive(Default)]
struct State {
    discovered: BTreeMap<String, PeerStatus>,
    expected: Option<String>,
    initial_owner: Option<String>,
    transfer: Option<TransferMetadata>,
    transfer_published: bool,
    registration_retries: u32,
}

#[derive(Default)]
struct Flags {
    stopped: Cell<bool>,
    fenced: Cell<bool>,
    registered: Cell<bool>,
}

/// Rate limit for repeated log lines (30 s).
#[derive(Default)]
struct LogGate(Cell<Option<Instant>>);

impl LogGate {
    fn allow(&self) -> bool {
        let now = Instant::now();
        match self.0.get() {
            Some(next) if now < next => false,
            _ => {
                self.0.set(Some(now + Duration::from_secs(30)));
                true
            }
        }
    }
}

/// Publishes local presence, reconciles membership, resolves remote key locations.
pub struct EtcdClient {
    http: HttpClient,
    catalog: DiskCatalog,
    peers: Rc<dyn PeerDirectory>,
    name: String,
    incarnation: String,
    status_prefix: String,
    my_key: String,
    root: String,
    cfg: EtcdConfig,
    st: RefCell<State>,
    flags: Rc<Flags>,
    wake: Notify,
    stop: Notify,
    tasks: RefCell<Vec<JoinHandle<()>>>,
    log_publish: LogGate,
    log_discovery: LogGate,
    log_record: LogGate,
}

fn namespace_root(configured: Option<&str>) -> Result<String> {
    let env = std::env::var("NIXL_ETCD_NAMESPACE").ok();
    let mut prefix = configured
        .map(str::to_owned)
        .or(env)
        .unwrap_or_else(|| "/nixl/agents".into());
    if prefix.is_empty() {
        return Err(Error::invalid("NIXL_ETCD_NAMESPACE must not be empty"));
    }
    while prefix.ends_with('/') {
        prefix.pop();
    }
    Ok(format!("{prefix}/ssd_pooling/"))
}

fn parse_peer_status(kv: &Value, ttl: i64) -> Result<Option<PeerStatus>> {
    let field = |v: &'static str| {
        kv.get(v)
            .ok_or_else(|| Error::runtime(format!("missing ETCD field {v}")))
    };
    let value: Value = serde_json::from_slice(&dec_bytes(field("value")?)?)
        .map_err(|e| Error::runtime(format!("invalid ETCD peer record: {e}")))?;
    let get = |name: &str| {
        value
            .get(name)
            .ok_or_else(|| Error::runtime(format!("missing ETCD peer field {name}")))
    };
    let heartbeat = json_i64(get("timestamp")?)?;
    if get("status")?.as_str() != Some("online") || heartbeat < unix_secs_now() - ttl {
        return Ok(None);
    }
    let instance = get("instance_id")?.as_str().unwrap_or("").to_owned();
    if instance.is_empty() {
        return Err(Error::invalid("empty ETCD peer instance_id"));
    }
    // A peer that has not announced its transfer metadata yet cannot be reached.
    let Some(announced) = value.get("transfer") else {
        return Ok(None);
    };
    let backend = announced
        .get("backend")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let blob = dec_bytes(
        announced
            .get("metadata")
            .ok_or_else(|| Error::runtime("missing ETCD transfer metadata"))?,
    )?;
    if backend.is_empty() {
        return Err(Error::invalid("invalid ETCD peer transfer metadata"));
    }
    Ok(Some(PeerStatus {
        endpoint: PeerEndpoint {
            transfer: TransferMetadata { backend, blob },
        },
        instance,
        heartbeat,
    }))
}

fn peer_err(e: PeerDirectoryError) -> Error {
    Error::runtime(e.to_string())
}

impl EtcdClient {
    /// Create the client (no I/O yet). Fails on a bad host URL, an empty namespace or an agent
    /// name containing `/`.
    pub fn new(
        config: EtcdConfig,
        info: &LocalAgentInfo,
        peers: Rc<dyn PeerDirectory>,
    ) -> Result<Rc<Self>> {
        let root = namespace_root(config.namespace.as_deref())?;
        if info.name.contains('/') {
            return Err(Error::invalid("ETCD agent name must be one path component"));
        }
        let http = HttpClient::new(&config.hosts)?;
        let flags = Rc::new(Flags::default());
        let usable_flags = flags.clone();
        let catalog = DiskCatalog::new(
            http.clone(),
            info.name.clone(),
            info.incarnation.clone(),
            root.clone(),
            Box::new(move || !usable_flags.stopped.get() && !usable_flags.fenced.get()),
        );
        let status_prefix = format!("{root}client-status/");
        Ok(Rc::new(EtcdClient {
            http,
            catalog,
            peers,
            name: info.name.clone(),
            incarnation: info.incarnation.clone(),
            my_key: format!("{status_prefix}{}", info.name),
            status_prefix,
            root,
            cfg: config,
            st: RefCell::new(State::default()),
            flags,
            wake: Notify::new(),
            stop: Notify::new(),
            tasks: RefCell::new(Vec::new()),
            log_publish: LogGate::default(),
            log_discovery: LogGate::default(),
            log_record: LogGate::default(),
        }))
    }

    /// All local disks have catalog ids and records.
    #[doc(hidden)] // test support
    pub fn catalog_registered(&self) -> bool {
        self.catalog.registered()
    }

    /// Catalog id of a registered local device.
    #[doc(hidden)] // test support
    pub fn disk_id(&self, device: DeviceId) -> Option<u32> {
        self.catalog.disk_id(device)
    }

    /// Test hook: whole-chunk attempts before the per-key path (default 4; 0 forces it).
    #[doc(hidden)] // test support
    pub fn set_batch_attempts_for_test(&self, attempts: usize) {
        self.catalog.set_batch_attempts_for_test(attempts);
    }

    /// Whether this client keeps the key catalog (see [`EtcdConfig::key_catalog`]).
    pub fn key_catalog(&self) -> bool {
        self.cfg.key_catalog
    }

    /// Set the local disks to publish; call once before [`start`](Self::start).
    pub fn set_disks(&self, disks: Vec<EtcdDisk>) {
        self.catalog.set_disks(disks);
    }

    /// Our own member record is published (and not fenced).
    pub fn registered(&self) -> bool {
        self.flags.registered.get() && !self.flags.fenced.get()
    }

    /// A replacement incarnation owns our member record.
    pub fn fenced(&self) -> bool {
        self.flags.fenced.get()
    }

    /// Names of the currently discovered peers.
    pub fn discovered_peers(&self) -> Vec<String> {
        self.st.borrow().discovered.keys().cloned().collect()
    }

    /// Start the publication, discovery and expiry tasks (needs a `LocalSet`).
    pub fn start(self: &Rc<Self>) {
        let mut tasks = self.tasks.borrow_mut();
        let me = self.clone();
        tasks.push(tokio::task::spawn_local(
            async move { me.publish_loop().await },
        ));
        let me = self.clone();
        tasks.push(tokio::task::spawn_local(async move {
            me.discovery_loop().await
        }));
        let me = self.clone();
        tasks.push(tokio::task::spawn_local(
            async move { me.expiry_loop().await },
        ));
    }

    /// Publish the transfer metadata once memory is registered; the online record is
    /// republished right away.
    pub fn publish_transfer(&self, metadata: TransferMetadata) {
        let mut st = self.st.borrow_mut();
        st.transfer = Some(metadata);
        st.transfer_published = false;
        drop(st);
        self.wake.notify_one();
    }

    /// Stop the tasks and publish the offline record (incarnation-fenced).
    pub async fn close(&self) -> Result<()> {
        if self.flags.stopped.replace(true) {
            return Ok(());
        }
        self.stop.notify_waiters();
        self.http.cancel();
        let tasks: Vec<_> = self.tasks.borrow_mut().drain(..).collect();
        for t in tasks {
            let _ = t.await;
        }
        self.publish_offline().await
    }

    fn status(&self, state: &str) -> Value {
        let mut result = json!({
            "status": state,
            "timestamp": unix_secs_now(),
            "instance_id": self.incarnation,
            "disks": [],
        });
        if state == "online" {
            if let Some(t) = &self.st.borrow().transfer {
                result["transfer"] = json!({
                    "backend": t.backend,
                    "metadata": encode_base64(&t.blob),
                });
            }
        }
        result
    }

    fn report(&self, gate: &LogGate, what: &str, err: &Error) {
        if gate.allow() {
            tracing::warn!("ETCD [{}] {what}: {err}", self.name);
        }
    }

    /// Sleep `d`, or until stop (and optionally a wake-up).
    async fn pause(&self, d: Duration, wakeable: bool) {
        loop {
            let stopped = self.stop.notified();
            tokio::pin!(stopped);
            stopped.as_mut().enable();
            if self.flags.stopped.get() {
                return;
            }
            tokio::select! {
                _ = tokio::time::sleep(d) => return,
                _ = &mut stopped => {}
                _ = self.wake.notified(), if wakeable => return,
            }
        }
    }

    fn txn_cas(&self, previous: &str, next: &str) -> Value {
        let compare = if previous.is_empty() {
            json!({"key": b64(&self.my_key), "result": "EQUAL", "target": "VERSION", "version": "0"})
        } else {
            json!({"key": b64(&self.my_key), "result": "EQUAL", "target": "VALUE", "value": b64(previous)})
        };
        json!({
            "compare": [compare],
            "success": [{"request_put": {"key": b64(&self.my_key), "value": b64(next)}}],
        })
    }

    /// First value under `key`, if any.
    async fn read_own(&self) -> Result<Option<String>> {
        let result = self
            .http
            .request("/v3/kv/range", &json!({"key": b64(&self.my_key)}))
            .await?;
        match result
            .get("kvs")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
        {
            Some(kv) => Ok(Some(dec_text(kv.get("value").unwrap_or(&Value::Null))?)),
            None => Ok(None),
        }
    }

    fn instance_of(record: &str) -> Result<Option<String>> {
        let v: Value =
            serde_json::from_str(record).map_err(|e| Error::runtime(format!("bad record: {e}")))?;
        Ok(v.get("instance_id")
            .and_then(Value::as_str)
            .map(str::to_owned))
    }

    /// Returns `true` when the online record was written.
    async fn publish_online(&self) -> Result<bool> {
        if self.st.borrow().expected.is_none() {
            let value = self.read_own().await?.unwrap_or_default();
            let initial = if value.is_empty() {
                None
            } else {
                Self::instance_of(&value)?
            };
            let mut st = self.st.borrow_mut();
            st.expected = Some(value);
            if initial.is_some() {
                st.initial_owner = initial;
            }
        }
        if self.flags.stopped.get() {
            return Ok(false);
        }
        let online = self.status("online");
        let next = online.to_string();
        let expected = self.st.borrow().expected.clone().unwrap_or_default();
        let result = self
            .http
            .request("/v3/kv/txn", &self.txn_cas(&expected, &next))
            .await?;
        if super::kv::succeeded(&result) {
            let mut st = self.st.borrow_mut();
            st.expected = Some(next);
            st.transfer_published = online.get("transfer").is_some();
            self.flags.registered.set(true);
            return Ok(true);
        }
        // A lost successful response is recoverable only if our incarnation still owns the
        // record. Never re-read a replacement and use it as a new write precondition.
        if let Some(value) = self.read_own().await? {
            let id = Self::instance_of(&value)?;
            if id.as_deref() == Some(self.incarnation.as_str()) {
                self.st.borrow_mut().expected = Some(value);
                self.flags.registered.set(true);
                return Ok(false); // refresh promptly
            }
            let mut st = self.st.borrow_mut();
            if !self.flags.registered.get()
                && id.is_some()
                && id == st.initial_owner
                && st.registration_retries < 5
            {
                // The prior incarnation may heartbeat or close during our first CAS. Retry
                // that same owner only; never adopt a different replacement.
                st.registration_retries += 1;
                st.expected = Some(value);
                return Ok(false);
            }
        }
        self.flags.fenced.set(true);
        Ok(false)
    }

    async fn publish_loop(self: Rc<Self>) {
        while !self.flags.stopped.get() && !self.flags.fenced.get() {
            let mut failed = false;
            let outcome: Result<()> = async {
                failed = !self.publish_online().await?;
                if !failed && self.cfg.key_catalog && !self.catalog.registered() {
                    self.catalog.register_all().await?;
                }
                Ok(())
            }
            .await;
            if let Err(e) = outcome {
                failed = true;
                if !self.flags.stopped.get() {
                    self.report(&self.log_publish, "publication failed", &e);
                }
            }
            if self.flags.stopped.get() || self.flags.fenced.get() {
                break;
            }
            // publishTransfer() during this publication: publish again right away.
            let (no_transfer, published) = {
                let st = self.st.borrow();
                (st.transfer.is_none(), st.transfer_published)
            };
            if failed || no_transfer || published {
                let d = if failed {
                    self.cfg.retry
                } else {
                    self.cfg.heartbeat
                };
                self.pause(d, true).await;
            }
        }
    }

    fn remove(&self, owner: &str) {
        let had = self.st.borrow_mut().discovered.remove(owner).is_some();
        if had {
            self.peers.remove_peer(owner);
        }
    }

    fn apply(&self, kv: &Value, deleted: bool) -> Result<()> {
        let key = dec_bytes(
            kv.get("key")
                .ok_or_else(|| Error::runtime("missing ETCD key"))?,
        )?;
        let Some(owner) = key.strip_prefix(self.status_prefix.as_bytes()) else {
            return Ok(());
        };
        let owner = String::from_utf8_lossy(owner).into_owned();
        if owner.is_empty() || owner.len() > 1024 || owner == self.name || owner.contains('/') {
            return Ok(());
        }
        if deleted {
            self.remove(&owner);
            return Ok(());
        }
        let next = match parse_peer_status(kv, self.cfg.peer_ttl.as_secs() as i64) {
            Ok(n) => n,
            Err(e) => {
                self.report(
                    &self.log_record,
                    &format!("invalid peer record for {owner}"),
                    &e,
                );
                self.remove(&owner);
                return Ok(());
            }
        };
        let Some(next) = next else {
            self.remove(&owner);
            return Ok(());
        };
        let previous = self.st.borrow().discovered.get(&owner).cloned();
        // A directory rejection concerns this one peer only: it must not abort the snapshot
        // loop or kill the watch (a re-snapshot would hit the same record again). On rejection
        // the discovered entry is left untouched: a rejected add leaves the peer undiscovered
        // and a rejected update keeps the previous entry, so the next record change (or
        // re-snapshot) that differs from what the directory accepted retries the add/update.
        let result = match &previous {
            None => match self.peers.add_peer(&owner, next.endpoint.clone()) {
                Err(PeerDirectoryError::AlreadyExists(_)) => {
                    self.peers.update_peer(&owner, next.endpoint.clone())
                }
                other => other,
            },
            Some(prev) => {
                if prev.instance != next.instance
                    || prev.endpoint.transfer != next.endpoint.transfer
                {
                    self.peers.update_peer(&owner, next.endpoint.clone())
                } else {
                    Ok(())
                }
            }
        };
        if let Err(e) = result {
            self.report(
                &self.log_record,
                &format!("peer directory rejected {owner}"),
                &peer_err(e),
            );
            return Ok(());
        }
        self.st.borrow_mut().discovered.insert(owner, next);
        Ok(())
    }

    async fn discover_once(&self) -> Result<()> {
        let range = prefix_range(&self.status_prefix);
        // Stale is fine: the watch below starts at the snapshot's revision and delivers
        // everything newer, whichever replica answered.
        let snapshot = self
            .http
            .request("/v3/kv/range", &serializable(range.clone()))
            .await?;
        if self.flags.stopped.get() {
            return Ok(());
        }
        let mut present = BTreeSet::new();
        if let Some(kvs) = snapshot.get("kvs").and_then(Value::as_array) {
            for kv in kvs {
                let key = dec_bytes(kv.get("key").unwrap_or(&Value::Null))?;
                present.insert(
                    String::from_utf8_lossy(&key[self.status_prefix.len().min(key.len())..])
                        .into_owned(),
                );
                self.apply(kv, false)?;
            }
        }
        let gone: Vec<String> = self
            .st
            .borrow()
            .discovered
            .keys()
            .filter(|k| !present.contains(*k))
            .cloned()
            .collect();
        for owner in gone {
            self.remove(&owner);
        }
        let revision = json_i64(
            snapshot
                .get("header")
                .and_then(|h| h.get("revision"))
                .ok_or_else(|| Error::runtime("missing ETCD revision"))?,
        )?;
        let mut request = range;
        request["start_revision"] = json!((revision + 1).to_string());
        self.http
            .watch(&json!({"create_request": request}), |message| {
                if self.flags.stopped.get() {
                    return Ok(());
                }
                let result = message
                    .get("result")
                    .ok_or_else(|| Error::runtime("invalid ETCD watch message"))?;
                if result.get("canceled").and_then(Value::as_bool) == Some(true) {
                    let text: String = result.to_string().chars().take(512).collect();
                    return Err(Error::runtime(format!("ETCD watch canceled: {text}")));
                }
                if let Some(events) = result.get("events").and_then(Value::as_array) {
                    for event in events {
                        let deleted = event.get("type").and_then(Value::as_str) == Some("DELETE");
                        let kv = event
                            .get("kv")
                            .ok_or_else(|| Error::runtime("ETCD event without kv"))?;
                        self.apply(kv, deleted)?;
                    }
                }
                Ok(())
            })
            .await
    }

    async fn discovery_loop(self: Rc<Self>) {
        while !self.flags.stopped.get() {
            if let Err(e) = self.discover_once().await {
                if !self.flags.stopped.get() {
                    self.report(&self.log_discovery, "discovery failed", &e);
                }
            }
            if !self.flags.stopped.get() {
                self.pause(self.cfg.retry, false).await;
            }
        }
    }

    fn expire(&self, current: i64) {
        let ttl = self.cfg.peer_ttl.as_secs() as i64;
        let stale: Vec<String> = self
            .st
            .borrow()
            .discovered
            .iter()
            .filter(|(_, p)| p.heartbeat < current - ttl)
            .map(|(k, _)| k.clone())
            .collect();
        for owner in stale {
            self.remove(&owner);
        }
    }

    async fn expiry_loop(self: Rc<Self>) {
        while !self.flags.stopped.get() {
            self.pause(self.cfg.expiry_interval, false).await;
            if !self.flags.stopped.get() {
                self.expire(unix_secs_now());
            }
        }
    }

    async fn publish_offline(&self) -> Result<()> {
        // Read/compare protects both process replacement and an ambiguous final online
        // response. Shutdown never creates a record if registration did not finish.
        let Some(previous) = self.read_own().await? else {
            return Ok(());
        };
        if Self::instance_of(&previous)?.as_deref() == Some(self.incarnation.as_str()) {
            let offline = self.status("offline").to_string();
            self.http
                .request("/v3/kv/txn", &self.txn_cas(&previous, &offline))
                .await?;
            if self.cfg.key_catalog {
                self.catalog.retire().await?;
            }
        }
        Ok(())
    }

    /// Transaction-read of single keys (batches of 128); absent keys are omitted. `stale_ok`:
    /// serializable reads (a replica may answer with older data).
    async fn read_catalog(
        &self,
        keys: &[String],
        stale_ok: bool,
    ) -> Result<BTreeMap<String, String>> {
        let mut records = BTreeMap::new();
        for batch in keys.chunks(128) {
            if self.flags.stopped.get() || self.flags.fenced.get() {
                return Err(Error::runtime("ETCD lookup unavailable"));
            }
            let ranges: Vec<Value> = batch.iter().map(|k| lookup_request(k, stale_ok)).collect();
            let result = self
                .http
                .request("/v3/kv/txn", &json!({"success": ranges}))
                .await?;
            let resp = responses(&result)?;
            if resp.len() != batch.len() {
                return Err(Error::runtime("invalid ETCD catalog response count"));
            }
            for (key, r) in batch.iter().zip(resp) {
                let range = r
                    .get("response_range")
                    .ok_or_else(|| Error::runtime("invalid ETCD range response"))?;
                let Some(kvs) = range
                    .get("kvs")
                    .and_then(Value::as_array)
                    .filter(|a| !a.is_empty())
                else {
                    continue;
                };
                if kvs.len() != 1 || dec_text(kvs[0].get("key").unwrap_or(&Value::Null))? != *key {
                    return Err(Error::runtime("invalid ETCD catalog key"));
                }
                records.insert(
                    key.clone(),
                    dec_text(kvs[0].get("value").unwrap_or(&Value::Null))?,
                );
            }
        }
        Ok(records)
    }

    /// `Ok(None)` when the disk's owner is not current (retired, offline, unknown, stale or a
    /// different incarnation); `Err` for a corrupt record.
    fn resolve_disk(&self, record: &str) -> Result<Option<String>> {
        let disk: Value = serde_json::from_str(record)
            .map_err(|e| Error::runtime(format!("invalid ETCD disk record: {e}")))?;
        let text = |f: &str| -> Result<String> {
            disk.get(f)
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| Error::runtime(format!("missing ETCD disk field {f}")))
        };
        let owner = text("owner")?;
        let instance = text("instance_id")?;
        if owner.is_empty()
            || owner.len() > 1024
            || instance.is_empty()
            || text("disk_uuid")?.is_empty()
            || text("generation")?.is_empty()
        {
            return Err(Error::runtime("invalid ETCD disk identity"));
        }
        let ttl = self.cfg.peer_ttl.as_secs() as i64;
        let current = if owner == self.name {
            instance == self.incarnation && self.flags.registered.get() && !self.flags.fenced.get()
        } else {
            self.st
                .borrow()
                .discovered
                .get(&owner)
                .is_some_and(|p| p.instance == instance && p.heartbeat >= unix_secs_now() - ttl)
        };
        if text("status")? != "online" || !current {
            return Ok(None);
        }
        Ok(Some(owner))
    }

    fn keyloc(&self, id: &ObjectIdentity) -> String {
        format!(
            "{}keyloc/{}/{}",
            self.root,
            id.0,
            String::from_utf8_lossy(&id.1)
        )
    }

    /// Resolve keyloc disk ids against current disk and owner incarnations. Missing keys are
    /// absent from the result. A disk whose owner is retired, offline, stale or unknown is
    /// skipped: a key keeps its remaining live owners and is absent if it has none. Corrupt
    /// catalog data (bad disk record, missing diskid-lookup record) still fails the lookup.
    pub async fn find_remote(&self, identities: Vec<ObjectIdentity>) -> Result<LocationHints> {
        // A lookup may be stale: a key announced a moment ago can be missed, and a removed one
        // still returned. Locations are hints already (see "Key publication" in etcdclient.md).
        self.find_owners(identities, true).await
    }

    /// [`Self::find_remote`] with linearizable reads: an owner whose announcement completed
    /// before the call is not missed. For delete, which must reach every owner; costs a quorum
    /// round trip per read.
    pub async fn find_remote_fresh(
        &self,
        identities: Vec<ObjectIdentity>,
    ) -> Result<LocationHints> {
        self.find_owners(identities, false).await
    }

    async fn find_owners(
        &self,
        identities: Vec<ObjectIdentity>,
        stale_ok: bool,
    ) -> Result<LocationHints> {
        if !self.cfg.key_catalog {
            return Err(Error::runtime("the etcd key catalog is disabled"));
        }
        let keys: Vec<String> = identities.iter().map(|i| self.keyloc(i)).collect();
        let locations = self.read_catalog(&keys, stale_ok).await?;
        let mut by_identity: BTreeMap<ObjectIdentity, Vec<u32>> = BTreeMap::new();
        let mut unique: BTreeSet<u32> = BTreeSet::new();
        for (identity, key) in identities.iter().zip(&keys) {
            if let Some(text) = locations.get(key) {
                let ids = disk_ids(text).map_err(|e| Error::runtime(e.to_string()))?;
                unique.extend(ids.iter().copied());
                by_identity.insert(identity.clone(), ids);
            }
        }
        let disk_keys: Vec<String> = unique
            .iter()
            .map(|id| format!("{}diskid-lookup/{id}", self.root))
            .collect();
        let mut records = self.read_catalog(&disk_keys, stale_ok).await?;
        if stale_ok && records.len() < disk_keys.len() {
            // A replica behind the one that served the keyloc read (after a failover) may lack
            // a record the keyloc names. Only a linearizable miss means corrupt data.
            let missing: Vec<String> = disk_keys
                .iter()
                .filter(|k| !records.contains_key(*k))
                .cloned()
                .collect();
            records.extend(self.read_catalog(&missing, false).await?);
        }
        let mut owners_by_disk: BTreeMap<u32, String> = BTreeMap::new();
        for (id, key) in unique.iter().zip(&disk_keys) {
            let record = records
                .get(key)
                .ok_or_else(|| Error::runtime("unresolved ETCD disk ID"))?;
            match self.resolve_disk(record)? {
                Some(owner) => {
                    owners_by_disk.insert(*id, owner);
                }
                None => {
                    tracing::debug!("ETCD [{}] skipping disk {id}: owner not current", self.name)
                }
            }
        }
        let mut hints = LocationHints::new();
        for (identity, ids) in by_identity {
            let mut owners: Vec<String> = Vec::new();
            for id in ids {
                if let Some(owner) = owners_by_disk.get(&id) {
                    if !owners.contains(owner) {
                        owners.push(owner.clone());
                    }
                }
            }
            if !owners.is_empty() {
                hints.insert(identity, owners);
            }
        }
        Ok(hints)
    }
}

impl RemoteKeyLookup for EtcdClient {
    fn find_remote(&self, ids: Vec<ObjectIdentity>) -> LocalBoxFuture<'_, Result<LocationHints>> {
        Box::pin(EtcdClient::find_remote(self, ids))
    }

    fn find_remote_fresh(
        &self,
        ids: Vec<ObjectIdentity>,
    ) -> LocalBoxFuture<'_, Result<LocationHints>> {
        Box::pin(EtcdClient::find_remote_fresh(self, ids))
    }

    fn provider(&self) -> &str {
        "etcd"
    }
}

impl KeyChangeObserver for EtcdClient {
    fn on_key_changes(&self, changes: KeyChanges) -> LocalBoxFuture<'_, Result<()>> {
        Box::pin(async move {
            if !self.cfg.key_catalog {
                return Ok(());
            }
            self.catalog.announce(&changes).await
        })
    }
}
