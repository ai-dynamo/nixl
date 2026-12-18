// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Job-scoped discovery and key locations over a PyTorch TCPStore, without PyTorch.
//!
//! Keys below `nixl_ssd_pooling/tcpstore/v1/<b64(job namespace)>/`: `members` (JSON object of owner
//! names), `member/<b64(owner)>`, `disk/<b64(disk uuid)>` and `key/<b64(ns)>:<b64(key)>` (JSON
//! array of disk UUIDs). Every update is a compare-and-set that retries with the competing value
//! (at most 32 attempts); reads are `compare_set(key, "", "")`.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::time::Duration;

use futures_core::future::LocalBoxFuture;
use serde_json::{json, Map, Value};
use tokio::sync::Notify;
use tokio::task::JoinHandle;

use super::transport::{CasRequest, Transport};
use crate::directory::RemoteKeyLookup;
use crate::directory::{PeerDirectory, PeerDirectoryError};
use crate::error::{Error, Result};
use crate::events::{KeyChange, KeyChangeObserver, KeyChanges};
use crate::types::key_text;
use crate::types::{
    unix_secs_now, DeviceId, KeyChangeKind, LocalAgentInfo, LocationHints, ObjectIdentity,
    PeerEndpoint, TransferMetadata,
};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;

const MAX_ATTEMPTS: usize = 32;
/// Default pause between registration attempts and between heartbeat/discovery cycles.
const POLL_INTERVAL: Duration = Duration::from_secs(1);
const EXPIRY_SECONDS: i64 = 5;
const REGISTRATION_WAIT: Duration = Duration::from_secs(10);
const CLOSE_WAIT: Duration = Duration::from_secs(4);
/// Most distinct keys of one publication round.
const MAX_ROUND: usize = 128;

/// A local disk to publish in the TCPStore disk catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TcpStoreDisk {
    /// Local device id.
    pub device_id: DeviceId,
    /// Persistent G3 disk UUID.
    pub uuid: String,
    /// G3 generation text.
    pub generation: String,
    /// NUMA node of the disk.
    pub numa_node: Option<i32>,
}

#[derive(Debug, Clone)]
struct Peer {
    endpoint: PeerEndpoint,
    incarnation: String,
    timestamp: i64,
}

#[derive(Default)]
struct State {
    transfer: Option<TransferMetadata>,
    peers: BTreeMap<String, Peer>,
    disks: Vec<TcpStoreDisk>,
    /// device id -> (uuid, published record)
    published: BTreeMap<DeviceId, (String, String)>,
}

fn bad(what: &str) -> Error {
    Error::runtime(format!("invalid TCPStore {what}"))
}

fn text(value: &Value) -> Result<String> {
    value
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| bad("string field"))
}

fn field<'a>(record: &'a Map<String, Value>, name: &str) -> Result<&'a Value> {
    record
        .get(name)
        .ok_or_else(|| Error::runtime(format!("missing TCPStore field {name}")))
}

/// A stored record: empty means absent (`{}`).
fn object(value: &str) -> Result<Map<String, Value>> {
    if value.is_empty() {
        return Ok(Map::new());
    }
    match serde_json::from_str::<Value>(value) {
        Ok(Value::Object(map)) => Ok(map),
        _ => Err(bad("record")),
    }
}

fn uuid_list(value: &str) -> Result<Vec<Value>> {
    if value.is_empty() {
        return Ok(Vec::new());
    }
    match serde_json::from_str::<Value>(value) {
        Ok(Value::Array(items)) => Ok(items),
        _ => Err(bad("key record")),
    }
}

/// Member record is online, announced its transfer metadata and is not expired.
fn online(record: &Map<String, Value>) -> Result<bool> {
    if !record.contains_key("transfer") {
        return Ok(false);
    }
    let up = field(record, "online")?
        .as_bool()
        .ok_or_else(|| bad("member record"))?;
    let stamp = field(record, "timestamp")?
        .as_i64()
        .ok_or_else(|| bad("member timestamp"))?;
    Ok(up && stamp >= unix_secs_now() - EXPIRY_SECONDS)
}

fn peer_err(e: PeerDirectoryError) -> Error {
    Error::runtime(e.to_string())
}

/// The TCPStore provider: membership, disk catalog, key locations.
pub struct TcpStoreClient {
    transport: Transport,
    peers: Rc<dyn PeerDirectory>,
    name: String,
    incarnation: String,
    root: String,
    st: RefCell<State>,
    epoch: Cell<u64>,
    /// Last logged problem per owner with a bad member record (log once per distinct message).
    bad_records: RefCell<BTreeMap<String, String>>,
    /// The member slot holds our incarnation and epoch (confirmed by a reply or a read-back).
    claimed: Cell<bool>,
    /// Pause between failed registration attempts and between heartbeat/discovery cycles.
    interval: Cell<Duration>,
    registered: Cell<bool>,
    stopped: Cell<bool>,
    fenced: Cell<bool>,
    wake: Notify,
    stop: Notify,
    task: RefCell<Option<JoinHandle<()>>>,
}

impl TcpStoreClient {
    /// Create the client (no I/O yet). Fails with `ValueError` on a non-numeric host, port 0 or
    /// a namespace that is empty or longer than 1024 bytes.
    pub fn new(
        host: &str,
        port: u16,
        namespace: &str,
        info: &LocalAgentInfo,
        peers: Rc<dyn PeerDirectory>,
    ) -> Result<Rc<Self>> {
        let transport = Transport::new(host, port, namespace)?;
        Ok(Rc::new(TcpStoreClient {
            transport,
            peers,
            name: info.name.clone(),
            incarnation: info.incarnation.clone(),
            root: format!(
                "nixl_ssd_pooling/tcpstore/v1/{}/",
                BASE64.encode(namespace.as_bytes())
            ),
            st: RefCell::new(State::default()),
            epoch: Cell::new(0),
            bad_records: RefCell::new(BTreeMap::new()),
            claimed: Cell::new(false),
            interval: Cell::new(POLL_INTERVAL),
            registered: Cell::new(false),
            stopped: Cell::new(false),
            fenced: Cell::new(false),
            wake: Notify::new(),
            stop: Notify::new(),
            task: RefCell::new(None),
        }))
    }

    /// Set the disks to publish; once, before [`start`](Self::start).
    pub fn set_disks(&self, disks: Vec<TcpStoreDisk>) {
        self.st.borrow_mut().disks = disks;
    }

    /// Whether the member slot and disks are registered and the provider is not fenced.
    #[doc(hidden)] // test support
    pub fn registered(&self) -> bool {
        self.registered.get() && !self.fenced.get()
    }

    /// Whether a replacement owner took the member slot.
    #[doc(hidden)] // test support
    pub fn fenced(&self) -> bool {
        self.fenced.get()
    }

    /// Change the pause between registration attempts and between heartbeat/discovery cycles
    /// (default 1 s); before `start`.
    #[doc(hidden)] // test support
    pub fn set_interval(&self, interval: Duration) {
        self.interval.set(interval);
    }

    /// Start registration, heartbeat and discovery (needs a `LocalSet`).
    pub fn start(self: &Rc<Self>) {
        let me = self.clone();
        *self.task.borrow_mut() = Some(tokio::task::spawn_local(async move { me.run().await }));
    }

    /// Publish the transfer metadata once memory is registered; the online record follows at
    /// once.
    pub fn publish_transfer(&self, metadata: TransferMetadata) {
        self.st.borrow_mut().transfer = Some(metadata);
        self.wake.notify_one();
    }

    /// Cancel the work and attempt an incarnation-conditional offline publication.
    pub async fn close(&self) -> Result<()> {
        if self.stopped.replace(true) {
            return Ok(());
        }
        self.stop.notify_waiters();
        self.transport.cancel();
        let task = self.task.borrow_mut().take();
        if let Some(task) = task {
            task.abort();
            let _ = task.await;
        }
        if self.claimed.get() && !self.fenced.get() {
            // Only a confirmed claim is retired; a claim whose outcome was never confirmed
            // (lost reply, then closed) is left to expire.
            return match tokio::time::timeout(CLOSE_WAIT, self.retire()).await {
                Ok(result) => result,
                Err(_) => Err(Error::runtime("TCPStore offline publication timed out")),
            };
        }
        Ok(())
    }

    fn require_running(&self) -> Result<()> {
        if self.stopped.get() || self.fenced.get() {
            return Err(Error::runtime("TCPStore provider stopped or fenced"));
        }
        Ok(())
    }

    fn member_key(&self, owner: &str) -> String {
        format!("{}member/{}", self.root, BASE64.encode(owner.as_bytes()))
    }

    fn disk_key(&self, uuid: &str) -> String {
        format!("{}disk/{}", self.root, BASE64.encode(uuid.as_bytes()))
    }

    fn object_key(&self, identity: &ObjectIdentity) -> String {
        format!(
            "{}key/{}:{}",
            self.root,
            BASE64.encode(identity.0.as_bytes()),
            BASE64.encode(key_text(&identity.1).as_bytes())
        )
    }

    async fn read(&self, key: String) -> Result<String> {
        Ok(self
            .transport
            .compare_set(key, String::new(), String::new())
            .await?)
    }

    async fn read_many(&self, keys: Vec<String>) -> Result<Vec<String>> {
        let requests: Vec<CasRequest> = keys.into_iter().map(CasRequest::read).collect();
        Ok(self.transport.compare_set_many(&requests).await?)
    }

    fn status(&self) -> Value {
        let st = self.st.borrow();
        let mut record = json!({
            "instance": self.incarnation,
            "epoch": self.epoch.get(),
            "timestamp": unix_secs_now(),
            "online": self.registered.get() && st.transfer.is_some(),
        });
        if let Some(t) = &st.transfer {
            record["transfer"] = json!({
                "backend": t.backend,
                "metadata": BASE64.encode(&t.blob),
            });
        }
        record
    }

    /// Claim the member slot (idempotent across retries; see below) and join the registry.
    ///
    /// The epoch is the previous holder's plus one. After a failed attempt the compare-and-set
    /// may or may not have been applied (a lost reply), so every attempt first classifies the
    /// slot: ours (instance and epoch) means claimed; another incarnation at an epoch of at
    /// least ours means it claimed the slot after us, so we are fenced; anything else is the
    /// state before our claim and the epoch is derived from it again.
    async fn register_owner(&self) -> Result<()> {
        let key = self.member_key(&self.name);
        if !self.claimed.get() {
            let mut current = self.read(key.clone()).await?;
            let mut done = false;
            for _ in 0..MAX_ATTEMPTS {
                self.require_running()?;
                let previous = object(&current)?;
                let found = previous.get("epoch").and_then(Value::as_u64);
                if self.epoch.get() != 0 && !previous.is_empty() {
                    let same = previous.get("instance").and_then(Value::as_str)
                        == Some(self.incarnation.as_str());
                    if same && found == Some(self.epoch.get()) {
                        done = true;
                        break;
                    }
                    if !same && found.is_none_or(|e| e >= self.epoch.get()) {
                        self.fenced.set(true);
                        return Err(Error::runtime(
                            "TCPStore owner was replaced or server lost its state; recreate Agent",
                        ));
                    }
                }
                let epoch = match previous.get("epoch") {
                    Some(v) if !previous.is_empty() => v.as_u64().ok_or_else(|| bad("epoch"))?,
                    _ => 0,
                };
                if epoch == u64::MAX {
                    return Err(Error::runtime("TCPStore owner generation exhausted"));
                }
                self.epoch.set(epoch + 1);
                let desired = self.status().to_string();
                let result = self
                    .transport
                    .compare_set(key.clone(), current.clone(), desired.clone())
                    .await?;
                if result == desired {
                    done = true;
                    break;
                }
                current = result;
            }
            if !done {
                return Err(Error::runtime(
                    "TCPStore owner registration kept conflicting",
                ));
            }
            self.claimed.set(true);
        }
        let registry = format!("{}members", self.root);
        let mut current = self.read(registry.clone()).await?;
        for _ in 0..MAX_ATTEMPTS {
            self.require_running()?;
            let mut members = object(&current)?;
            if members.contains_key(&self.name) {
                return Ok(());
            }
            members.insert(self.name.clone(), Value::Bool(true));
            let desired = Value::Object(members).to_string();
            let result = self
                .transport
                .compare_set(registry.clone(), current, desired.clone())
                .await?;
            if result == desired {
                return Ok(());
            }
            current = result;
        }
        Err(Error::runtime(
            "TCPStore membership registration kept conflicting",
        ))
    }

    async fn register_disks(&self) -> Result<()> {
        // A disk keeps its record across restarts: it is named by the persistent G3 UUID, so the
        // key locations that list the UUID stay valid. The newest incarnation takes it over.
        let disks = self.st.borrow().disks.clone();
        let mut published = BTreeMap::new();
        for disk in &disks {
            let mut fields = json!({
                "owner": self.name,
                "instance": self.incarnation,
                "disk_uuid": disk.uuid,
                "generation": disk.generation,
                "status": "online",
            });
            if let Some(numa) = disk.numa_node {
                fields["numa_node"] = json!(numa);
            }
            let record = fields.to_string();
            let key = self.disk_key(&disk.uuid);
            let mut current = self.read(key.clone()).await?;
            let mut written = false;
            for _ in 0..MAX_ATTEMPTS {
                self.require_running()?;
                let result = self
                    .transport
                    .compare_set(key.clone(), current, record.clone())
                    .await?;
                written = result == record;
                current = result;
                if written {
                    break;
                }
            }
            if !written {
                return Err(Error::runtime(
                    "TCPStore disk registration kept conflicting",
                ));
            }
            published.insert(disk.device_id, (disk.uuid.clone(), record));
        }
        self.st.borrow_mut().published = published;
        Ok(())
    }

    /// Read the own member record, fencing this provider when it was replaced or lost.
    async fn owned(&self) -> Result<String> {
        self.require_running()?;
        let current = self.read(self.member_key(&self.name)).await?;
        self.require_running()?;
        let record = object(&current)?;
        let same = !record.is_empty()
            && record.get("epoch").and_then(Value::as_u64) == Some(self.epoch.get())
            && record.get("instance").and_then(Value::as_str) == Some(self.incarnation.as_str());
        if !same {
            self.fenced.set(true);
            return Err(Error::runtime(
                "TCPStore owner was replaced or server lost its state; recreate Agent",
            ));
        }
        Ok(current)
    }

    async fn heartbeat(&self) -> Result<()> {
        let key = self.member_key(&self.name);
        for _ in 0..MAX_ATTEMPTS {
            let current = self.owned().await?;
            let desired = self.status().to_string();
            let result = self
                .transport
                .compare_set(key.clone(), current, desired.clone())
                .await?;
            if result == desired {
                return Ok(());
            }
        }
        Err(Error::runtime("TCPStore heartbeat kept conflicting"))
    }

    /// Feed one member record to the peer directory.
    fn observe(&self, owner: &str, record: &Map<String, Value>) -> Result<()> {
        if self.stopped.get() || owner == self.name {
            return Ok(());
        }
        if !online(record)? {
            if self.st.borrow_mut().peers.remove(owner).is_some() {
                self.peers.remove_peer(owner);
            }
            return Ok(());
        }
        let fields = field(record, "transfer")?
            .as_object()
            .ok_or_else(|| bad("member record"))?;
        let backend = text(field(fields, "backend")?)?;
        let blob = BASE64
            .decode(&text(field(fields, "metadata")?)?)
            .map_err(|e| Error::runtime(e.to_string()))?;
        let incarnation = text(field(record, "instance")?)?;
        if incarnation.is_empty() || backend.is_empty() || blob.is_empty() {
            return Err(Error::runtime("invalid TCPStore member record"));
        }
        let timestamp = field(record, "timestamp")?
            .as_i64()
            .ok_or_else(|| bad("member timestamp"))?;
        let endpoint = PeerEndpoint {
            transfer: TransferMetadata { backend, blob },
        };
        let previous = self.st.borrow().peers.get(owner).cloned();
        match previous {
            None => match self.peers.add_peer(owner, endpoint.clone()) {
                Ok(()) => {}
                Err(PeerDirectoryError::AlreadyExists(_)) => self
                    .peers
                    .update_peer(owner, endpoint.clone())
                    .map_err(peer_err)?,
                Err(e) => return Err(peer_err(e)),
            },
            Some(p) if p.incarnation != incarnation || p.endpoint != endpoint => {
                self.peers
                    .update_peer(owner, endpoint.clone())
                    .map_err(peer_err)?;
            }
            Some(_) => {}
        }
        self.st.borrow_mut().peers.insert(
            owner.to_owned(),
            Peer {
                endpoint,
                incarnation,
                timestamp,
            },
        );
        Ok(())
    }

    fn expire_peers(&self) {
        let limit = unix_secs_now() - EXPIRY_SECONDS;
        let expired: Vec<String> = self
            .st
            .borrow()
            .peers
            .iter()
            .filter(|(_, p)| p.timestamp < limit)
            .map(|(name, _)| name.clone())
            .collect();
        for name in expired {
            self.peers.remove_peer(&name);
            self.st.borrow_mut().peers.remove(&name);
        }
    }

    async fn discover(&self) -> Result<()> {
        let members = object(&self.read(format!("{}members", self.root)).await?)?;
        let owners: Vec<String> = members
            .keys()
            .filter(|name| **name != self.name)
            .cloned()
            .collect();
        let keys = owners.iter().map(|o| self.member_key(o)).collect();
        let records = self.read_many(keys).await?;
        self.bad_records
            .borrow_mut()
            .retain(|owner, _| owners.contains(owner));
        for (owner, record) in owners.iter().zip(&records) {
            self.require_running()?;
            match object(record).and_then(|r| self.observe(owner, &r)) {
                Ok(()) => {
                    self.bad_records.borrow_mut().remove(owner);
                }
                Err(error) => self.drop_bad_peer(owner, &error),
            }
        }
        Ok(())
    }

    /// One peer's record is malformed or rejected: forget that peer, keep discovering others.
    fn drop_bad_peer(&self, owner: &str, error: &Error) {
        self.st.borrow_mut().peers.remove(owner);
        // Unknown owners are harmless; this also clears an endpoint left by a failed update.
        self.peers.remove_peer(owner);
        let message = error.to_string();
        let mut logged = self.bad_records.borrow_mut();
        if logged.get(owner) != Some(&message) {
            tracing::warn!(
                "TCPStore [{}]: ignoring member record of {owner}: {message}",
                self.name
            );
            logged.insert(owner.to_owned(), message);
        }
    }

    /// Sleep `d`, or until stop or a wake-up.
    async fn pause(&self, d: Duration) {
        let stopped = self.stop.notified();
        tokio::pin!(stopped);
        stopped.as_mut().enable();
        if self.stopped.get() {
            return;
        }
        tokio::select! {
            _ = tokio::time::sleep(d) => {}
            _ = &mut stopped => {}
            _ = self.wake.notified() => {}
        }
    }

    /// Log `result`'s error once until the message changes or a success clears it.
    fn report(&self, reported: &mut String, result: Result<()>) {
        match result {
            Ok(()) => reported.clear(),
            Err(error) => {
                let message = error.to_string();
                if !self.stopped.get() && *reported != message {
                    tracing::warn!("TCPStore [{}]: {message}", self.name);
                    *reported = message;
                }
            }
        }
    }

    /// Register until it succeeds; only stop and fencing end the loop early.
    async fn run(self: Rc<Self>) {
        // Last logged error per phase, so that one phase's problem does not hide another's.
        let (mut registering, mut beating, mut discovering) =
            (String::new(), String::new(), String::new());
        while !self.stopped.get() && !self.fenced.get() {
            if !self.registered.get() {
                let attempt = async {
                    if self.claimed.get() {
                        // The slot is ours but registration is still failing: keep the member
                        // timestamp fresh and notice a replacement before writing more.
                        self.heartbeat().await?;
                    }
                    self.register_owner().await?;
                    self.register_disks().await
                }
                .await;
                let ok = attempt.is_ok();
                self.report(&mut registering, attempt);
                if ok {
                    self.registered.set(true);
                } else if self.fenced.get() {
                    return;
                } else {
                    self.pause(self.interval.get()).await;
                    continue;
                }
            }
            // Heartbeat and discovery are independent: a transient heartbeat failure must not
            // skip discovery. Fencing (seen by the heartbeat) stops everything.
            let beat = self.heartbeat().await;
            self.report(&mut beating, beat);
            if self.fenced.get() {
                return;
            }
            let found = self.discover().await;
            self.report(&mut discovering, found);
            if self.stopped.get() {
                return;
            }
            self.expire_peers();
            self.pause(self.interval.get()).await;
        }
    }

    /// Wait (at most ten seconds) for the registration.
    async fn await_registered(&self) -> Result<()> {
        let deadline = tokio::time::Instant::now() + REGISTRATION_WAIT;
        while !self.registered.get() {
            self.require_running()?;
            if tokio::time::Instant::now() >= deadline {
                return Err(Error::runtime("TCPStore registration timed out"));
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        self.require_running()
    }

    /// The UUID of the registered disk a change names (precondition of the caller).
    fn disk_uuid(&self, change: &KeyChange) -> Result<String> {
        self.st
            .borrow()
            .published
            .get(&change.device_id)
            .map(|(uuid, _)| uuid.clone())
            .ok_or_else(|| Error::invalid("TCPStore key change for an unregistered disk"))
    }

    /// The record after `change`, or `None` when `current` is already as requested.
    fn next_record(&self, change: &KeyChange, current: &str) -> Result<Option<String>> {
        let uuid = self.disk_uuid(change)?;
        let mut disks = uuid_list(current)?;
        let position = disks.iter().position(|v| v.as_str() == Some(uuid.as_str()));
        match (change.kind, position) {
            (KeyChangeKind::Stored, None) => disks.push(Value::String(uuid)),
            (KeyChangeKind::Removed, Some(at)) => {
                disks.remove(at);
            }
            _ => return Ok(None),
        }
        // An emptied record stays as "[]": compare-and-set cannot delete a key.
        Ok(Some(Value::Array(disks).to_string()))
    }

    async fn update_key(&self, change: &KeyChange, key: &str, mut current: String) -> Result<()> {
        for _ in 0..MAX_ATTEMPTS {
            self.require_running()?;
            let Some(desired) = self.next_record(change, &current)? else {
                return Ok(());
            };
            let result = self
                .transport
                .compare_set(key.to_owned(), current, desired.clone())
                .await?;
            if result == desired {
                return Ok(());
            }
            current = result;
        }
        Err(Error::runtime("TCPStore key publication kept conflicting"))
    }

    /// Publish key changes: add/remove this disk's UUID in each key record.
    async fn on_key_changes(&self, changes: KeyChanges) -> Result<()> {
        self.await_registered().await?;
        // Validate the whole batch before the first write.
        for change in changes.iter() {
            self.disk_uuid(change)?;
        }
        // No fencing reads: a second incarnation with access to the same disks starts only after
        // this one is dead (docs/tcpstore.md, "Lifetime assumption"). Changes run in rounds of
        // distinct keys (repeated keys keep their order); within a round all reads, then all
        // compare-and-sets, are pipelined. Only conflicting keys retry singly.
        let mut next = 0;
        while next < changes.len() {
            let mut round: Vec<&KeyChange> = Vec::new();
            let mut keys: Vec<String> = Vec::new();
            let mut seen = BTreeSet::new();
            while next < changes.len() && round.len() < MAX_ROUND {
                let key = self.object_key(&changes[next].identity);
                if !seen.insert(key.clone()) {
                    break;
                }
                round.push(&changes[next]);
                keys.push(key);
                next += 1;
            }
            let currents = self.read_many(keys.clone()).await?;
            let mut writes: Vec<CasRequest> = Vec::new();
            let mut origin: Vec<usize> = Vec::new();
            for (index, change) in round.iter().enumerate() {
                self.require_running()?;
                if let Some(desired) = self.next_record(change, &currents[index])? {
                    writes.push(CasRequest {
                        key: keys[index].clone(),
                        expected: currents[index].clone(),
                        desired,
                    });
                    origin.push(index);
                }
            }
            let results = self.transport.compare_set_many(&writes).await?;
            for (index, result) in results.into_iter().enumerate() {
                let write = &writes[index];
                if result != write.desired {
                    self.update_key(round[origin[index]], &write.key, result)
                        .await?;
                }
            }
        }
        Ok(())
    }

    /// `Ok(None)` when the disk's owner is not current (retired, offline, expired, unknown, a
    /// different incarnation, or a member record that is unusable); `Err` for a corrupt disk
    /// record. `members` caches the owners' member records (`None`: unusable record).
    fn resolve_disk(
        &self,
        disk: &Map<String, Value>,
        members: &BTreeMap<String, Option<Map<String, Value>>>,
    ) -> Result<Option<String>> {
        let get = |name: &str| -> Result<String> { text(field(disk, name)?) };
        let owner = get("owner")?;
        let instance = get("instance")?;
        if owner.is_empty()
            || instance.is_empty()
            || get("disk_uuid")?.is_empty()
            || get("generation")?.is_empty()
        {
            return Err(Error::runtime("invalid TCPStore disk identity"));
        }
        if get("status")? != "online" {
            return Ok(None);
        }
        if owner == self.name {
            return Ok((instance == self.incarnation).then_some(owner));
        }
        let Some(Some(member)) = members.get(&owner) else {
            return Ok(None);
        };
        // A member record that cannot be used (malformed, or rejected by the peer directory) makes
        // that owner unavailable for this lookup, like an unknown owner; the discovery logs it.
        let current = self
            .observe(&owner, member)
            .and_then(|()| Ok(online(member)? && text(field(member, "instance")?)? == instance));
        Ok(current.unwrap_or(false).then_some(owner))
    }

    /// Resolve the owners of `identities`: key records, then disk records, then the owners'
    /// member records (three pipelined round trips). Missing keys and empty lists are misses, and
    /// so are keys whose disks have no live owner; corrupt catalog records are errors.
    async fn find_remote(&self, identities: Vec<ObjectIdentity>) -> Result<LocationHints> {
        self.await_registered().await?;
        let keys = identities.iter().map(|i| self.object_key(i)).collect();
        let values = self.read_many(keys).await?;
        let mut disk_ids: Vec<String> = Vec::new();
        let mut seen_disks = BTreeSet::new();
        for value in &values {
            for uuid in uuid_list(value)? {
                let uuid = text(&uuid)?;
                if seen_disks.insert(uuid.clone()) {
                    disk_ids.push(uuid);
                }
            }
        }
        let disk_keys = disk_ids.iter().map(|u| self.disk_key(u)).collect();
        let disk_values = self.read_many(disk_keys).await?;
        let disk_records: BTreeMap<&String, &String> = disk_ids.iter().zip(&disk_values).collect();
        let mut owners: Vec<String> = Vec::new();
        let mut seen_owners = BTreeSet::new();
        for record in &disk_values {
            // A malformed record is reported with the same error when the disk is resolved.
            let Ok(parsed) = object(record) else { continue };
            if let Some(owner) = parsed.get("owner").and_then(Value::as_str) {
                if owner != self.name && seen_owners.insert(owner.to_owned()) {
                    owners.push(owner.to_owned());
                }
            }
        }
        let member_keys = owners.iter().map(|o| self.member_key(o)).collect();
        let member_records = self.read_many(member_keys).await?;
        let mut members: BTreeMap<String, Option<Map<String, Value>>> = BTreeMap::new();
        for (owner, record) in owners.iter().zip(&member_records) {
            members.insert(owner.clone(), object(record).ok());
        }
        let mut owner_of_disk: BTreeMap<String, Option<String>> = BTreeMap::new();
        let mut result = LocationHints::new();
        for (identity, value) in identities.iter().zip(&values) {
            let mut found: Vec<String> = Vec::new();
            for uuid in uuid_list(value)? {
                let id = text(&uuid)?;
                let owner = match owner_of_disk.get(&id) {
                    Some(owner) => owner.clone(),
                    None => {
                        let record = disk_records[&id];
                        if record.is_empty() {
                            return Err(Error::runtime("unresolved TCPStore disk"));
                        }
                        let owner = self.resolve_disk(&object(record)?, &members)?;
                        owner_of_disk.insert(id, owner.clone());
                        owner
                    }
                };
                if let Some(owner) = owner {
                    if !found.contains(&owner) {
                        found.push(owner);
                    }
                }
            }
            // Keys without a live owner (missing, no announced disks, only retired or unknown
            // owners) are absent from the result.
            if !found.is_empty() {
                result.insert(identity.clone(), found);
            }
        }
        Ok(result)
    }

    async fn retire(&self) -> Result<()> {
        let published: Vec<(String, String)> =
            self.st.borrow().published.values().cloned().collect();
        for (uuid, record) in published {
            // Best effort: readers also check the owner's liveness.
            let Ok(Value::Object(mut offline)) = serde_json::from_str::<Value>(&record) else {
                continue;
            };
            offline.insert("status".into(), Value::String("offline".into()));
            let desired = Value::Object(offline).to_string();
            let _ = self
                .transport
                .compare_set(self.disk_key(&uuid), record, desired)
                .await;
        }
        let key = self.member_key(&self.name);
        let mut current = self.read(key.clone()).await?;
        for _ in 0..MAX_ATTEMPTS {
            let mut record = object(&current)?;
            let ours = record.get("instance").and_then(Value::as_str)
                == Some(self.incarnation.as_str())
                && record.get("epoch").and_then(Value::as_u64) == Some(self.epoch.get());
            if record.is_empty() || !ours {
                return Ok(());
            }
            record.insert("online".into(), Value::Bool(false));
            let desired = Value::Object(record).to_string();
            let result = self
                .transport
                .compare_set(key.clone(), current, desired.clone())
                .await?;
            if result == desired {
                return Ok(());
            }
            current = result;
        }
        Ok(())
    }
}

impl RemoteKeyLookup for TcpStoreClient {
    fn find_remote(&self, ids: Vec<ObjectIdentity>) -> LocalBoxFuture<'_, Result<LocationHints>> {
        Box::pin(TcpStoreClient::find_remote(self, ids))
    }

    fn provider(&self) -> &str {
        "tcpstore"
    }
}

impl KeyChangeObserver for TcpStoreClient {
    fn on_key_changes(&self, changes: KeyChanges) -> LocalBoxFuture<'_, Result<()>> {
        Box::pin(TcpStoreClient::on_key_changes(self, changes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_parse_strictly() {
        assert!(object("").unwrap().is_empty());
        assert!(object("[]").is_err());
        assert!(object("{").is_err());
        assert!(uuid_list("").unwrap().is_empty());
        assert_eq!(uuid_list("[\"a\"]").unwrap().len(), 1);
        assert!(uuid_list("{}").is_err());
    }

    #[test]
    fn online_needs_transfer_flag_and_fresh_heartbeat() {
        let record = |online: bool, age: i64, transfer: bool| {
            let mut v = json!({"online": online, "timestamp": unix_secs_now() - age});
            if transfer {
                v["transfer"] = json!({});
            }
            object(&v.to_string()).unwrap()
        };
        assert!(online(&record(true, 0, true)).unwrap());
        assert!(!online(&record(false, 0, true)).unwrap());
        assert!(!online(&record(true, 6, true)).unwrap());
        assert!(!online(&record(true, 0, false)).unwrap());
        assert!(!online(&Map::new()).unwrap());
    }
}
