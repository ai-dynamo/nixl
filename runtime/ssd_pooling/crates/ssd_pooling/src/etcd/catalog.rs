// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! This agent's side of the etcd disk catalog: disk ids and key locations.
//!
//! Topics under `<PF>/ssd_pooling/`: `diskuuid/<uuid>`, `diskid-next`, `diskid-lookup/<id>`,
//! `keyloc/<namespace>/<key>` (comma separated decimal disk ids).

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashSet};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::codec::disk_ids;
use super::http::HttpClient;
use super::kv::{
    delete_request, modified_at, put_request, range_request, range_value, responses, succeeded,
    value_is, StoredValue,
};
use crate::error::{Error, Result};
use crate::events::KeyChange;
use crate::types::{DeviceId, KeyChangeKind};

const MAX_CATALOG_ATTEMPTS: usize = 32;
/// Most distinct keyloc keys per transaction (etcd `--max-txn-ops` defaults to 128).
const MAX_BATCH_KEYS: usize = 64;
/// A chunk is closed once it holds this much key text (keeps requests under 1.5 MiB).
const MAX_BATCH_KEY_BYTES: usize = 128 * 1024;
const DISK_WAIT: Duration = Duration::from_secs(10);

/// A local disk to publish in the catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EtcdDisk {
    /// Local device id.
    pub device_id: DeviceId,
    /// Stable disk UUID.
    pub uuid: String,
    /// Generation of the disk file.
    pub generation: String,
    /// NUMA node of the disk.
    pub numa_node: Option<i32>,
}

#[derive(Clone)]
struct PublishedDisk {
    id: u32,
    record: String,
}

struct PendingUpdate {
    key: String,
    disk_id: u32,
    remove: bool,
}

#[derive(Default)]
struct Plan {
    write: bool,
    erase: bool,
    value: String,
}

fn csv(ids: &[u32]) -> String {
    ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
}

fn parse_ids(text: &str) -> Result<Vec<u32>> {
    disk_ids(text).map_err(|e| Error::runtime(e.to_string()))
}

fn parse_disk_id(text: &str) -> Result<u32> {
    match text.parse::<u32>() {
        Ok(id) if id != 0 && text.bytes().all(|c| c.is_ascii_digit()) => Ok(id),
        _ => Err(Error::runtime("invalid ETCD disk ID")),
    }
}

fn plan_update(current: Option<&StoredValue>, id: u32, remove: bool) -> Result<Plan> {
    let mut ids = match current {
        Some(c) => parse_ids(&c.value)?,
        None => Vec::new(),
    };
    let listed = ids.iter().position(|&i| i == id);
    if remove {
        let Some(pos) = listed else {
            return Ok(Plan::default());
        };
        ids.remove(pos);
        let value = csv(&ids);
        return Ok(Plan {
            write: true,
            erase: value.is_empty(),
            value,
        });
    }
    if listed.is_some() {
        return Ok(Plan::default());
    }
    ids.push(id);
    Ok(Plan {
        write: true,
        erase: false,
        value: csv(&ids),
    })
}

/// Disk-id allocation and keyloc announcements of one agent.
pub(super) struct DiskCatalog {
    http: HttpClient,
    name: String,
    incarnation: String,
    root: String,
    usable: Box<dyn Fn() -> bool>,
    disks: RefCell<Vec<EtcdDisk>>,
    published: RefCell<BTreeMap<DeviceId, PublishedDisk>>,
    registered: Cell<bool>,
    batch_attempts: Cell<usize>,
}

impl DiskCatalog {
    /// `root` is `<PF>/ssd_pooling/`; `usable` tells whether the owning client still runs and is
    /// not fenced.
    pub(super) fn new(
        http: HttpClient,
        name: String,
        incarnation: String,
        root: String,
        usable: Box<dyn Fn() -> bool>,
    ) -> Self {
        DiskCatalog {
            http,
            name,
            incarnation,
            root,
            usable,
            disks: RefCell::new(Vec::new()),
            published: RefCell::new(BTreeMap::new()),
            registered: Cell::new(false),
            batch_attempts: Cell::new(4),
        }
    }

    /// Set the disks to publish; once, before [`register_all`](Self::register_all).
    pub(super) fn set_disks(&self, disks: Vec<EtcdDisk>) {
        *self.disks.borrow_mut() = disks;
    }

    /// All disks have ids and records.
    pub(super) fn registered(&self) -> bool {
        self.registered.get()
    }

    /// Test hook: whole-chunk attempts before the per-key path (default 4; 0 forces it).
    pub(super) fn set_batch_attempts_for_test(&self, attempts: usize) {
        self.batch_attempts.set(attempts);
    }

    /// Catalog id of a registered local device.
    pub(super) fn disk_id(&self, device: DeviceId) -> Option<u32> {
        self.published.borrow().get(&device).map(|d| d.id)
    }

    /// Give every disk an id (stable per UUID) and publish its record.
    pub(super) async fn register_all(&self) -> Result<()> {
        let disks = self.disks.borrow().clone();
        let mut published = BTreeMap::new();
        for disk in &disks {
            published.insert(disk.device_id, self.register_disk(disk).await?);
        }
        *self.published.borrow_mut() = published;
        self.registered.set(true);
        Ok(())
    }

    async fn register_disk(&self, disk: &EtcdDisk) -> Result<PublishedDisk> {
        let mut fields = json!({
            "owner": self.name,
            "instance_id": self.incarnation,
            "disk_uuid": disk.uuid,
            "generation": disk.generation,
            "status": "online",
        });
        if let Some(n) = disk.numa_node {
            fields["numa_node"] = json!(n);
        }
        let record = fields.to_string();
        let root = &self.root;
        let uuid_key = format!("{root}diskuuid/{}", disk.uuid);
        let next_key = format!("{root}diskid-next");
        for _ in 0..MAX_CATALOG_ATTEMPTS {
            if !(self.usable)() {
                return Err(Error::runtime("ETCD disk registration unavailable"));
            }
            // A disk keeps its id across restarts, which preserves the locations of its keys.
            let read = self
                .http
                .request(
                    "/v3/kv/txn",
                    &json!({"success": [range_request(&uuid_key), range_request(&next_key)]}),
                )
                .await?;
            let resp = responses(&read)?;
            if resp.len() != 2 {
                return Err(Error::runtime("invalid ETCD disk catalog response"));
            }
            if let Some(known) = range_value(&resp[0])? {
                let id = parse_disk_id(&known.value)?;
                self.http
                    .request(
                        "/v3/kv/put",
                        &json!({
                            "key": super::kv::b64(&format!("{root}diskid-lookup/{id}")),
                            "value": super::kv::b64(&record),
                        }),
                    )
                    .await?;
                return Ok(PublishedDisk { id, record });
            }
            let next = range_value(&resp[1])?;
            let id = match &next {
                Some(n) => parse_disk_id(&n.value)?,
                None => 1,
            };
            let claim = json!({
                "key": super::kv::b64(&uuid_key),
                "target": "CREATE",
                "result": "EQUAL",
                "create_revision": "0",
            });
            let request = json!({
                "compare": [modified_at(&next_key, next.as_ref().map_or(0, |n| n.revision)), claim],
                "success": [
                    put_request(&next_key, &(id + 1).to_string()),
                    put_request(&uuid_key, &id.to_string()),
                    put_request(&format!("{root}diskid-lookup/{id}"), &record),
                ],
            });
            if succeeded(&self.http.request("/v3/kv/txn", &request).await?) {
                return Ok(PublishedDisk { id, record });
            }
        }
        Err(Error::runtime("ETCD disk ID allocation kept conflicting"))
    }

    /// Mark the disk records of this incarnation offline.
    pub(super) async fn retire(&self) -> Result<()> {
        let disks: Vec<PublishedDisk> = self.published.borrow().values().cloned().collect();
        for disk in disks {
            let mut retired: Value =
                serde_json::from_str(&disk.record).map_err(|e| Error::runtime(e.to_string()))?;
            retired["status"] = json!("offline");
            let key = format!("{}diskid-lookup/{}", self.root, disk.id);
            let request = json!({
                "compare": [value_is(&key, &disk.record)],
                "success": [put_request(&key, &retired.to_string())],
            });
            self.http.request("/v3/kv/txn", &request).await?;
        }
        Ok(())
    }

    async fn await_registered(&self) -> Result<()> {
        let deadline = Instant::now() + DISK_WAIT;
        while !self.registered.get() {
            if !(self.usable)() || Instant::now() >= deadline {
                return Err(Error::runtime("ETCD disks are not registered"));
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        Ok(())
    }

    async fn announce_key(&self, key: &str, id: u32) -> Result<()> {
        let mut revision = 0; // assume a new key; a conflict returns the current value
        let mut current = String::new();
        for _ in 0..MAX_CATALOG_ATTEMPTS {
            let value = if current.is_empty() {
                id.to_string()
            } else {
                format!("{current},{id}")
            };
            let request = json!({
                "compare": [modified_at(key, revision)],
                "success": [put_request(key, &value)],
                "failure": [range_request(key)],
            });
            let result = self.http.request("/v3/kv/txn", &request).await?;
            if succeeded(&result) {
                return Ok(());
            }
            let resp = responses(&result)?;
            if resp.len() != 1 {
                return Err(Error::runtime("invalid ETCD keyloc response"));
            }
            let found = range_value(&resp[0])?;
            (current, revision) = match &found {
                Some(f) => (f.value.clone(), f.revision),
                None => (String::new(), 0),
            };
            if found.is_some() && parse_ids(&current)?.contains(&id) {
                return Ok(());
            }
        }
        Err(Error::runtime("ETCD keyloc update kept conflicting"))
    }

    async fn drop_key(&self, key: &str, id: u32) -> Result<()> {
        let read = self
            .http
            .request("/v3/kv/txn", &json!({"success": [range_request(key)]}))
            .await?;
        let resp = responses(&read)?;
        if resp.len() != 1 {
            return Err(Error::runtime("invalid ETCD keyloc response"));
        }
        let mut found = range_value(&resp[0])?;
        for _ in 0..MAX_CATALOG_ATTEMPTS {
            let Some(current) = &found else {
                return Ok(()); // nothing published
            };
            let plan = plan_update(Some(current), id, true)?;
            if !plan.write {
                return Ok(());
            }
            let request = json!({
                "compare": [modified_at(key, current.revision)],
                "success": [if plan.erase { delete_request(key) } else { put_request(key, &plan.value) }],
                "failure": [range_request(key)],
            });
            let result = self.http.request("/v3/kv/txn", &request).await?;
            if succeeded(&result) {
                return Ok(());
            }
            let resp = responses(&result)?;
            if resp.len() != 1 {
                return Err(Error::runtime("invalid ETCD keyloc response"));
            }
            found = range_value(&resp[0])?;
        }
        Err(Error::runtime("ETCD keyloc update kept conflicting"))
    }

    async fn apply_chunk(&self, chunk: Vec<PendingUpdate>) -> Result<()> {
        let mut current: Vec<Option<StoredValue>> = vec![None; chunk.len()];
        let ranges: Vec<Value> = chunk.iter().map(|u| range_request(&u.key)).collect();
        let read_all = |result: &Value, current: &mut Vec<Option<StoredValue>>| -> Result<()> {
            let resp = responses(result)?;
            if resp.len() != chunk.len() {
                return Err(Error::runtime("invalid ETCD keyloc response"));
            }
            for (slot, r) in current.iter_mut().zip(resp) {
                *slot = range_value(r)?;
            }
            Ok(())
        };
        // Stores start from "the keys are new"; a conflict returns the current values.
        // Removals need the current sets first.
        if chunk.iter().any(|u| u.remove) {
            let result = self
                .http
                .request("/v3/kv/txn", &json!({"success": ranges}))
                .await?;
            read_all(&result, &mut current)?;
        }
        let attempts = self.batch_attempts.get();
        for attempt in 0..attempts {
            let mut compare = Vec::new();
            let mut success = Vec::new();
            for (u, cur) in chunk.iter().zip(&current) {
                let plan = plan_update(cur.as_ref(), u.disk_id, u.remove)?;
                if !plan.write {
                    continue;
                }
                compare.push(modified_at(&u.key, cur.as_ref().map_or(0, |c| c.revision)));
                success.push(if plan.erase {
                    delete_request(&u.key)
                } else {
                    put_request(&u.key, &plan.value)
                });
            }
            if success.is_empty() {
                return Ok(());
            }
            let request = json!({"compare": compare, "success": success, "failure": ranges});
            let result = self.http.request("/v3/kv/txn", &request).await?;
            if succeeded(&result) {
                return Ok(());
            }
            if attempt + 1 < attempts {
                read_all(&result, &mut current)?;
            }
        }
        // Contended: settle the keys one at a time (each retries on its own).
        tracing::warn!(
            "ETCD keyloc chunk of {} keys kept conflicting; updating the keys one at a time",
            chunk.len()
        );
        for u in &chunk {
            if u.remove {
                self.drop_key(&u.key, u.disk_id).await?;
            } else {
                self.announce_key(&u.key, u.disk_id).await?;
            }
        }
        Ok(())
    }

    /// Apply key changes in order: STORED adds the disk id to `keyloc`, REMOVED drops it
    /// (deleting the key when the set becomes empty). Both are idempotent.
    ///
    /// Chunks hold at most 64 distinct keys (a repeated key starts a new chunk). Waits up to
    /// 10 s for [`register_all`](Self::register_all). Precondition: every change names a
    /// registered disk of this agent (unknown devices fail with `ValueError`).
    pub(super) async fn announce(&self, keys: &[KeyChange]) -> Result<()> {
        self.await_registered().await?;
        let root = &self.root;
        let mut chunk: Vec<PendingUpdate> = Vec::new();
        let mut in_chunk: HashSet<String> = HashSet::new();
        let mut bytes = 0usize;
        for change in keys {
            let id = self
                .disk_id(change.device_id)
                .ok_or_else(|| Error::invalid(format!("unknown device {}", change.device_id)))?;
            let location = format!(
                "{root}keyloc/{}/{}",
                change.identity.0,
                String::from_utf8_lossy(&change.identity.1)
            );
            if in_chunk.contains(&location)
                || chunk.len() >= MAX_BATCH_KEYS
                || bytes >= MAX_BATCH_KEY_BYTES
            {
                self.apply_chunk(std::mem::take(&mut chunk)).await?;
                in_chunk.clear();
                bytes = 0;
            }
            in_chunk.insert(location.clone());
            bytes += location.len();
            chunk.push(PendingUpdate {
                key: location,
                disk_id: id,
                remove: change.kind == KeyChangeKind::Removed,
            });
        }
        if !chunk.is_empty() {
            self.apply_chunk(chunk).await?;
        }
        Ok(())
    }
}
