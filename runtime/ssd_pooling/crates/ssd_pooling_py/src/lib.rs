// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! PyO3 extension module `nixl.ssd_pooling._native`.
//!
//! Config parsing order, type checks, exception classes and result shapes are part of the
//! Python API contract. Every call into [`SsdPoolingAgent`] runs with the GIL released, except
//! `info()` (see there).
//!
//! Notes (each is also commented where it occurs):
//! - `disk_snapshot_interval_ms` uses integral u64 milliseconds, matching Python time
//!   settings; Rust accepts the finer precision and wider range of `Duration`.
//! - `traceparent` parents the batch's root span when the module is built with the `otel`
//!   feature and an OTLP endpoint is configured (`runtime/ssd_pooling/docs/telemetry.md`).
//! - Argument cast failures are `RuntimeError`s whose message starts with "Unable to cast"
//!   (`cast_err`).
//! - Lookup and key-change callback failures are `Result`s of the Rust callback types; the
//!   exception is printed with `PyErr::print` and the batch counts as failed.
//! - `disk_capacity` takes its timeout in milliseconds (`timeout_ms`, default 2000), like the
//!   `*_ms` settings of the config; the Rust method takes a `Duration`. Its results are dicts
//!   with a `reachable` flag instead of the `DiskCapacityEntry` enum.
//! - `Agent` has no closed state of its own: after `close()` the native agent rejects calls
//!   (`SsdPoolingAgent` returns "Agent is closed").
//!
//! The Python key lookup callable runs inline on the agent thread: a slow or GIL-contended
//! callable stalls that agent (all its loads and NIXL progress), see
//! `runtime/ssd_pooling/docs/design.md`.

// False positives of clippy::useless_conversion in the PyO3 0.22 `#[pymethods]` expansion. The
// lint fires on code generated outside the annotated `impl`, so it cannot be scoped to it; the
// only code in this crate is the binding.
#![allow(clippy::useless_conversion)]

mod logging;

use std::collections::BTreeMap;
use std::mem::ManuallyDrop;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PySequence, PyString, PyTuple};
use ssd_pooling::agent::{IndexRegionDescriptor, SsdPoolingAgent};
use ssd_pooling::types::{
    AgentConfig, BatchResult, BufferDescriptor, DeviceConfig, DiskCapacity, DiskCapacityEntry,
    DiskConfig, EvictionConfig, EvictionPolicy, IoBackend, KeyChangeCallback, KeyChangeEvent,
    KeyChangeKind, KeyLookupMethod, LocationHints, MetadataLookup, ObjectDescriptor,
    ObjectIdentity, PeerDiscoveryMethod, PeerEndpoint, PlacementPolicy, TransferMetadata,
    UcxConfig, UcxGroupConfig,
};
use ssd_pooling::{Error, ErrorKind};

type Obj<'py> = Bound<'py, PyAny>;

/// One disk of `disk_capacity` as a dict.
fn disk_to_py<'py>(py: Python<'py>, d: &DiskCapacity) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("device_id", d.device_id)?;
    out.set_item("disk_uuid", &d.disk_uuid)?;
    out.set_item("generation", &d.generation)?;
    out.set_item("status", d.status.text())?;
    out.set_item("unit_bytes", d.unit_bytes)?;
    out.set_item("capacity_bytes", d.capacity_bytes)?;
    out.set_item("used_bytes", d.used_bytes)?;
    out.set_item("reserved_bytes", d.reserved_bytes)?;
    out.set_item("free_bytes", d.free_bytes)?;
    out.set_item("pending_reclaim_bytes", d.pending_reclaim_bytes)?;
    out.set_item("live_records", d.live_records)?;
    Ok(out)
}

/// One agent's entry of `disk_capacity` as a dict (`reachable` tells the two shapes apart).
fn capacity_entry_to_py<'py>(
    py: Python<'py>,
    entry: &DiskCapacityEntry,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    match entry {
        DiskCapacityEntry::Disks(p) => {
            out.set_item("reachable", true)?;
            out.set_item("agent", &p.agent)?;
            out.set_item("incarnation", &p.incarnation)?;
            out.set_item("sampled_at_ms", p.sampled_at_ms)?;
            out.set_item("received_at_ms", p.received_at_ms)?;
            out.set_item("age_ms", p.age_ms)?;
            let disks = PyList::empty(py);
            for d in &p.disks {
                disks.append(disk_to_py(py, d)?)?;
            }
            out.set_item("disks", disks)?;
        }
        DiskCapacityEntry::Unreachable { reason } => {
            out.set_item("reachable", false)?;
            out.set_item("reason", reason)?;
        }
    }
    Ok(out)
}

/// `log_target` and `log_level`: the Rust log records of the process (docs in logging.rs). They
/// are read here only; the Rust `AgentConfig` has no such fields.
fn read_logging(config: &Bound<'_, PyDict>) -> PyResult<logging::Settings> {
    let mut r = logging::Settings::default();
    if let Some(x) = get(config, "log_target")? {
        r.target = match read_string(&x, "log_target")?.as_str() {
            "python" => logging::Target::Python,
            "stderr" => logging::Target::Stderr,
            _ => return Err(value_err("log_target must be \"python\" or \"stderr\"")),
        };
    }
    if let Some(x) = get(config, "log_level")? {
        r.level = match read_string(&x, "log_level")?.as_str() {
            "off" => log::LevelFilter::Off,
            "error" => log::LevelFilter::Error,
            "warn" => log::LevelFilter::Warn,
            "info" => log::LevelFilter::Info,
            "debug" => log::LevelFilter::Debug,
            "trace" => log::LevelFilter::Trace,
            _ => return Err(value_err(
                "log_level must be \"off\", \"error\", \"warn\", \"info\", \"debug\" or \"trace\"",
            )),
        };
    }
    Ok(r)
}

fn to_py_err(e: Error) -> PyErr {
    let msg = e.to_string();
    match e.kind() {
        ErrorKind::Value => PyValueError::new_err(msg),
        ErrorKind::Runtime => PyRuntimeError::new_err(msg),
    }
}

fn type_err(msg: impl Into<String>) -> PyErr {
    PyTypeError::new_err(msg.into())
}

fn value_err(msg: impl Into<String>) -> PyErr {
    PyValueError::new_err(msg.into())
}

/// `isinstance(v, int) and not isinstance(v, bool)`.
fn is_plain_int(v: &Obj<'_>) -> bool {
    v.is_instance_of::<PyInt>() && !v.is_instance_of::<PyBool>()
}

/// Non-`str` -> TypeError.
fn read_string(v: &Obj<'_>, field: &str) -> PyResult<String> {
    if !v.is_instance_of::<PyString>() {
        return Err(type_err(format!("{field} must be a string")));
    }
    v.extract::<String>()
}

/// Nonnegative 64-bit integer; bool is not an integer.
fn read_count(v: &Obj<'_>, field: &str) -> PyResult<u64> {
    if !is_plain_int(v) {
        return Err(type_err(format!("{field} must be an integer")));
    }
    v.extract::<u64>()
        .map_err(|_| value_err(format!("{field} must be a nonnegative 64-bit integer")))
}

/// Any C `int`; the native Agent rejects negatives.
fn read_numa(v: &Obj<'_>, field: &str) -> PyResult<i32> {
    if !is_plain_int(v) {
        return Err(type_err(format!("{field} must be an integer")));
    }
    v.extract::<i64>()
        .ok()
        .and_then(|n| i32::try_from(n).ok())
        .ok_or_else(|| value_err(format!("{field} is out of range")))
}

/// Ints are rejected.
fn read_bool(v: &Obj<'_>, field: &str) -> PyResult<bool> {
    if !v.is_instance_of::<PyBool>() {
        return Err(type_err(format!("{field} must be a bool")));
    }
    v.extract::<bool>()
}

/// `dict.contains(key)` then `dict[key]`: `Ok(None)` when absent.
fn get<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<Obj<'py>>> {
    d.get_item(key)
}

/// `dict[key]`: missing -> KeyError.
fn req<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Obj<'py>> {
    get(d, key)?.ok_or_else(|| PyKeyError::new_err(key.to_owned()))
}

fn as_dict<'a, 'py>(v: &'a Obj<'py>, msg: &str) -> PyResult<&'a Bound<'py, PyDict>> {
    v.cast::<PyDict>().map_err(|_| type_err(msg))
}

/// Cast failures surface as RuntimeError; the exception class and the "Unable to cast" prefix
/// are the contract (tests/test_api.py checks both).
fn cast_err(what: &str) -> PyErr {
    PyRuntimeError::new_err(format!(
        "Unable to cast Python instance to a native type ({what})"
    ))
}

fn clamp_us(v: u64, max: u64) -> Duration {
    Duration::from_micros(v.min(max))
}

fn clamp_ms(v: u64, max: u64) -> Duration {
    Duration::from_millis(v.min(max))
}

fn read_staging_numa(v: &Obj<'_>) -> PyResult<BTreeMap<u64, i32>> {
    let d = as_dict(v, "staging_device_numa_nodes must be a dict")?;
    let mut out = BTreeMap::new();
    for (k, val) in d.iter() {
        let dev = read_count(&k, "staging_device_numa_nodes device ID")?;
        let node = read_numa(&val, "staging_device_numa_nodes node")?;
        out.entry(dev).or_insert(node);
    }
    Ok(out)
}

fn read_placement(v: &Obj<'_>) -> PyResult<PlacementPolicy> {
    let d = as_dict(v, "placement_policy must be a dict")?;
    let t = get(d, "type")?.ok_or_else(|| PyKeyError::new_err("placement_policy needs a type"))?;
    if !t.is_instance_of::<PyString>() {
        return Err(type_err("placement_policy type must be a string"));
    }
    match t.extract::<String>()?.as_str() {
        "ALWAYS_LOCAL" => Ok(PlacementPolicy::AlwaysLocal),
        "AUTO" => Ok(PlacementPolicy::Auto),
        "RR" => Ok(PlacementPolicy::Rr),
        _ => Err(value_err(
            "placement_policy type must be ALWAYS_LOCAL, AUTO or RR",
        )),
    }
}

fn read_watermark(d: &Bound<'_, PyDict>, name: &str) -> PyResult<f64> {
    let v = req(d, name)?;
    if v.is_instance_of::<PyBool>()
        || !(v.is_instance_of::<PyInt>() || v.is_instance_of::<PyFloat>())
    {
        return Err(type_err(format!("eviction_policy {name} must be a number")));
    }
    v.extract::<f64>()
}

fn read_eviction(v: &Obj<'_>) -> PyResult<EvictionConfig> {
    let d = as_dict(v, "eviction_policy must be a dict")?;
    let t = get(d, "type")?.ok_or_else(|| PyKeyError::new_err("eviction_policy needs a type"))?;
    let mut out = EvictionConfig::default();
    if t.is_none() {
        out.policy = EvictionPolicy::None;
    } else if !t.is_instance_of::<PyString>() {
        return Err(type_err("eviction_policy type must be a string or None"));
    } else {
        match t.extract::<String>()?.as_str() {
            "NONE" => out.policy = EvictionPolicy::None,
            "LRU" => out.policy = EvictionPolicy::Lru,
            _ => return Err(value_err("eviction_policy type must be NONE, LRU or None")),
        }
    }
    if get(d, "high_watermark")?.is_some() {
        out.high_watermark = read_watermark(d, "high_watermark")?;
    }
    if get(d, "low_watermark")?.is_some() {
        out.low_watermark = read_watermark(d, "low_watermark")?;
    }
    Ok(out)
}

/// `(address, length, device_id)` or with a fourth NUMA element.
fn read_buffer(v: &Obj<'_>) -> PyResult<BufferDescriptor> {
    if v.is_instance_of::<PyString>() {
        return Err(type_err("a buffer descriptor must be a tuple"));
    }
    let seq = v
        .cast::<PySequence>()
        .map_err(|_| type_err("a buffer descriptor must be a tuple"))?;
    let len = seq.len()?;
    if len != 3 && len != 4 {
        return Err(cast_err("buffer descriptor length"));
    }
    let address = seq
        .get_item(0)?
        .extract::<u64>()
        .map_err(|_| cast_err("address"))?;
    let length = seq
        .get_item(1)?
        .extract::<u64>()
        .map_err(|_| cast_err("length"))?;
    let device_id = seq
        .get_item(2)?
        .extract::<i32>()
        .map_err(|_| cast_err("device_id"))?;
    let mut numa_node = None;
    if len == 4 {
        let n = seq.get_item(3)?;
        if !n.is_none() {
            numa_node = Some(read_numa(&n, "numa_node")?);
        }
    }
    Ok(BufferDescriptor {
        address,
        length,
        device_id,
        numa_node,
    })
}

fn read_transfer(v: &Obj<'_>) -> PyResult<TransferMetadata> {
    let d = as_dict(v, "transfer must be a dict")?;
    let (backend, metadata) = match (get(d, "backend")?, get(d, "metadata")?) {
        (Some(b), Some(m)) => (b, m),
        _ => return Err(value_err("transfer requires backend and metadata")),
    };
    let blob = metadata
        .cast::<PyBytes>()
        .map_err(|_| type_err("transfer metadata must be bytes"))?
        .as_bytes()
        .to_vec();
    Ok(TransferMetadata {
        backend: read_string(&backend, "transfer backend")?,
        blob,
    })
}

fn read_endpoint(d: &Bound<'_, PyDict>) -> PyResult<PeerEndpoint> {
    let t = get(d, "transfer")?.ok_or_else(|| value_err("peer endpoint requires transfer"))?;
    Ok(PeerEndpoint {
        transfer: read_transfer(&t)?,
    })
}

fn identities_to_py<'py>(py: Python<'py>, ids: &[ObjectIdentity]) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for (ns, key) in ids {
        list.append(PyTuple::new(
            py,
            [
                ns.into_pyobject(py)?.into_any(),
                PyBytes::new(py, key).into_any(),
            ],
        )?)?;
    }
    Ok(list)
}

fn hints_from_py(returned: &Obj<'_>) -> PyResult<LocationHints> {
    let d = returned
        .cast::<PyDict>()
        .map_err(|_| type_err("metadata lookup must return a dictionary"))?;
    let mut hints = LocationHints::new();
    for (k, v) in d.iter() {
        let id = k
            .cast::<PyTuple>()
            .map_err(|_| type_err("lookup identity must be a tuple"))?;
        let owners = v.cast::<PyList>().ok();
        let key = if id.len() == 2 {
            id.get_item(1)?.cast_into::<PyBytes>().ok()
        } else {
            None
        };
        let (Some(owners), Some(key)) = (owners, key) else {
            return Err(type_err("invalid lookup identity or owner list"));
        };
        let ns = read_string(&id.get_item(0)?, "namespace")?;
        let entry = hints.entry((ns, key.as_bytes().to_vec())).or_default();
        for o in owners.iter() {
            entry.push(read_string(&o, "owner")?);
        }
    }
    Ok(hints)
}

/// Wraps a Python metadata lookup callable; acquires the GIL itself.
fn make_lookup(callable: Py<PyAny>) -> MetadataLookup {
    Arc::new(move |ids: &[ObjectIdentity]| {
        Python::attach(|py| {
            let call = || -> PyResult<LocationHints> {
                let arg = identities_to_py(py, ids)?;
                hints_from_py(callable.bind(py).call1((arg,))?.as_ref())
            };
            // A failing lookup (exception or malformed result) is a lookup failure (the affected
            // objects become ERROR), reported on stderr.
            call().map_err(|err| {
                err.print(py);
                Error::runtime("metadata lookup failed")
            })
        })
    })
}

/// Holds key-change callbacks back until the Python constructor has returned.
#[derive(Default)]
struct StartGate {
    open: Mutex<bool>,
    cv: Condvar,
}

impl StartGate {
    fn wait(&self) {
        let mut g = self.open.lock().unwrap_or_else(|e| e.into_inner());
        while !*g {
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn open(&self) {
        *self.open.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.cv.notify_all();
    }
}

fn event_to_py<'py>(py: Python<'py>, e: &KeyChangeEvent) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item(
        "kind",
        match e.kind {
            KeyChangeKind::Stored => "STORED",
            KeyChangeKind::Removed => "REMOVED",
        },
    )?;
    d.set_item("namespace", &e.namespace)?;
    d.set_item("key", PyBytes::new(py, &e.key))?;
    d.set_item("owner", &e.owner)?;
    d.set_item("numa_node", e.numa_node)?;
    d.set_item("sequence", e.sequence)?;
    Ok(d)
}

/// Wraps a Python key-change callable: waits for the start gate, then takes the GIL once per batch.
fn make_key_change(callable: Py<PyAny>, gate: Arc<StartGate>) -> KeyChangeCallback {
    Arc::new(move |events: Vec<KeyChangeEvent>| {
        gate.wait();
        Python::attach(|py| {
            let call = || -> PyResult<()> {
                let batch = PyList::empty(py);
                for e in &events {
                    batch.append(event_to_py(py, e)?)?;
                }
                callable.bind(py).call1((batch,))?;
                Ok(())
            };
            // Reported on stderr; the notifier counts
            // the failed batch (`key_change_callback_errors`).
            call().map_err(|err| {
                err.print(py);
                Error::runtime("key change callback failed")
            })
        })
    })
}

fn read_ucx_group(v: &Obj<'_>) -> PyResult<UcxGroupConfig> {
    let g = as_dict(v, "ucx.groups entries must be dicts")?;
    for (k, _) in g.iter() {
        let name = read_string(&k, "ucx.groups key")?;
        if name != "numa_node" && name != "devices" {
            return Err(value_err(format!("unknown ucx.groups key: {name}")));
        }
    }
    let (Some(numa), Some(devices)) = (get(g, "numa_node")?, get(g, "devices")?) else {
        return Err(value_err(
            "ucx.groups entries require numa_node and devices",
        ));
    };
    let numa_node = read_numa(&numa, "ucx.groups numa_node")?;
    let list = devices
        .cast::<PyList>()
        .map_err(|_| type_err("ucx.groups devices must be a list"))?;
    let mut out = Vec::new();
    for d in list.iter() {
        out.push(read_string(&d, "ucx.groups device")?);
    }
    Ok(UcxGroupConfig {
        numa_node,
        devices: out,
    })
}

fn read_ucx(v: &Obj<'_>) -> PyResult<UcxConfig> {
    let c = as_dict(v, "ucx must be a dict")?;
    const KNOWN: [&str; 4] = ["grouped", "progress_threads", "pin_progress", "groups"];
    for (k, _) in c.iter() {
        let name = read_string(&k, "ucx key")?;
        if !KNOWN.contains(&name.as_str()) {
            return Err(value_err(format!("unknown ucx key: {name}")));
        }
    }
    let mut out = UcxConfig::default();
    if let Some(x) = get(c, "grouped")? {
        out.grouped = read_bool(&x, "ucx.grouped")?;
    }
    if let Some(x) = get(c, "progress_threads")? {
        out.progress_threads = read_bool(&x, "ucx.progress_threads")?;
    }
    if let Some(x) = get(c, "pin_progress")? {
        out.pin_progress = read_bool(&x, "ucx.pin_progress")?;
    }
    if let Some(x) = get(c, "groups")? {
        let list = x
            .cast::<PyList>()
            .map_err(|_| type_err("ucx.groups must be a list"))?;
        for g in list.iter() {
            out.groups.push(read_ucx_group(&g)?);
        }
    }
    Ok(out)
}

fn read_io_backend(v: &Obj<'_>) -> PyResult<IoBackend> {
    match read_string(v, "io_backend")?.as_str() {
        "aio" => Ok(IoBackend::Aio),
        "uring" => Ok(IoBackend::Uring),
        _ => Err(value_err("io_backend must be \"aio\" or \"uring\"")),
    }
}

fn read_disk(v: &Obj<'_>, device_id: u64, direct_io: bool) -> PyResult<DiskConfig> {
    let d = as_dict(v, "a disk must be a dict")?;
    const KNOWN: [&str; 7] = [
        "path",
        "capacity_bytes",
        "unit_bytes",
        "create",
        "min_object_bytes",
        "key_bytes",
        "numa_node",
    ];
    for (k, _) in d.iter() {
        let name = read_string(&k, "disk key")?;
        if !KNOWN.contains(&name.as_str()) {
            return Err(value_err(format!("unknown disk key: {name}")));
        }
    }
    let path = get(d, "path")?.ok_or_else(|| value_err("a disk requires path"))?;
    let mut dev = DeviceConfig {
        device_id,
        path: read_string(&path, "disk path")?,
        direct_io,
        ..Default::default()
    };
    if let Some(x) = get(d, "create")? {
        dev.allow_creation = read_bool(&x, "disk create")?;
    }
    if let Some(x) = get(d, "capacity_bytes")? {
        dev.capacity_bytes = read_count(&x, "disk capacity_bytes")?;
    }
    if let Some(x) = get(d, "unit_bytes")? {
        dev.unit_bytes = read_count(&x, "disk unit_bytes")?;
    }
    if let Some(x) = get(d, "min_object_bytes")? {
        dev.min_object_bytes = read_count(&x, "disk min_object_bytes")?.max(1);
    }
    if let Some(x) = get(d, "key_bytes")? {
        let b = read_count(&x, "disk key_bytes")?;
        dev.max_key_bytes =
            u32::try_from(b).map_err(|_| value_err("disk key_bytes is out of range"))?;
    }
    let mut out = DiskConfig {
        device: dev,
        numa_node: None,
    };
    if let Some(x) = get(d, "numa_node")? {
        out.numa_node = Some(read_numa(&x, "numa_node")?);
    }
    Ok(out)
}

/// A parsed ETCD/TCPStore endpoint dictionary (shared by discovery and key lookup).
enum ServiceEndpoint {
    Etcd {
        hosts: Vec<String>,
    },
    TcpStore {
        host: String,
        port: u16,
        namespace: String,
    },
}

/// Read an ETCD/TCPStore endpoint dictionary; `field` names the config key in error messages.
fn read_service(ep: &Bound<'_, PyDict>, field: &str) -> PyResult<ServiceEndpoint> {
    let ty = read_string(&req(ep, "type")?, &format!("{field}.type"))?;
    if ty == "tcpstore" {
        for (k, _) in ep.iter() {
            let name = read_string(&k, "TCPStore field")?;
            if !matches!(name.as_str(), "type" | "host" | "port" | "namespace") {
                return Err(value_err(format!("unknown TCPStore field: {name}")));
            }
        }
        let port = read_count(&req(ep, "port")?, "TCPStore port")?;
        if port == 0 || port > 65535 {
            return Err(value_err("TCPStore port must be in 1-65535"));
        }
        let host = read_string(&req(ep, "host")?, "TCPStore host")?;
        let namespace = read_string(&req(ep, "namespace")?, "TCPStore namespace")?;
        return Ok(ServiceEndpoint::TcpStore {
            host,
            port: port as u16,
            namespace,
        });
    }
    if ty == "etcd" {
        if get(ep, "username")?.is_some() || get(ep, "password")?.is_some() {
            return Err(value_err(
                "ETCD authentication is not configured by this API",
            ));
        }
        if get(ep, "host")?.is_some() || get(ep, "port")?.is_some() {
            return Err(value_err("ETCD hosts must use URL strings in hosts"));
        }
        let hosts = req(ep, "hosts")?;
        let list = hosts
            .cast::<PyList>()
            .map_err(|_| type_err(format!("{field}.hosts must be a list")))?;
        let mut out = Vec::new();
        for h in list.iter() {
            out.push(read_string(&h, "ETCD host")?);
        }
        return Ok(ServiceEndpoint::Etcd { hosts: out });
    }
    Err(value_err(format!("{field}.type must be etcd or tcpstore")))
}

/// `peer_discovery_method`: an ETCD/TCPStore dictionary or None.
fn read_peer_discovery(x: &Obj<'_>) -> PyResult<Option<PeerDiscoveryMethod>> {
    if let Ok(ep) = x.cast::<PyDict>() {
        return Ok(Some(match read_service(ep, "peer_discovery_method")? {
            ServiceEndpoint::Etcd { hosts } => PeerDiscoveryMethod::Etcd { hosts },
            ServiceEndpoint::TcpStore {
                host,
                port,
                namespace,
            } => PeerDiscoveryMethod::TcpStore {
                host,
                port,
                namespace,
            },
        }));
    }
    if x.is_none() {
        return Ok(None);
    }
    Err(type_err(
        "peer_discovery_method must be an ETCD/TCPStore dictionary or None",
    ))
}

/// `key_lookup_method`: an ETCD/TCPStore dictionary, a lookup callable or None.
fn read_key_lookup(x: &Obj<'_>) -> PyResult<Option<KeyLookupMethod>> {
    if let Ok(ep) = x.cast::<PyDict>() {
        return Ok(Some(match read_service(ep, "key_lookup_method")? {
            ServiceEndpoint::Etcd { hosts } => KeyLookupMethod::Etcd { hosts },
            ServiceEndpoint::TcpStore {
                host,
                port,
                namespace,
            } => KeyLookupMethod::TcpStore {
                host,
                port,
                namespace,
            },
        }));
    }
    if x.is_none() {
        return Ok(None);
    }
    if !x.is_callable() {
        return Err(type_err(
            "key_lookup_method must be an ETCD/TCPStore dictionary, callable or None",
        ));
    }
    Ok(Some(KeyLookupMethod::Callback(make_lookup(
        x.clone().unbind(),
    ))))
}

/// Fixed parse order; unknown keys are ignored.
fn read_config(config: &Bound<'_, PyDict>, gate: &Arc<StartGate>) -> PyResult<AgentConfig> {
    let mut r = AgentConfig::default();
    if let Some(x) = get(config, "name")? {
        r.name = read_string(&x, "name")?;
    }
    if let Some(x) = get(config, "peer_discovery_method")? {
        r.peer_discovery_method = read_peer_discovery(&x)?;
    }
    if let Some(x) = get(config, "key_lookup_method")? {
        r.key_lookup_method = read_key_lookup(&x)?;
    }
    if let Some(x) = get(config, "max_inflight")? {
        if !is_plain_int(&x) {
            return Err(type_err("max_inflight must be an integer"));
        }
        // An int outside the i64 range is a cast error (RuntimeError).
        // A negative value wraps to a huge `usize` is rejected by the Agent's range
        // check (ValueError).
        let limit = x.extract::<i64>().map_err(|_| cast_err("max_inflight"))?;
        r.max_inflight = limit as usize;
    }
    if let Some(x) = get(config, "staging_slots")? {
        r.staging_slots = read_count(&x, "staging_slots")? as usize;
    }
    if let Some(x) = get(config, "staging_slot_bytes")? {
        r.staging_slot_bytes = read_count(&x, "staging_slot_bytes")?;
    }
    if let Some(x) = get(config, "staging_device_numa_nodes")? {
        r.staging_device_numa_nodes = read_staging_numa(&x)?;
    }
    if let Some(x) = get(config, "ucx")? {
        r.ucx = read_ucx(&x)?;
    }
    if let Some(x) = get(config, "pipeline_group_bytes")? {
        r.pipeline_group_bytes = read_count(&x, "pipeline_group_bytes")?;
    }
    if let Some(x) = get(config, "direct_receive")? {
        if !x.is_instance_of::<PyBool>() {
            return Err(type_err("direct_receive must be a bool"));
        }
        r.direct_receive = x.extract::<bool>()?;
    }
    // Larger timeouts are clamped just past the limit, so the Agent rejects them.
    if let Some(x) = get(config, "load_timeout_ms")? {
        r.load_timeout = if x.is_none() {
            None
        } else {
            Some(clamp_ms(read_count(&x, "load_timeout_ms")?, 2_147_483_648))
        };
    }
    if let Some(x) = get(config, "store_timeout_ms")? {
        r.store_timeout = if x.is_none() {
            None
        } else {
            Some(clamp_ms(read_count(&x, "store_timeout_ms")?, 2_147_483_648))
        };
    }
    if let Some(x) = get(config, "numa_node")? {
        r.numa_node = Some(read_numa(&x, "numa_node")?);
    }
    if let Some(x) = get(config, "placement_policy")? {
        r.placement = read_placement(&x)?;
    }
    if let Some(x) = get(config, "eviction_policy")? {
        r.eviction = read_eviction(&x)?;
    }
    if let Some(x) = get(config, "key_change_callback")? {
        if !x.is_callable() {
            return Err(type_err("key_change_callback must be callable"));
        }
        r.key_change_callback = Some(make_key_change(x.unbind(), gate.clone()));
    }
    if let Some(x) = get(config, "replay_existing_keys")? {
        r.replay_existing_keys = read_bool(&x, "replay_existing_keys")?;
    }
    if let Some(x) = get(config, "clean_start")? {
        r.clean_start = read_bool(&x, "clean_start")?;
    }
    if let Some(x) = get(config, "require_new_media")? {
        r.require_new_media = read_bool(&x, "require_new_media")?;
    }
    if let Some(x) = get(config, "require_existing_v2")? {
        r.require_existing_v2 = read_bool(&x, "require_existing_v2")?;
    }
    if let Some(x) = get(config, "ephemeral_index")? {
        r.ephemeral_index = read_bool(&x, "ephemeral_index")?;
    }
    if let Some(x) = get(config, "io_backend")? {
        r.disk_io = read_io_backend(&x)?;
    }
    if let Some(x) = get(config, "disk_poll_interval_us")? {
        r.disk_poll_interval = clamp_us(read_count(&x, "disk_poll_interval_us")?, 2_000_000);
    }
    // Python time settings use integral u64 milliseconds; Rust Duration also supports
    // sub-millisecond precision and a wider seconds range. Defaults and zero rejection agree.
    if let Some(x) = get(config, "disk_snapshot_interval_ms")? {
        r.disk_snapshot_interval =
            Duration::from_millis(read_count(&x, "disk_snapshot_interval_ms")?);
    }
    if let Some(x) = get(config, "disk_snapshot_memory_bytes")? {
        r.disk_snapshot_memory_bytes =
            usize::try_from(read_count(&x, "disk_snapshot_memory_bytes")?)
                .map_err(|_| value_err("disk_snapshot_memory_bytes exceeds platform size"))?;
    }
    if let Some(x) = get(config, "net_poll_interval_us")? {
        r.net_poll_interval = clamp_us(read_count(&x, "net_poll_interval_us")?, 2_000_000);
    }
    if let Some(x) = get(config, "execute_threads")? {
        r.execute_threads = read_count(&x, "execute_threads")? as usize;
    }
    if let Some(x) = get(config, "loop_spin_tail_us")? {
        r.loop_spin_tail = clamp_us(read_count(&x, "loop_spin_tail_us")?, 2_000_000);
    }
    if let Some(x) = get(config, "net_control_idle_poll_us")? {
        r.net_control_idle_poll = clamp_us(read_count(&x, "net_control_idle_poll_us")?, 2_000_000);
    }
    if let Some(x) = get(config, "ping_after_ms")? {
        r.ping_after = clamp_ms(read_count(&x, "ping_after_ms")?, 7_200_000);
    }
    if let Some(x) = get(config, "ping_timeout_ms")? {
        r.ping_timeout = clamp_ms(read_count(&x, "ping_timeout_ms")?, 7_200_000);
    }
    let direct_io = match get(config, "direct_io")? {
        Some(x) => read_bool(&x, "direct_io")?,
        None => false,
    };
    if let Some(disks) = get(config, "disks")? {
        if disks.is_instance_of::<PyString>() {
            return Err(type_err("disks must be an iterable of dicts"));
        }
        let it = disks
            .try_iter()
            .map_err(|_| type_err("disks must be an iterable of dicts"))?;
        for disk in it {
            let disk = disk?;
            let id = r.disks.len() as u64 + 1;
            r.disks.push(read_disk(&disk, id, direct_io)?);
        }
    }
    Ok(r)
}

fn region_bytes(v: &Obj<'_>, field: &str) -> PyResult<Vec<u8>> {
    Ok(v.cast::<PyBytes>()
        .map_err(|_| type_err(format!("{field} must be bytes")))?
        .as_bytes()
        .to_vec())
}

fn region_fixed<const N: usize>(v: &Obj<'_>, field: &str) -> PyResult<[u8; N]> {
    region_bytes(v, field)?
        .try_into()
        .map_err(|_| value_err(format!("{field} must contain {N} bytes")))
}

fn read_index_region(d: &Bound<'_, PyDict>) -> PyResult<IndexRegionDescriptor> {
    use ssd_pooling::g3::region_layout::{RegionAssignment, RegionDevice};
    use std::os::fd::{FromRawFd, OwnedFd};
    let raw_fd = read_numa(&req(d, "fd")?, "index_region.fd")?;
    if raw_fd < 0 {
        return Err(value_err("index_region.fd must be nonnegative"));
    }
    let offset = read_count(&req(d, "offset")?, "index_region.offset")?;
    let length = read_count(&req(d, "length")?, "index_region.length")?;
    let group = region_bytes(&req(d, "group")?, "index_region.group")?;
    let namespace = region_bytes(&req(d, "namespace")?, "index_region.namespace")?;
    let compatibility_digest = region_fixed(
        &req(d, "compatibility_digest")?,
        "index_region.compatibility_digest",
    )?;
    let devices = req(d, "devices")?;
    let devices = devices
        .cast::<PyList>()
        .map_err(|_| type_err("index_region.devices must be a list"))?;
    let mut result = Vec::with_capacity(devices.len());
    for device in devices.iter() {
        let device = device
            .cast::<PyDict>()
            .map_err(|_| type_err("index_region device must be a dictionary"))?;
        let key_bytes = read_count(&req(device, "max_key_bytes")?, "max_key_bytes")?;
        result.push(RegionDevice {
            identity: region_fixed(&req(device, "identity")?, "identity")?,
            incarnation: region_fixed(&req(device, "incarnation")?, "incarnation")?,
            capacity_bytes: read_count(&req(device, "capacity_bytes")?, "capacity_bytes")?,
            unit_bytes: read_count(&req(device, "unit_bytes")?, "unit_bytes")?,
            min_object_bytes: read_count(&req(device, "min_object_bytes")?, "min_object_bytes")?,
            max_key_bytes: u32::try_from(key_bytes)
                .map_err(|_| value_err("max_key_bytes out of range"))?,
            data_units: read_count(&req(device, "data_units")?, "data_units")?,
            data_offset: read_count(&req(device, "data_offset")?, "data_offset")?,
            snapshot_region_bytes: read_count(
                &req(device, "snapshot_region_bytes")?,
                "snapshot_region_bytes",
            )?,
        });
    }
    // SAFETY: fcntl checks the caller's raw descriptor atomically and creates an independent
    // close-on-exec descriptor, or returns an error without transferring ownership.
    let duplicated = unsafe { libc::fcntl(raw_fd, libc::F_DUPFD_CLOEXEC, 0) };
    if duplicated < 0 {
        return Err(value_err(format!(
            "invalid index_region.fd: {}",
            std::io::Error::last_os_error()
        )));
    }
    // SAFETY: fcntl returned a new, uniquely owned descriptor.
    let fd = unsafe { OwnedFd::from_raw_fd(duplicated) };
    Ok(IndexRegionDescriptor {
        fd,
        offset,
        length,
        assignment: RegionAssignment {
            group,
            namespace,
            compatibility_digest,
            devices: result,
        },
    })
}

fn read_objects(objects: &Bound<'_, PyList>) -> PyResult<Vec<ObjectDescriptor>> {
    let mut out = Vec::with_capacity(objects.len());
    for value in objects.iter() {
        let o = value
            .cast::<PyDict>()
            .map_err(|_| type_err("object descriptor must be a dictionary"))?;
        let key = req(o, "key")?;
        let key = key
            .cast::<PyBytes>()
            .map_err(|_| type_err("key must be bytes"))?;
        let mut d = ObjectDescriptor {
            key: key.as_bytes().to_vec(),
            ..Default::default()
        };
        if let Some(ns) = get(o, "namespace")? {
            d.namespace = read_string(&ns, "namespace")?;
        }
        if let Some(b) = get(o, "buffer")? {
            d.buffer = Some(read_buffer(&b)?);
        }
        if let Some(h) = get(o, "location_hints")? {
            let list = h
                .cast::<PyList>()
                .map_err(|_| type_err("location_hints must be a list"))?;
            for owner in list.iter() {
                d.location_hints.push(read_string(&owner, "owner")?);
            }
        }
        out.push(d);
    }
    Ok(out)
}

/// Load/store descriptors need `buffer`: KeyError like the client API.
fn require_buffers(objects: &[ObjectDescriptor]) -> PyResult<()> {
    if objects.iter().any(|o| o.buffer.is_none()) {
        return Err(PyKeyError::new_err("buffer"));
    }
    Ok(())
}

fn transfer_to_py<'py>(py: Python<'py>, t: &TransferMetadata) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("backend", &t.backend)?;
    d.set_item("metadata", PyBytes::new(py, &t.blob))?;
    Ok(d)
}

fn batch_to_py<'py>(py: Python<'py>, b: &BatchResult) -> PyResult<Bound<'py, PyDict>> {
    let objects = PyList::empty(py);
    for ((ns, key), obj) in &b.objects {
        let v = PyDict::new(py);
        v.set_item("status", obj.status.as_str())?;
        v.set_item("owner", obj.owner.as_deref())?;
        let id = PyTuple::new(
            py,
            [
                ns.into_pyobject(py)?.into_any(),
                PyBytes::new(py, key).into_any(),
            ],
        )?;
        objects.append(PyTuple::new(py, [id.into_any(), v.into_any()])?)?;
    }
    let out = PyDict::new(py);
    out.set_item("status", b.status.as_str())?;
    out.set_item("objects", objects)?;
    Ok(out)
}

/// A transfer handle argument; non-int -> TypeError.
fn handle(v: &Obj<'_>) -> PyResult<u64> {
    if !v.is_instance_of::<PyInt>() {
        return Err(type_err("handle must be an integer"));
    }
    v.extract::<u64>()
        .map_err(|_| type_err("handle must be a nonnegative 64-bit integer"))
}

/// Python class `nixl.ssd_pooling._native.Agent`.
#[pyclass(module = "nixl.ssd_pooling._native")]
struct Agent {
    // `ManuallyDrop` only so that `Drop` can release the last reference with the GIL released.
    inner: ManuallyDrop<Arc<SsdPoolingAgent>>,
    // Released by `close()` or on drop, whichever comes first; dropped after `inner`.
    logging: logging::Registration,
}

impl Agent {
    fn agent(&self) -> Arc<SsdPoolingAgent> {
        Arc::clone(&self.inner)
    }
}

impl Drop for Agent {
    fn drop(&mut self) {
        // Garbage collection may destroy an Agent with callback work outstanding, which needs the
        // GIL to drain: release it while the agent shuts down.
        // SAFETY: `inner` is taken exactly once, here, and never used afterwards.
        let a = unsafe { ManuallyDrop::take(&mut self.inner) };
        Python::attach(|py| py.detach(|| drop(a)));
    }
}

#[pymethods]
impl Agent {
    #[new]
    #[pyo3(signature = (config, *, index_region = None))]
    fn new(
        py: Python<'_>,
        config: &Bound<'_, PyDict>,
        index_region: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let gate = Arc::new(StartGate::default());
        let cfg = read_config(config, &gate)?;
        let log_settings = read_logging(config)?;
        let region = index_region.map(read_index_region).transpose()?;
        let logging = logging::Registration::new(log_settings);
        let agent = py.detach(|| match region {
            Some(region) => {
                // SAFETY: the Python API requires the caller to hold the exclusive
                // assignment fence and prevent concurrent access throughout Agent lifetime.
                unsafe { SsdPoolingAgent::new_with_index_region(cfg, region) }
            }
            None => SsdPoolingAgent::new(cfg),
        });
        // Also on failure: a notifier worker blocked on the gate must not leak.
        let agent = match agent {
            Ok(a) => a,
            Err(e) => {
                gate.open();
                return Err(to_py_err(e));
            }
        };
        // The GIL is held again: callbacks wait for it until Agent(...) has returned.
        gate.open();
        Ok(Self {
            inner: ManuallyDrop::new(Arc::new(agent)),
            logging,
        })
    }

    fn register_memory(&self, py: Python<'_>, regions: &Bound<'_, PyList>) -> PyResult<()> {
        let mut parsed = Vec::with_capacity(regions.len());
        for r in regions.iter() {
            parsed.push(read_buffer(&r)?);
        }
        let a = self.agent();
        py.detach(|| a.register_memory(&parsed)).map_err(to_py_err)
    }

    /// NIXL transfer errors complete the native I/O and are reported as I/O failures.
    #[pyo3(signature = (objects, traceparent = ""))]
    fn batch_store(
        &self,
        py: Python<'_>,
        objects: &Bound<'_, PyList>,
        traceparent: &str,
    ) -> PyResult<u64> {
        let parsed = read_objects(objects)?;
        require_buffers(&parsed)?;
        let a = self.agent();
        py.detach(|| a.batch_store(&parsed, traceparent))
            .map_err(to_py_err)
    }

    /// NIXL transfer errors complete the native I/O and are reported as I/O failures.
    #[pyo3(signature = (objects, traceparent = ""))]
    fn batch_load(
        &self,
        py: Python<'_>,
        objects: &Bound<'_, PyList>,
        traceparent: &str,
    ) -> PyResult<u64> {
        let parsed = read_objects(objects)?;
        require_buffers(&parsed)?;
        let a = self.agent();
        py.detach(|| a.batch_load(&parsed, traceparent))
            .map_err(to_py_err)
    }

    fn local_contains(
        &self,
        py: Python<'_>,
        namespace: &str,
        key: &[u8],
    ) -> PyResult<Option<bool>> {
        let a = self.agent();
        py.detach(|| a.local_contains(namespace, key))
            .map_err(to_py_err)
    }

    #[pyo3(signature = (objects, traceparent = ""))]
    fn batch_exists(
        &self,
        py: Python<'_>,
        objects: &Bound<'_, PyList>,
        traceparent: &str,
    ) -> PyResult<u64> {
        let parsed = read_objects(objects)?;
        let a = self.agent();
        py.detach(|| a.batch_exists(&parsed, traceparent))
            .map_err(to_py_err)
    }

    #[pyo3(signature = (objects, traceparent = ""))]
    fn batch_delete(
        &self,
        py: Python<'_>,
        objects: &Bound<'_, PyList>,
        traceparent: &str,
    ) -> PyResult<u64> {
        let parsed = read_objects(objects)?;
        let a = self.agent();
        py.detach(|| a.batch_delete(&parsed, traceparent))
            .map_err(to_py_err)
    }

    fn poll(&self, py: Python<'_>, h: &Bound<'_, PyAny>) -> PyResult<&'static str> {
        let h = handle(h)?;
        let a = self.agent();
        py.detach(|| a.poll(h))
            .map(|s| s.as_str())
            .map_err(to_py_err)
    }

    fn get_results<'py>(
        &self,
        py: Python<'py>,
        h: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let h = handle(h)?;
        let a = self.agent();
        let result = py.detach(|| a.get_results(h)).map_err(to_py_err)?;
        batch_to_py(py, &result)
    }

    fn cancel(&self, py: Python<'_>, h: &Bound<'_, PyAny>) -> PyResult<()> {
        let h = handle(h)?;
        let a = self.agent();
        py.detach(|| a.cancel(h)).map_err(to_py_err)
    }

    fn release(&self, py: Python<'_>, h: &Bound<'_, PyAny>) -> PyResult<()> {
        let h = handle(h)?;
        let a = self.agent();
        py.detach(|| a.release(h)).map_err(to_py_err)
    }

    fn add_peer(
        &self,
        py: Python<'_>,
        owner: &Bound<'_, PyAny>,
        endpoint: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        let name = read_string(owner, "owner")?;
        let ep = read_endpoint(endpoint)?;
        let a = self.agent();
        py.detach(|| a.add_peer(&name, ep)).map_err(to_py_err)
    }

    fn update_peer(
        &self,
        py: Python<'_>,
        owner: &Bound<'_, PyAny>,
        endpoint: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        let name = read_string(owner, "owner")?;
        let ep = read_endpoint(endpoint)?;
        let a = self.agent();
        py.detach(|| a.update_peer(&name, ep)).map_err(to_py_err)
    }

    fn remove_peer(&self, py: Python<'_>, owner: &Bound<'_, PyAny>) -> PyResult<()> {
        let name = read_string(owner, "owner")?;
        let a = self.agent();
        py.detach(|| a.remove_peer(&name)).map_err(to_py_err)
    }

    fn get_peers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let a = self.agent();
        let peers = py.detach(|| a.get_peers()).map_err(to_py_err)?;
        let out = PyDict::new(py);
        for (owner, info) in &peers {
            let ep = PyDict::new(py);
            ep.set_item("transfer", transfer_to_py(py, &info.endpoint.transfer)?)?;
            let v = PyDict::new(py);
            v.set_item("endpoint", ep)?;
            v.set_item("state", &info.state)?;
            out.set_item(owner, v)?;
        }
        Ok(out)
    }

    #[pyo3(signature = (peers=None, timeout_ms=2000))]
    fn disk_capacity<'py>(
        &self,
        py: Python<'py>,
        peers: Option<Vec<String>>,
        timeout_ms: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let a = self.agent();
        let timeout = Duration::from_millis(timeout_ms);
        let found = py
            .detach(|| a.disk_capacity(peers.as_deref(), timeout))
            .map_err(to_py_err)?;
        let out = PyDict::new(py);
        for (name, entry) in &found {
            out.set_item(name, capacity_entry_to_py(py, entry)?)?;
        }
        Ok(out)
    }

    /// Persist the current local index on every local device and wait for completion.
    ///
    /// Each device captures its own snapshot. Stores still in progress may be absent.
    /// An agent with no local disks succeeds immediately. Returns an error if any device
    /// fails to checkpoint (every device does with ephemeral_index), the agent is closing or
    /// closed, or the call is made from the agent thread (a callback).
    fn checkpoint(&self, py: Python<'_>) -> PyResult<()> {
        let a = self.agent();
        py.detach(|| a.checkpoint()).map_err(to_py_err)
    }

    /// A close failure returns an error. If shutdown cannot drain or retire native resources,
    /// keep affected buffers valid until process exit.
    fn close(&self, py: Python<'_>, mode: &str) -> PyResult<()> {
        let a = self.agent();
        let result = py.detach(|| a.close(mode));
        // Argument rejection leaves the Agent active, including its logging registration.
        if result
            .as_ref()
            .err()
            .is_none_or(|error| error.kind() != ErrorKind::Value)
        {
            self.logging.release();
        }
        result.map_err(to_py_err)
    }

    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        // Called with the GIL held. `SsdPoolingAgent::info` takes a short mutex shared with
        // the agent thread; that is safe because the agent thread never holds it while waiting
        // for the GIL (callbacks run without it).
        let a = self.agent();
        let info = py.detach(|| a.info());
        let out = PyDict::new(py);
        if let Some(t) = &info.transfer {
            out.set_item("transfer", transfer_to_py(py, t)?)?;
        }
        out.set_item("name", &info.name)?;
        out.set_item("incarnation", &info.incarnation)?;
        Ok(out)
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let a = self.agent();
        let s = py.detach(|| a.stats());
        let out = PyDict::new(py);
        out.set_item("retained_handles", s.retained_handles)?;
        out.set_item("in_progress_batches", s.in_progress_batches)?;
        out.set_item("registered_regions", s.registered_regions)?;
        out.set_item("staging_free_slots", s.staging_free_slots)?;
        out.set_item("staging_quarantined_slots", s.staging_quarantined_slots)?;
        out.set_item("direct_quarantined_handles", s.direct_quarantined_handles)?;
        out.set_item("key_change_callback_errors", s.key_change_callback_errors)?;
        out.set_item("outstanding_work", s.outstanding_work)?;
        Ok(out)
    }
}

/// Return the page-aligned size of a fresh live index region for the ordered
/// post-v2 device unit counts. Zero, unsupported geometry, and overflow are errors.
#[pyfunction]
fn live_index_region_bytes(data_units: Vec<u64>) -> PyResult<usize> {
    ssd_pooling::agent::live_index_region_bytes(&data_units)
        .map_err(|error| value_err(error.to_string()))
}

/// GNU build id of the `libnixl.so` this module was linked against, as recorded by the build
/// (`tools/add_ssd_pooling.py`); `None` if the build did not record it. The Python package compares
/// it with the `libnixl.so` the process loaded (`_nixl_check.py`).
#[pyfunction]
fn nixl_build_id() -> Option<&'static str> {
    option_env!("NIXL_SSD_POOLING_NIXL_BUILD_ID").filter(|id| !id.is_empty())
}

/// Python bindings for the native NIXL SSD Pooling agent.
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    logging::install(m.py())?;
    m.add_class::<Agent>()?;
    m.add_function(wrap_pyfunction!(logging::reset_log_levels, m)?)?;
    m.add_function(wrap_pyfunction!(nixl_build_id, m)?)?;
    m.add_function(wrap_pyfunction!(live_index_region_bytes, m)?)?;
    Ok(())
}
