// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Routing policy of a grouped (composite) UCX transport.
//!
//! A composite transport owns several UCX contexts: 1-64 explicit "groups" of one or more
//! RDMA devices on one NUMA node each, or - per-NIC scheduling - one context per NIC (1-64, from
//! an explicit `UCX_NET_DEVICES` RDMA list or discovery). This module resolves the configuration
//! to the contexts to create (device filters, `UCX_TLS`, discovery), builds them (with the
//! progress-thread affinity), picks the context of each transfer by its source-NUMA locality
//! (explicit groups) or by the fewest useful bytes each NIC moved so far (per-NIC), and keeps
//! that accounting. The metadata envelope that announces the contexts is in
//! [`super::envelope`].

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;

use rustc_hash::FxHashMap;

use super::{Composite, DisconnectHook, Inner, RemoteTransfer, TransferConfig, TransferError};
use crate::error::{Error, Result};
use crate::nixl_rt::AgentRuntime;
use crate::telemetry::StageMetrics;
use crate::types::{normalized_device, validate_ucx, UcxConfig, MAX_UCX_CONTEXTS};

/// Largest number of contexts of a composite transport (envelope children, per-NIC contexts).
pub(crate) const MAX_CONTEXTS: usize = MAX_UCX_CONTEXTS;

/// `get_mempolicy` flags: the node of the page at an address.
const MPOL_F_NODE: u32 = 1 << 0;
const MPOL_F_ADDR: u32 = 1 << 1;

/// `CPU_SETSIZE` of glibc: NUMA nodes are validated against it.
pub(super) const CPU_SETSIZE: i32 = 1024;

/// One context to create: its physical NUMA node and the NIXL `device_list` value.
#[derive(Debug, Clone, PartialEq, Eq)]
#[doc(hidden)] // test support
pub struct UcxContextGroup {
    /// Physical NUMA node.
    pub node: i32,
    /// `"dev0, dev1"` (NIXL splits the literal comma-space and appends `:1`).
    pub devices: String,
}

/// An RDMA device found in sysfs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct UcxDeviceInfo {
    /// Name (`mlx5_0`).
    pub name: String,
    /// NUMA node of the device.
    pub node: i32,
    /// Port 1 is active.
    pub active: bool,
}

/// The RDMA `device:1` selectors of `UCX_NET_DEVICES`, one
/// context each with node -1. Empty unless the value is a comma list of RDMA `name:1`
/// selectors only (any other selector is left to UCX); more than 64 or repeated NICs are
/// rejected.
pub(crate) fn configured_nic_contexts() -> Result<Vec<UcxContextGroup>> {
    nic_contexts_from_selection(&std::env::var("UCX_NET_DEVICES").unwrap_or_default())
}

/// [`configured_nic_contexts`] for the value `configured` of `UCX_NET_DEVICES`.
pub(crate) fn nic_contexts_from_selection(configured: &str) -> Result<Vec<UcxContextGroup>> {
    if configured.is_empty() {
        return Ok(Vec::new());
    }
    // NIXL's device_list takes bare RDMA device names and appends ':1'. Leave all other UCX
    // selectors (including TCP and other ports) to UCX.
    let mut result: Vec<UcxContextGroup> = Vec::new();
    for token in configured.split(',') {
        let device = token.trim_matches([' ', '\t', '\r', '\n']);
        let Some(device) = device.strip_suffix(":1") else {
            return Ok(Vec::new());
        };
        if device.is_empty()
            || !device
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
        {
            return Ok(Vec::new());
        }
        result.push(UcxContextGroup {
            node: -1,
            devices: device.to_owned(),
        });
    }
    if result.len() > MAX_CONTEXTS {
        return Err(Error::invalid("at most 64 explicit UCX NICs are supported"));
    }
    let mut used = std::collections::BTreeSet::new();
    for context in &result {
        if !used.insert(context.devices.as_str()) {
            return Err(Error::invalid("repeated explicit UCX NIC"));
        }
    }
    Ok(result)
}

/// The NIC context with the fewest cumulative useful bytes (the first on ties).
pub(crate) fn select_nic_by_bytes(bytes: &[u64]) -> Result<usize> {
    // `min_by_key` returns the first minimum.
    bytes
        .iter()
        .enumerate()
        .min_by_key(|(_, b)| **b)
        .map(|(i, _)| i)
        .ok_or_else(|| Error::invalid("per-NIC accounting is empty"))
}

/// One context per eligible device (active, unique), sorted by node and name; more than 64
/// are rejected.
pub(crate) fn nic_contexts(available: &[UcxDeviceInfo]) -> Result<Vec<UcxContextGroup>> {
    let mut eligible: Vec<UcxDeviceInfo> = Vec::new();
    let mut used = std::collections::BTreeSet::new();
    for d in available {
        if !d.active {
            continue;
        }
        let name = normalized_device(&d.name)?;
        if used.insert(name.clone()) {
            eligible.push(UcxDeviceInfo {
                name,
                node: d.node,
                active: true,
            });
        }
    }
    eligible.sort_by(|a, b| (a.node, &a.name).cmp(&(b.node, &b.name)));
    if eligible.len() > MAX_CONTEXTS {
        return Err(Error::invalid("at most 64 UCX NICs are supported"));
    }
    Ok(eligible
        .into_iter()
        .map(|d| UcxContextGroup {
            node: -1,
            devices: d.name,
        })
        .collect())
}

/// Whether the `UCX_TLS` value permits an RDMA transport (rc, dc or ud; `all` and `ib`
/// stand for them; a leading `^` excludes).
pub(crate) fn rdma_transport_allowed(transports: &str) -> bool {
    if transports.is_empty() {
        return true;
    }
    let (excluded, list) = match transports.strip_prefix('^') {
        Some(rest) => (true, rest),
        None => (false, transports),
    };
    let (mut rc, mut dc, mut ud) = (true, true, true);
    for token in list.split(',') {
        let all = token == "all" || token == "ib";
        let is_rc = token.starts_with("rc");
        let is_dc = token.starts_with("dc");
        let is_ud = token.starts_with("ud");
        if !excluded && (all || is_rc || is_dc || is_ud) {
            return true;
        }
        rc = rc && !all && !is_rc;
        dc = dc && !all && !is_dc;
        ud = ud && !all && !is_ud;
    }
    excluded && (rc || dc || ud)
}

/// Whether the `UCX_NET_DEVICES` value allows `device` (empty and `all` allow everything).
pub(crate) fn device_allowed(device: &str, filter: &str) -> bool {
    if filter.is_empty() || filter == "all" {
        return true;
    }
    filter
        .split(',')
        .any(|t| t.strip_suffix(":1").unwrap_or(t) == device)
}

/// The explicit groups to create: none unless grouping is on and `ucx.groups` is set (per-NIC
/// contexts come from [`configured_nic_contexts`] / [`discovered_nic_contexts`]). Explicit
/// groups need an RDMA transport in `UCX_TLS`.
pub(crate) fn context_groups(config: &UcxConfig) -> Result<Vec<UcxContextGroup>> {
    validate_ucx(config)?;
    if !config.grouped || config.groups.is_empty() {
        return Ok(Vec::new());
    }
    let tls = std::env::var("UCX_TLS").unwrap_or_default();
    if !rdma_transport_allowed(&tls) {
        return Err(Error::runtime(
            "explicit ucx.groups require RDMA enabled by UCX_TLS",
        ));
    }
    config
        .groups
        .iter()
        .map(|g| {
            let mut devices = String::new();
            for d in &g.devices {
                if !devices.is_empty() {
                    devices.push_str(", ");
                }
                devices.push_str(&normalized_device(d)?);
            }
            Ok(UcxContextGroup {
                node: g.numa_node,
                devices,
            })
        })
        .collect()
}

/// The context for a transfer on NUMA `node`: the least-used (by useful bytes) of the
/// contexts on that node; the first context if none matches.
pub(crate) fn select_group_for_node(node: i32, nodes: &[i32], bytes: &[u64]) -> usize {
    let mut selected: Option<usize> = None;
    for i in 0..nodes.len().min(bytes.len()) {
        if nodes[i] == node && selected.is_none_or(|s| bytes[i] < bytes[s]) {
            selected = Some(i);
        }
    }
    selected.unwrap_or(0)
}

/// CPUs of a sysfs cpulist (`0-3,8,10-11`).
fn parse_cpulist(list: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for token in list.trim().split(',') {
        let (first, last) = match token.split_once('-') {
            Some((a, b)) => (a.parse::<usize>().ok()?, b.parse::<usize>().ok()?),
            None => {
                let v = token.parse::<usize>().ok()?;
                (v, v)
            }
        };
        cpus.extend(first..=last);
    }
    Some(cpus)
}

fn cpu_isset(cpu: usize, set: &libc::cpu_set_t) -> bool {
    // SAFETY: callers pass cpu < CPU_SETSIZE, within the set.
    unsafe { libc::CPU_ISSET(cpu, set) }
}

fn cpu_set(cpu: usize, set: &mut libc::cpu_set_t) {
    // SAFETY: callers pass cpu < CPU_SETSIZE, within the set.
    unsafe { libc::CPU_SET(cpu, set) }
}

fn current_affinity() -> Option<libc::cpu_set_t> {
    // SAFETY: a zeroed cpu_set_t is a valid empty set, and sched_getaffinity writes at most
    // the size we pass into it.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        (libc::sched_getaffinity(0, std::mem::size_of_val(&set), &mut set) == 0).then_some(set)
    }
}

fn node_has_allowed_cpu(node: i32, allowed: &libc::cpu_set_t) -> bool {
    let Ok(list) = std::fs::read_to_string(format!("/sys/devices/system/node/node{node}/cpulist"))
    else {
        return false;
    };
    parse_cpulist(&list).is_some_and(|cpus| {
        cpus.into_iter()
            .any(|c| c < CPU_SETSIZE as usize && cpu_isset(c, allowed))
    })
}

fn device_accessible(device: &std::path::Path) -> bool {
    let Ok(dir) = std::fs::read_dir(device.join("device/infiniband_verbs")) else {
        return false;
    };
    dir.flatten().any(|e| {
        std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(std::path::Path::new("/dev/infiniband").join(e.file_name()))
            .is_ok()
    })
}

fn read_int(path: impl AsRef<std::path::Path>) -> Option<i32> {
    let text = std::fs::read_to_string(path).ok()?;
    let digits: String = text
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '-')
        .collect();
    digits.parse().ok()
}

/// Per-NIC contexts from `/sys/class/infiniband`, respecting the standard UCX restrictions
/// `UCX_TLS` and `UCX_NET_DEVICES` and the CPUs this process may run on.
pub(crate) fn discovered_nic_contexts() -> Result<Vec<UcxContextGroup>> {
    // These are UCX's standard transport restrictions, not feature switches.
    if !rdma_transport_allowed(&std::env::var("UCX_TLS").unwrap_or_default()) {
        return Ok(Vec::new());
    }
    let filter = std::env::var("UCX_NET_DEVICES").unwrap_or_default();
    let Some(allowed) = current_affinity() else {
        return Ok(Vec::new());
    };
    let mut devices = Vec::new();
    let Ok(dir) = std::fs::read_dir("/sys/class/infiniband") else {
        return Ok(Vec::new());
    };
    for entry in dir.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        let state = read_int(path.join("ports/1/state")).unwrap_or(0);
        let node = read_int(path.join("device/numa_node")).unwrap_or(-1);
        if state != 4
            || !(0..CPU_SETSIZE).contains(&node)
            || !device_allowed(&name, &filter)
            || !node_has_allowed_cpu(node, &allowed)
            || !device_accessible(&path)
        {
            continue;
        }
        devices.push(UcxDeviceInfo {
            name,
            node,
            active: true,
        });
    }
    nic_contexts(&devices)
}

/// Restricts the calling thread to the allowed CPUs of a NUMA node while a context is
/// constructed, so the threads created there (UCX progress) inherit the affinity; the
/// original mask is restored by [`ProgressAffinity::restore`] or on drop.
pub(crate) struct ProgressAffinity {
    saved: Option<libc::cpu_set_t>,
}

impl ProgressAffinity {
    /// Pin to `node` if `enabled`; an unusable affinity is an error.
    pub(crate) fn new(node: i32, enabled: bool) -> Result<ProgressAffinity> {
        if !enabled {
            return Ok(ProgressAffinity { saved: None });
        }
        let saved = current_affinity().ok_or_else(|| {
            Error::runtime(format!(
                "reading UCX constructor affinity: {}",
                std::io::Error::last_os_error()
            ))
        })?;
        let list = std::fs::read_to_string(format!("/sys/devices/system/node/node{node}/cpulist"))
            .map_err(|_| Error::runtime("cannot read requested UCX NUMA CPU list"))?;
        let cpus = parse_cpulist(&list)
            .ok_or_else(|| Error::runtime("cannot read requested UCX NUMA CPU list"))?;
        // SAFETY: a zeroed cpu_set_t is a valid empty set; CPU_SET stays below CPU_SETSIZE.
        let mut selected: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        let mut count = 0;
        for c in cpus {
            if c < CPU_SETSIZE as usize && cpu_isset(c, &saved) {
                cpu_set(c, &mut selected);
                count += 1;
            }
        }
        if count == 0 {
            return Err(Error::runtime(
                "container CPU affinity excludes requested UCX NUMA node",
            ));
        }
        // SAFETY: `selected` is a valid cpu_set_t and the size matches.
        if unsafe { libc::sched_setaffinity(0, std::mem::size_of_val(&selected), &selected) } != 0 {
            return Err(Error::runtime(format!(
                "pinning UCX constructor affinity: {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(ProgressAffinity { saved: Some(saved) })
    }

    /// Restore the original mask now.
    pub(crate) fn restore(&mut self) -> Result<()> {
        if let Some(saved) = self.saved.take() {
            // SAFETY: `saved` was returned by sched_getaffinity and the size matches.
            if unsafe { libc::sched_setaffinity(0, std::mem::size_of_val(&saved), &saved) } != 0 {
                return Err(Error::runtime(format!(
                    "restoring UCX constructor affinity: {}",
                    std::io::Error::last_os_error()
                )));
            }
        }
        Ok(())
    }
}

impl Drop for ProgressAffinity {
    fn drop(&mut self) {
        // Losing the constructor's original mask is unsafe to hide.
        if self.restore().is_err() {
            std::process::abort();
        }
    }
}

impl RemoteTransfer {
    pub(super) fn build_groups(
        rt: &AgentRuntime,
        cfg: &TransferConfig,
        groups: &[UcxContextGroup],
        per_nic: bool,
    ) -> std::result::Result<Self, TransferError> {
        let hook: Rc<RefCell<Option<DisconnectHook>>> = Rc::new(RefCell::new(None));
        let mut children: Vec<RemoteTransfer> = Vec::with_capacity(groups.len());
        let mut nodes = Vec::with_capacity(groups.len());
        for (index, group) in groups.iter().enumerate() {
            let mut affinity = ProgressAffinity::new(group.node, !per_nic && cfg.ucx.pin_progress)
                .map_err(|e| TransferError::Invalid(e.to_string()))?;
            let name = if index == 0 {
                cfg.name.clone()
            } else {
                format!("{}/ucx-group-{index}", cfg.name)
            };
            let label = if index == 0 {
                "ucx".to_owned()
            } else {
                format!("ucx-group-{index}")
            };
            let child = Self::leaf(
                rt,
                cfg,
                &group.devices,
                &name,
                &label,
                cfg.ucx.progress_threads,
            )?;
            affinity
                .restore()
                .map_err(|e| TransferError::Invalid(e.to_string()))?;
            let shared = hook.clone();
            child.set_on_disconnect(Some(Rc::new(move |peer: &str| {
                let cb = shared.borrow().clone();
                if let Some(cb) = cb {
                    cb(peer);
                }
            })));
            tracing::info!(
                "NIXL_SSD_POOLING_UCX_GROUP index={index} node={} devices={} progress_threads={} \
                 balance={} progress_pinned={}",
                group.node,
                group.devices,
                u8::from(cfg.ucx.progress_threads),
                if per_nic { "per-nic" } else { "numa" },
                u8::from(!per_nic && cfg.ucx.pin_progress)
            );
            nodes.push(group.node);
            children.push(child);
        }
        let first = &children[0].0;
        let n = children.len();
        Ok(Self(Rc::new(Inner {
            ep: first.ep.clone(),
            agent_name: first.agent_name.clone(),
            regs: RefCell::new(BTreeMap::new()),
            peers: RefCell::new(FxHashMap::default()),
            on_disconnect: RefCell::new(None),
            stages: StageMetrics::default(),
            peer_composites: RefCell::new(FxHashMap::default()),
            composite: Some(Composite {
                children,
                nodes,
                per_nic,
                calls: RefCell::new(vec![0; n]),
                bytes: RefCell::new(vec![0; n]),
                regs: RefCell::new(BTreeMap::new()),
                orphans: RefCell::new(BTreeMap::new()),
                failed: Cell::new(false),
                metadata: RefCell::new(None),
                on_disconnect: hook,
            }),
        })))
    }

    /// The context for a transfer whose local memory starts at `address`.
    pub(super) fn child_for_address(&self, c: &Composite, address: u64) -> usize {
        let bytes = c.bytes.borrow();
        if c.per_nic {
            // Per-NIC scheduling: the fewest cumulative useful bytes, no NUMA lookup.
            return select_nic_by_bytes(&bytes).unwrap_or(0);
        }
        let mut node: libc::c_int = -1;
        // SAFETY: get_mempolicy with MPOL_F_NODE | MPOL_F_ADDR writes the node of the page at
        // `address` into `node`; the other arguments are null/zero as documented.
        let rc = unsafe {
            libc::syscall(
                libc::SYS_get_mempolicy,
                &mut node as *mut libc::c_int,
                std::ptr::null::<libc::c_ulong>(),
                0 as libc::c_ulong,
                address as usize as *const libc::c_void,
                (MPOL_F_NODE | MPOL_F_ADDR) as libc::c_ulong,
            )
        };
        if rc != 0 {
            return 0;
        }
        // Several NIC pairs may share a physical NUMA node: prefer the least-used local one.
        select_group_for_node(node, &c.nodes, &bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::UcxGroupConfig;
    use std::sync::Mutex;

    /// The tests read and write `UCX_TLS`: one at a time.
    static ENV: Mutex<()> = Mutex::new(());

    struct Scoped(&'static str, Option<String>);

    impl Scoped {
        fn new(name: &'static str, value: Option<&str>) -> Scoped {
            let previous = std::env::var(name).ok();
            match value {
                Some(v) => std::env::set_var(name, v),
                None => std::env::remove_var(name),
            }
            Scoped(name, previous)
        }
    }

    impl Drop for Scoped {
        fn drop(&mut self) {
            match &self.1 {
                Some(v) => std::env::set_var(self.0, v),
                None => std::env::remove_var(self.0),
            }
        }
    }

    fn explicit_config() -> UcxConfig {
        UcxConfig {
            groups: (0..4)
                .map(|i| UcxGroupConfig {
                    numa_node: i,
                    devices: vec![format!("mlx5_{}:1", 2 * i), format!("mlx5_{}", 2 * i + 1)],
                })
                .collect(),
            ..Default::default()
        }
    }

    #[test]
    fn dispatch_balances_useful_bytes() {
        let nodes = [0, 0, 0, 1];
        let mut bytes = [0u64; 4];
        for _ in 0..300 {
            let g = select_group_for_node(0, &nodes, &bytes);
            assert!(g < 3, "NUMA-local dispatch selected a remote group");
            bytes[g] += 512_000;
        }
        assert!(
            bytes[0] == bytes[1] && bytes[1] == bytes[2],
            "a NIC pair stayed unused"
        );
        assert_eq!(select_group_for_node(1, &nodes, &bytes), 3);
        assert_eq!(select_group_for_node(7, &nodes, &bytes), 0, "unknown node");
        let bytes = [512_000, 100, 1024, 0];
        assert_eq!(select_group_for_node(0, &nodes, &bytes), 1);
    }

    #[test]
    fn nic_selection_parses_and_balances() {
        assert!(nic_contexts_from_selection("").unwrap().is_empty());
        for ordinary in [
            "all",
            "eth0",
            "eth0,eth1",
            "mlx5_0",
            "mlx5_0:2,mlx5_1:2",
            "mlx5_0:1,eth0",
            "mlx5_0:1,",
            "mlx5_0:1,,mlx5_1:1",
        ] {
            assert!(
                nic_contexts_from_selection(ordinary).unwrap().is_empty(),
                "an ordinary UCX selector was forced through RDMA device_list: {ordinary:?}"
            );
        }
        for count in [1usize, 2, 3, 8, 64] {
            let selection = (0..count)
                .map(|i| format!("mlx5_{i}:1"))
                .collect::<Vec<_>>()
                .join(", ");
            let nics = nic_contexts_from_selection(&selection).unwrap();
            assert!(
                nics.len() == count
                    && nics[count - 1].node == -1
                    && nics[count - 1].devices == format!("mlx5_{}", count - 1)
            );
            let mut bytes = vec![0u64; count];
            for i in 0..10 * count {
                let selected = select_nic_by_bytes(&bytes).unwrap();
                assert_eq!(selected, i % count, "a selected NIC stayed unused");
                bytes[selected] += 10_485_760;
            }
        }
        assert_eq!(
            select_nic_by_bytes(&[900, 800, 700, 600, 500, 400, 300, 200]).unwrap(),
            7
        );
        assert_eq!(select_nic_by_bytes(&[5, 3, 3]).unwrap(), 1, "first on ties");
        assert!(select_nic_by_bytes(&[]).is_err());
        let trimmed = nic_contexts_from_selection("  rdma-name.0:1,\tirdma_1:1  ").unwrap();
        assert!(
            trimmed.len() == 2
                && trimmed[0].devices == "rdma-name.0"
                && trimmed[1].devices == "irdma_1",
            "RDMA selectors were not trimmed"
        );
        assert!(
            nic_contexts_from_selection("mlx5_0:1, mlx5_0:1").is_err(),
            "repeated explicit NIC"
        );
        let too_many = (0..65)
            .map(|i| format!("mlx5_{i}:1"))
            .collect::<Vec<_>>()
            .join(",");
        assert!(
            nic_contexts_from_selection(&too_many).is_err(),
            "unbounded NIC count"
        );
        let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let _env = Scoped::new("UCX_NET_DEVICES", Some("mlx5_4:1,mlx5_5:1"));
        assert_eq!(configured_nic_contexts().unwrap().len(), 2);
        let _unset = Scoped::new("UCX_NET_DEVICES", None);
        assert!(configured_nic_contexts().unwrap().is_empty());
    }

    #[test]
    fn configuration_is_validated_and_resolved_per_agent() {
        let _g = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let _tls = Scoped::new("UCX_TLS", None);
        let defaults = UcxConfig::default();
        assert!(
            defaults.grouped
                && defaults.progress_threads
                && defaults.pin_progress
                && defaults.groups.is_empty()
        );
        let mut configured = explicit_config();
        let groups = context_groups(&configured).unwrap();
        assert!(groups.len() == 4 && groups[2].node == 2);
        assert_eq!(
            groups[0].devices, "mlx5_0, mlx5_1",
            "NIXL device_list formatting"
        );
        assert_eq!(configured.groups[0].devices[0], "mlx5_0:1", "input mutated");
        {
            let _tcp = Scoped::new("UCX_TLS", Some("tcp,self"));
            assert!(
                context_groups(&configured).is_err(),
                "explicit groups accepted incompatible UCX transports"
            );
            let mut disabled = configured.clone();
            disabled.grouped = false;
            assert!(context_groups(&disabled).unwrap().is_empty());
            assert!(
                discovered_nic_contexts().unwrap().is_empty(),
                "per-NIC discovery falls back for TCP-only transports"
            );
        }
        let mut valid = configured.clone();
        valid.groups.pop();
        valid.groups[0].devices.pop();
        valid.groups[1].devices.push("mlx5_extra".into());
        validate_ucx(&valid).unwrap();
        assert_eq!(context_groups(&valid).unwrap().len(), 3);
        let mut invalid = configured.clone();
        invalid.groups.push(configured.groups[0].clone());
        assert!(validate_ucx(&invalid).is_err());
        let mut invalid = configured.clone();
        invalid.groups[0].devices.clear();
        assert!(validate_ucx(&invalid).is_err());
        let mut invalid = configured.clone();
        invalid.groups[3].devices[1] = "mlx5_0".into();
        assert!(validate_ucx(&invalid).is_err(), "duplicate device");
        for device in ["", "mlx5_0:2", "mlx5_0,mlx5_1", " mlx5_0", "../mlx5_0"] {
            let mut invalid = configured.clone();
            invalid.groups[0].devices[0] = device.into();
            assert!(validate_ucx(&invalid).is_err(), "{device:?}");
        }
        for node in [-1, CPU_SETSIZE] {
            let mut invalid = configured.clone();
            invalid.groups[0].numa_node = node;
            assert!(validate_ucx(&invalid).is_err(), "node {node}");
        }
        // A disabled grouping never inspects the hardware, but still validates.
        configured.grouped = false;
        assert!(context_groups(&configured).unwrap().is_empty());
        let mut invalid = explicit_config();
        invalid.grouped = false;
        invalid.groups[0].numa_node = -1;
        assert!(context_groups(&invalid).is_err());
        // Per-agent configurations do not affect each other.
        let mut separate = explicit_config();
        separate.progress_threads = false;
        separate.pin_progress = false;
        separate.groups[0].devices = vec!["other_0".into(), "other_1".into()];
        assert_eq!(
            context_groups(&separate).unwrap()[0].devices,
            "other_0, other_1"
        );
        assert_eq!(
            context_groups(&explicit_config()).unwrap()[0].devices,
            "mlx5_0, mlx5_1"
        );
        assert!(context_groups(&configured).unwrap().is_empty());
    }

    #[test]
    fn nic_discovery_selects_every_eligible_device() {
        let mut devices: Vec<UcxDeviceInfo> = (0..8)
            .map(|i| UcxDeviceInfo {
                name: format!("mlx5_{i}"),
                node: i / 4,
                active: true,
            })
            .collect();
        let contexts = nic_contexts(&devices).unwrap();
        assert_eq!(contexts.len(), 8);
        for (i, c) in contexts.iter().enumerate() {
            assert!(
                c.node == -1 && c.devices == format!("mlx5_{i}"),
                "not one sorted RDMA device with no NUMA node"
            );
        }
        devices.reverse();
        assert_eq!(
            nic_contexts(&devices).unwrap(),
            contexts,
            "device order depends on enumeration"
        );
        devices[0].active = false;
        assert_eq!(nic_contexts(&devices).unwrap().len(), 7, "inactive device");
        devices[0].active = true;
        devices[0].name = devices[1].name.clone();
        assert_eq!(nic_contexts(&devices).unwrap().len(), 7, "duplicate device");
        devices.truncate(5);
        assert_eq!(nic_contexts(&devices).unwrap().len(), 4, "fewer than eight");
        assert!(nic_contexts(&[]).unwrap().is_empty(), "no sysfs devices");
        let excessive: Vec<UcxDeviceInfo> = (0..65)
            .map(|i| UcxDeviceInfo {
                name: format!("mlx5_{i}"),
                node: 0,
                active: true,
            })
            .collect();
        assert!(nic_contexts(&excessive).is_err(), "unbounded NIC count");
        for allowed in ["", "all", "rc_x,sm,self", "dc,ud", "^tcp"] {
            assert!(rdma_transport_allowed(allowed), "{allowed}");
        }
        for denied in ["^ib", "^rc,dc,ud", "tcp,self,cuda_copy"] {
            assert!(!rdma_transport_allowed(denied), "{denied}");
        }
        assert!(device_allowed("mlx5_0", "") && device_allowed("mlx5_0", "all"));
        assert!(device_allowed("mlx5_0", "mlx5_1:1,mlx5_0:1"));
        assert!(!device_allowed("mlx5_0", "mlx5_0:2") && !device_allowed("mlx5_0", "eth0"));
    }

    #[test]
    fn cpulists_parse() {
        assert_eq!(parse_cpulist("0-2,5,7-8\n"), Some(vec![0, 1, 2, 5, 7, 8]));
        assert_eq!(parse_cpulist("x"), None);
    }

    #[test]
    fn progress_affinity_pins_and_restores() {
        // Node 0 exists on every NUMA-less machine too; skip where the container excludes it.
        let before = current_affinity().expect("affinity");
        match ProgressAffinity::new(0, true) {
            Ok(mut a) => {
                a.restore().unwrap();
            }
            Err(e) => eprintln!("skipped: {e}"),
        }
        let after = current_affinity().expect("affinity");
        // SAFETY: both are plain cpu_set_t values.
        assert!(unsafe { libc::CPU_EQUAL(&before, &after) });
        ProgressAffinity::new(0, false).unwrap().restore().unwrap();
    }
}
