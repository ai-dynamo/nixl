// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Store one value on a local disk file and load it back (the example of DEVELOPING.md).
//!
//! `quickstart [FILE]` (default `/tmp/ssd_pooling-quickstart.bin`).

use ssd_pooling::agent::SsdPoolingAgent;
use ssd_pooling::types::{
    AgentConfig, BufferDescriptor, DeviceConfig, DiskConfig, ObjectDescriptor, TerminalStatus,
    TransferStatus,
};

const BLOCK: usize = 4096;

/// Wait until the batch behind `handle` is terminal and return its status.
fn wait(agent: &SsdPoolingAgent, handle: u64) -> ssd_pooling::Result<TerminalStatus> {
    while agent.poll(handle)? == TransferStatus::InProg {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let result = agent.get_results(handle)?;
    agent.release(handle)?;
    Ok(result.status)
}

fn main() -> ssd_pooling::Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/ssd_pooling-quickstart.bin".into());

    // One agent with one disk file of 64 MiB.
    let agent = SsdPoolingAgent::new(AgentConfig {
        name: "quickstart".into(),
        disks: vec![DiskConfig {
            device: DeviceConfig {
                device_id: 1,
                path,
                allow_creation: true,
                capacity_bytes: 64 << 20,
                unit_bytes: BLOCK as u64,
                ..Default::default()
            },
            numa_node: None,
        }],
        ..Default::default()
    })?;

    // Caller-owned memory (page aligned), registered once before any transfer.
    let mut memory = vec![0u8; 3 * BLOCK];
    let base = (memory.as_mut_ptr() as usize).next_multiple_of(BLOCK);
    let region = BufferDescriptor {
        address: base as u64,
        length: BLOCK as u64,
        device_id: 0,
        numa_node: None,
    };
    agent.register_memory(&[region])?;

    let object = ObjectDescriptor {
        key: b"greeting".to_vec(),
        namespace: "demo".into(),
        buffer: Some(region),
        location_hints: vec![],
    };

    // SAFETY: `base` lies inside `memory`, which outlives every transfer below.
    unsafe { std::slice::from_raw_parts_mut(base as *mut u8, 5) }.copy_from_slice(b"hello");
    let handle = agent.batch_store(std::slice::from_ref(&object), "")?;
    assert_eq!(wait(&agent, handle)?, TerminalStatus::Success);

    // SAFETY: as above; no transfer is running.
    unsafe { std::slice::from_raw_parts_mut(base as *mut u8, 5) }.fill(0);
    let handle = agent.batch_load(std::slice::from_ref(&object), "")?;
    assert_eq!(wait(&agent, handle)?, TerminalStatus::Success);
    // SAFETY: as above.
    let loaded = unsafe { std::slice::from_raw_parts(base as *const u8, 5) };
    assert_eq!(loaded, b"hello");

    agent.close("CLEAN")
}
