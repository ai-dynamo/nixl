// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod common;

use nixl_store_nsclient::{NixlAgent, PrivateMemory, RegionConfig, SharedMemory};
use nixl_store_types::internal::{PoolEpoch, RegionId};
use nixl_sys::MemoryRegion;

#[test]
fn real_nixl_registers_owned_memory_when_available() {
    if !common::nixl_available() {
        return;
    }
    let agent_name = format!("nixl-store-memory-test-{}", std::process::id());
    let agent = NixlAgent::new(&agent_name).unwrap();
    let storage = PrivateMemory::create(4096).unwrap();
    let config = RegionConfig::try_new(RegionId::new(1), 4096).unwrap();
    let mut region = agent.register_region(config, storage).unwrap();

    assert_eq!(region.config(), config);
    assert_eq!(region.pool_epoch(), PoolEpoch::INITIAL);
    assert_eq!(region.memory().size(), 4096);
    agent.deregister_region(&mut region).unwrap();
    agent.deregister_region(&mut region).unwrap();
}

#[test]
fn real_nixl_registers_shared_memory_when_available() {
    if !common::nixl_available() {
        return;
    }
    let agent_name = format!("nixl-store-shared-memory-test-{}", std::process::id());
    let agent = NixlAgent::new(&agent_name).unwrap();
    let memory = SharedMemory::create(c"nixl-store-test", 4096).unwrap();
    let config = RegionConfig::try_new(RegionId::new(1), 4096).unwrap();
    let mut region = agent.register_region(config, memory).unwrap();

    assert_eq!(region.memory().size(), 4096);
    assert!(!region.metadata().as_bytes().is_empty());
    agent.deregister_region(&mut region).unwrap();
}
