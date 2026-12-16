// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! NSClient configuration, standalone memory registration, startup
//! composition, Manager registration-request construction, and TCP RPC transport.

mod config;
mod core;
mod domain;
mod error;
#[cfg(target_os = "linux")]
pub mod frontend;
mod identity;
mod layout;
mod local_slots;
pub mod manager_connection;
mod memory;
mod metadata;
pub mod orchestration;
mod registration;
pub mod rpc;
pub mod settings;

pub use config::{AllocatorConfig, NsClientConfig, SlotGeometry};
pub use core::{NsClientRuntime, SegmentRegistrationFailure};
pub use domain::{RegionConfig, SegmentConfig, SegmentRegistrationFailurePolicy};
pub use error::CoreError;
pub use identity::new_instance_id;
pub use layout::{ClientSlotLayout, SegmentSlotLayout};
pub use local_slots::{LocalAcquire, LocalPin, LocalSlot, LocalSlots, SlotCounts};
pub use memory::{PrivateMemory, SHARED_MEMORY_SEALS, SharedMemory};
pub use metadata::{NixlAgentMetadata, NixlRegionMetadata};
pub use nixl_store_ipc::PageSize;
pub use registration::{NixlAgent, Region, RegisteredMemory, Segment};
