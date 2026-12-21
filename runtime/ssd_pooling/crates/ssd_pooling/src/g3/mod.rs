// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! G3 local disk store: pure parts (format, allocator, index) and the I/O part
//! (`LocalG3` over NIXL POSIX).

mod block_device;
pub(crate) mod device_index;
pub(crate) mod extent_allocator;
#[doc(hidden)] // test support
pub mod format;
mod lanes;
mod lifecycle;
#[doc(hidden)] // shared-region sizing
pub mod live_region;
pub(crate) mod local_g3;
mod mapped_capture;
#[doc(hidden)] // shared-region support
pub mod mapped_extent_allocator;
mod mapped_key_index;
#[doc(hidden)] // shared-region support
pub mod region_coordinator;
#[doc(hidden)] // shared-region support
pub mod region_layout;
#[doc(hidden)] // shared-region support
pub mod region_mapping;
mod snapshot_codec;
mod snapshot_format;
mod snapshot_publication;
mod snapshot_recovery;
mod snapshot_schedule;
mod snapshot_state;
pub mod types;

#[doc(hidden)] // test support
pub use device_index::DeviceIndex;
pub use local_g3::{BatchResult, LocalG3, LocalStorage, Transfer};
#[doc(hidden)] // test support
pub use local_g3::{HeldReader, PersistenceObserver, PersistenceStage};
pub use types::Status;
