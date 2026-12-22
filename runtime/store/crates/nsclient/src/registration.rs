// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! NIXL registration of regions and segments.

use nixl_store_types::internal::{PoolEpoch, SegmentId};
use nixl_sys::{Agent, MemType, NixlDescriptor, RegDescList, RegistrationHandle};
use tracing::warn;

use crate::{CoreError, NixlAgentMetadata, NixlRegionMetadata, RegionConfig, SegmentConfig};

/// One owned NIXL descriptor with a live memory registration.
///
/// The registration owns `D`, so the descriptor's bytes remain alive through
/// explicit deregistration.
///
/// `D` must keep the address returned by `NixlDescriptor::as_ptr()` stable
/// when it is moved into and with this value. Descriptors whose backing bytes
/// are stored inline must be boxed or pinned before registration.
#[derive(Debug)]
pub struct RegisteredMemory<D: NixlDescriptor> {
    descriptor: D,
    handle: RegistrationHandle,
    metadata: NixlRegionMetadata,
}

impl<D: NixlDescriptor> RegisteredMemory<D> {
    pub fn register(agent: &Agent, descriptor: D) -> Result<Self, CoreError> {
        let handle = agent.register_memory(&descriptor, None)?;
        let metadata = {
            let mut descriptors = RegDescList::new(descriptor.mem_type())?;
            descriptors.add_storage_desc(&descriptor)?;
            NixlRegionMetadata::new(agent.get_local_partial_md(&descriptors, None)?)
        };
        Ok(Self {
            descriptor,
            handle,
            metadata,
        })
    }

    pub const fn descriptor(&self) -> &D {
        &self.descriptor
    }

    pub const fn metadata(&self) -> &NixlRegionMetadata {
        &self.metadata
    }

    /// Explicitly deregisters the descriptor.
    ///
    /// This is idempotent. `Drop` remains a best-effort fallback for callers
    /// that do not perform orderly shutdown. If deregistration returns an
    /// error, `self` still owns the descriptor and its backing memory.
    pub fn deregister(&mut self) -> Result<(), CoreError> {
        self.handle.deregister()?;
        Ok(())
    }
}

impl<D: NixlDescriptor> Drop for RegisteredMemory<D> {
    fn drop(&mut self) {
        // Drop cannot report cleanup failure to the caller. Rust releases the
        // descriptor after this method returns even when deregistration fails,
        // so orderly shutdown should call `deregister` and handle its result.
        if let Err(error) = self.deregister() {
            warn!(%error, "NIXL memory deregistration failed");
        }
    }
}

/// One standalone memory allocation with its live NIXL registration.
///
/// The region owns its backing memory `D` through the registration, so the
/// memory stays alive until the region is dropped. Staging and every segment
/// each own one region. Staging and local segments use [`SharedMemory`] so
/// connectors can map them; global segments use [`PrivateMemory`].
///
/// [`SharedMemory`]: crate::SharedMemory
/// [`PrivateMemory`]: crate::PrivateMemory
#[derive(Debug)]
pub struct Region<D: NixlDescriptor> {
    config: RegionConfig,
    pool_epoch: PoolEpoch,
    memory: RegisteredMemory<D>,
}

impl<D: NixlDescriptor> Region<D> {
    /// Registers `memory` with `agent` as the region described by `config`.
    fn register(agent: &Agent, config: RegionConfig, memory: D) -> Result<Self, CoreError> {
        validate_region_descriptor(config, &memory)?;

        Ok(Self {
            config,
            pool_epoch: PoolEpoch::INITIAL,
            memory: RegisteredMemory::register(agent, memory)?,
        })
    }

    /// Returns the configured identity and length of this region.
    pub const fn config(&self) -> RegionConfig {
        self.config
    }

    /// Returns the registration epoch of this region.
    pub const fn pool_epoch(&self) -> PoolEpoch {
        self.pool_epoch
    }

    /// Returns the backing memory of this region.
    pub const fn memory(&self) -> &D {
        self.memory.descriptor()
    }

    /// Returns the address of the backing memory in this process.
    ///
    /// Remote NIXL peers address this region by this value.
    pub fn base_address(&self) -> u64 {
        // SAFETY: the pointer is only converted to an integer, never accessed.
        unsafe { self.memory().as_ptr() as u64 }
    }

    /// Returns the serialized NIXL metadata of this region's registration.
    pub const fn metadata(&self) -> &NixlRegionMetadata {
        self.memory.metadata()
    }

    /// Deregisters this region's memory; idempotent.
    fn deregister(&mut self) -> Result<(), CoreError> {
        self.memory.deregister()
    }
}

/// One Store segment and the region that holds its memory.
#[derive(Debug)]
pub struct Segment<D: NixlDescriptor> {
    config: SegmentConfig,
    region: Region<D>,
}

impl<D: NixlDescriptor> Segment<D> {
    /// Builds the segment described by `config` around its registered `region`.
    ///
    /// Register the region with [`NixlAgent::register_region`] first. Returns
    /// `CoreError::SegmentRegionMismatch` when `region` was registered for a
    /// different region configuration than the segment's.
    pub fn new(config: SegmentConfig, region: Region<D>) -> Result<Self, CoreError> {
        if region.config() != config.region() {
            return Err(CoreError::SegmentRegionMismatch(config.id()));
        }
        Ok(Self { config, region })
    }

    /// Returns this segment's ID.
    pub const fn id(&self) -> SegmentId {
        self.config.id()
    }

    /// Returns this segment's configuration.
    pub const fn config(&self) -> SegmentConfig {
        self.config
    }

    /// Returns the region that holds this segment's memory.
    pub const fn region(&self) -> &Region<D> {
        &self.region
    }

    /// Returns the region that holds this segment's memory, for deregistration.
    pub(crate) const fn region_mut(&mut self) -> &mut Region<D> {
        &mut self.region
    }
}

/// The NSClient's single NIXL agent.
///
/// The agent registers and deregisters memory and will later run NIXL
/// transfers. It does not own the registered regions: callers create the
/// backing memory, register it here, and keep the returned [`Region`].
#[derive(Debug)]
pub struct NixlAgent {
    agent: Agent,
}

impl NixlAgent {
    /// Creates the agent named `agent_name` with a UCX backend for DRAM.
    ///
    /// Use this once at startup, before registering any memory. Returns
    /// `CoreError::NixlUnavailable` when the NIXL runtime library is missing,
    /// and a NIXL error when the UCX backend is unavailable or lacks DRAM.
    pub fn new(agent_name: &str) -> Result<Self, CoreError> {
        if nixl_sys::is_stub() {
            return Err(CoreError::NixlUnavailable);
        }
        Ok(Self {
            agent: create_ucx_agent(agent_name)?,
        })
    }

    /// Returns the underlying NIXL agent.
    pub const fn inner(&self) -> &Agent {
        &self.agent
    }

    /// Returns the agent's name, which remote peers use to address it.
    pub fn name(&self) -> String {
        self.agent.name()
    }

    /// Registers `memory` as the region described by `config`.
    ///
    /// The returned region owns `memory` and its registration and starts at
    /// `PoolEpoch::INITIAL`. Returns an error when the memory length differs
    /// from the configured length or NIXL rejects the registration.
    pub fn register_region<D: NixlDescriptor>(
        &self,
        config: RegionConfig,
        memory: D,
    ) -> Result<Region<D>, CoreError> {
        Region::register(&self.agent, config, memory)
    }

    /// Deregisters `region`'s memory.
    ///
    /// This is idempotent; dropping the region is a best-effort fallback.
    /// Returns the NIXL error when deregistration fails.
    pub fn deregister_region<D: NixlDescriptor>(
        &self,
        region: &mut Region<D>,
    ) -> Result<(), CoreError> {
        region.deregister()
    }

    /// Returns the agent-wide NIXL metadata that remote peers load.
    ///
    /// The metadata holds only the agent's connection information, not its
    /// registered memory, so a region such as staging stays unreachable by
    /// remote peers. A region is made reachable only by sharing its own
    /// region metadata. Returns the NIXL error on failure.
    pub fn local_metadata(&self) -> Result<NixlAgentMetadata, CoreError> {
        let no_memory = RegDescList::new(MemType::Dram)?;
        Ok(NixlAgentMetadata::new(
            self.agent.get_local_partial_md(&no_memory, None)?,
        ))
    }
}

/// Creates a NIXL agent with the UCX backend, which must support DRAM.
fn create_ucx_agent(agent_name: &str) -> Result<Agent, CoreError> {
    let agent = Agent::new(agent_name)?;
    let plugins = agent.get_available_plugins()?;
    let plugin = plugins
        .iter()
        .filter_map(Result::ok)
        .find(|&candidate| candidate == "UCX")
        .ok_or_else(|| CoreError::Nixl("UCX plugin is unavailable".into()))?;
    let (memory_types, parameters) = agent.get_plugin_params(plugin)?;
    if !memory_types
        .iter()
        .any(|memory_type| matches!(memory_type, Ok(MemType::Dram)))
    {
        return Err(CoreError::Nixl(
            "UCX backend does not support DRAM registration".into(),
        ));
    }
    agent.create_backend(plugin, &parameters)?;
    Ok(agent)
}

fn validate_region_descriptor(
    region: RegionConfig,
    descriptor: &impl NixlDescriptor,
) -> Result<(), CoreError> {
    let actual = descriptor.size();
    let expected = usize::try_from(region.length())
        .map_err(|_| CoreError::RegionTooLarge(region.id(), region.length()))?;
    if actual != expected {
        return Err(CoreError::RegionDescriptorSizeMismatch {
            region_id: region.id(),
            expected: region.length(),
            actual,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use nixl_store_types::internal::RegionId;
    use nixl_sys::{MemType, MemoryRegion};

    use super::*;

    #[derive(Debug)]
    struct Descriptor(Vec<u8>);

    impl MemoryRegion for Descriptor {
        unsafe fn as_ptr(&self) -> *const u8 {
            self.0.as_ptr()
        }

        fn size(&self) -> usize {
            self.0.len()
        }
    }

    impl NixlDescriptor for Descriptor {
        fn mem_type(&self) -> MemType {
            MemType::Dram
        }

        fn device_id(&self) -> u64 {
            0
        }
    }

    #[test]
    fn region_descriptor_must_have_the_region_length() {
        let region = RegionConfig::try_new(RegionId::new(3), 4096).unwrap();
        assert!(validate_region_descriptor(region, &Descriptor(vec![0; 4096])).is_ok());
        assert_eq!(
            validate_region_descriptor(region, &Descriptor(vec![0; 2048])),
            Err(CoreError::RegionDescriptorSizeMismatch {
                region_id: RegionId::new(3),
                expected: 4096,
                actual: 2048,
            })
        );
    }
}
