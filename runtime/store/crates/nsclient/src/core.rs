// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Startup composition: memory, NIXL registration, and the Manager request.

use std::collections::HashMap;
use std::ffi::CString;
use std::sync::Arc;

use nixl_store_allocator::{
    BuddyArena, BuddyLayout, LocalAllocator, LocalSegmentAllocator, SlotArena, SlotClass,
    SlotClassLayout,
};
use nixl_store_types::internal::{
    AllocationAuthority, MemoryType, NixlRemoteDescriptor, PoolEpoch, RegionId, RegisterRequest,
    SegmentCapacity, SegmentId, SegmentInfo, SizeClassId, SlotIndex,
};
use nixl_store_types::manager_rpc::PROTOCOL_VERSION;
use nixl_sys::{MemType, NixlDescriptor};
use tracing::{debug, error, warn};

use crate::{
    CoreError, LocalSlots, NixlAgent, NixlAgentMetadata, NixlRegionMetadata, NsClientConfig,
    PrivateMemory, Region, RegionConfig, Segment, SegmentConfig, SegmentRegistrationFailurePolicy,
    SharedMemory, SlotGeometry,
};

/// A configured segment that was left out because its registration failed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SegmentRegistrationFailure {
    segment_id: SegmentId,
    error: String,
}

impl SegmentRegistrationFailure {
    /// Returns the ID of the segment that failed to register.
    pub const fn segment_id(&self) -> SegmentId {
        self.segment_id
    }

    /// Returns a description of the registration error.
    pub fn error(&self) -> &str {
        &self.error
    }
}

/// Completed client-side startup state, before Manager RPC registration.
///
/// The core owns the staging region, every registered segment, and the
/// allocator that hands out the slots of staging and of the Local segments.
/// The NIXL agent is only used to register and deregister their memory.
#[derive(Debug)]
pub struct NsClientRuntime {
    config: NsClientConfig,
    staging: Region<SharedMemory>,
    allocator: Arc<LocalAllocator>,
    local_slots: Arc<LocalSlots>,
    local_segments: HashMap<SegmentId, Segment<SharedMemory>>,
    global_segments: HashMap<SegmentId, Segment<PrivateMemory>>,
    registration_failures: Vec<SegmentRegistrationFailure>,
    agent_metadata: NixlAgentMetadata,
    nixl_agent: NixlAgent,
}

impl NsClientRuntime {
    /// Creates the client's memory and registers it with a new NIXL agent.
    ///
    /// Use this once at process start. Staging is created in shared memory and
    /// registered first, then every segment in segment ID order: a Local
    /// (NSClient-authority) segment in its own shared memory, a Global
    /// (Manager-authority) one in private memory. A staging failure is always
    /// fatal. A segment failure either fails startup or leaves that segment
    /// out, according to the configured `SegmentRegistrationFailurePolicy`. A
    /// Local segment's slots can be allocated only once its registration
    /// succeeded. Returns an error when NIXL is unavailable.
    pub fn start(config: NsClientConfig, agent_name: &str) -> Result<Self, CoreError> {
        let segment_configs = configured_segments(&config);
        // Build the staging arena before any NIXL effect so staging
        // bookkeeping failure stops startup cleanly. Each Local segment's
        // arena is built inside `register_in_order` after its backing memory
        // is created, so `ContinueWithoutFailedSegments` can skip a segment
        // whose memory or bookkeeping fails.
        let staging_arena = region_arena(config.staging_region().id(), config.staging_layout())?;
        let nixl_agent = NixlAgent::new(agent_name)?;

        let staging_config = *config.staging_region();
        let staging_memory = SharedMemory::create_with_page_size(
            &memfd_name(staging_config),
            region_length(staging_config)?,
            staging_config.page_size(),
        )?;
        let staging = nixl_agent.register_region(staging_config, staging_memory)?;
        debug!(
            region_id = staging_config.id().get(),
            "staging region registered with NIXL"
        );

        let (created, registration_failures) = register_in_order(
            &segment_configs,
            config.segment_registration_failure_policy(),
            |segment_config| {
                let segment = create_segment(&nixl_agent, &config, segment_config)?;
                debug!(
                    segment_id = segment_config.id().get(),
                    region_id = segment_config.region_id().get(),
                    "segment registered with NIXL"
                );
                Ok(segment)
            },
            |segment| {
                let (segment_id, result) = match segment {
                    CreatedSegment::Local(mut segment, _) => (
                        segment.id(),
                        nixl_agent.deregister_region(segment.region_mut()),
                    ),
                    CreatedSegment::Global(mut segment) => (
                        segment.id(),
                        nixl_agent.deregister_region(segment.region_mut()),
                    ),
                };
                if let Err(error) = result {
                    warn!(
                        segment_id = segment_id.get(),
                        %error,
                        "segment deregistration failed after a startup failure"
                    );
                }
            },
        )?;
        let mut local_segments = HashMap::new();
        let mut local_allocators = Vec::new();
        let mut global_segments = HashMap::new();
        for segment in created {
            match segment {
                CreatedSegment::Local(segment, allocator) => {
                    local_segments.insert(segment.id(), segment);
                    local_allocators.push(allocator);
                }
                CreatedSegment::Global(segment) => {
                    global_segments.insert(segment.id(), segment);
                }
            }
        }
        let allocator = Arc::new(build_local_allocator(
            config.staging_region().id(),
            staging_arena,
            Vec::new(),
        )?);
        let local_slots = Arc::new(LocalSlots::new(
            local_allocators
                .into_iter()
                .map(|segment| {
                    let registered = &local_segments[&segment.segment_id()];
                    (
                        segment,
                        registered.region().pool_epoch(),
                        registered.config().allocation_constraints(),
                    )
                })
                .collect(),
        ));

        let agent_metadata = nixl_agent.local_metadata()?;
        Ok(Self {
            config,
            staging,
            allocator,
            local_slots,
            local_segments,
            global_segments,
            registration_failures,
            agent_metadata,
            nixl_agent,
        })
    }

    /// Returns the configuration this client was started with.
    pub const fn config(&self) -> &NsClientConfig {
        &self.config
    }

    /// Returns the NIXL agent that registered the client's memory.
    pub const fn nixl_agent(&self) -> &NixlAgent {
        &self.nixl_agent
    }

    /// Returns the staging region.
    pub const fn staging(&self) -> &Region<SharedMemory> {
        &self.staging
    }

    /// Returns the regions that hold local data: the staging region, then the
    /// region of each registered Local segment in segment ID order.
    pub fn local_regions(&self) -> impl Iterator<Item = &Region<SharedMemory>> {
        std::iter::once(&self.staging).chain(self.local_segments().map(Segment::region))
    }

    /// Returns the allocator for the slots of the staging region.
    ///
    /// Local segment allocators were moved into `local_slots()` at startup, so
    /// this allocator manages staging only. Share this one allocator instead
    /// of building another, so two users never get the same slot.
    pub(crate) fn allocator(&self) -> &Arc<LocalAllocator> {
        &self.allocator
    }

    /// Returns every successfully registered Local segment, in segment ID
    /// order.
    pub fn local_segments(&self) -> impl Iterator<Item = &Segment<SharedMemory>> {
        let mut segments = self.local_segments.values().collect::<Vec<_>>();
        segments.sort_unstable_by_key(|segment| segment.id().get());
        segments.into_iter()
    }

    /// Returns one registered Local segment, or `None` if it is not
    /// registered.
    pub fn local_segment(&self, segment_id: SegmentId) -> Option<&Segment<SharedMemory>> {
        self.local_segments.get(&segment_id)
    }

    /// Returns the slots of the registered Local segments. Every Local
    /// allocation goes through them, never through `allocator()` directly.
    ///
    /// Share this one object, so two users never get the same slot.
    pub const fn local_slots(&self) -> &Arc<LocalSlots> {
        &self.local_slots
    }

    /// Returns every successfully registered global segment.
    pub fn global_segments(&self) -> impl Iterator<Item = &Segment<PrivateMemory>> {
        self.global_segments.values()
    }

    /// Returns one registered global segment, or `None` if it is not registered.
    pub fn global_segment(&self, segment_id: SegmentId) -> Option<&Segment<PrivateMemory>> {
        self.global_segments.get(&segment_id)
    }

    /// Returns the number of live region registrations, including staging.
    pub fn registration_count(&self) -> usize {
        1 + self.local_segments.len() + self.global_segments.len()
    }

    /// Returns the segments left out because their registration failed.
    pub fn registration_failures(&self) -> &[SegmentRegistrationFailure] {
        &self.registration_failures
    }

    /// Returns the agent-wide NIXL metadata, which holds no registered memory.
    pub const fn agent_metadata(&self) -> &NixlAgentMetadata {
        &self.agent_metadata
    }

    /// Builds, but does not send, the initial Manager registration request.
    ///
    /// The request advertises every registered global segment in segment ID
    /// order, and never staging. Local segments are not advertised until the
    /// design of their capacity report exists. Returns an error when a segment
    /// cannot be described to the Manager.
    pub fn manager_registration(&self) -> Result<RegisterRequest, CoreError> {
        let agent_name = self.nixl_agent.name();
        let mut segments = self.global_segments.values().collect::<Vec<_>>();
        segments.sort_unstable_by_key(|segment| segment.id().get());
        let segments = segments
            .into_iter()
            .map(|segment| build_global_segment_info(segment, &agent_name))
            .collect::<Result<Vec<_>, CoreError>>()?;
        Ok(RegisterRequest::new(
            PROTOCOL_VERSION,
            segments,
            self.agent_metadata.as_bytes().to_vec(),
        ))
    }

    /// Deregisters every segment and then staging from NIXL, consuming the core.
    ///
    /// Call it only once every user of the core's memory has stopped. Every
    /// region is attempted even after a failure. Returns the first
    /// deregistration error, if any.
    pub fn shutdown(mut self) -> Result<(), CoreError> {
        // TODO: deregister in manager
        debug!(
            local_segments = self.local_segments.len(),
            global_segments = self.global_segments.len(),
            "deregistering NIXL regions"
        );
        let mut first_error = None;
        for segment in self.local_segments.values_mut() {
            if let Err(error) = self.nixl_agent.deregister_region(segment.region_mut())
                && first_error.is_none()
            {
                first_error = Some(error);
            }
        }
        for segment in self.global_segments.values_mut() {
            if let Err(error) = self.nixl_agent.deregister_region(segment.region_mut())
                && first_error.is_none()
            {
                first_error = Some(error);
            }
        }
        if let Err(error) = self.nixl_agent.deregister_region(&mut self.staging)
            && first_error.is_none()
        {
            first_error = Some(error);
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

/// Creates one global segment's private memory and registers it.
fn create_global_segment(
    nixl_agent: &NixlAgent,
    config: SegmentConfig,
) -> Result<Segment<PrivateMemory>, CoreError> {
    let memory = PrivateMemory::create_with_page_size(
        region_length(config.region())?,
        config.region().page_size(),
    )?;
    let region = nixl_agent.register_region(config.region(), memory)?;
    Segment::new(config, region)
}

/// A registered segment of either authority.
enum CreatedSegment {
    Local(Segment<SharedMemory>, LocalSegmentAllocator),
    Global(Segment<PrivateMemory>),
}

/// One region's built slot arena, matching either configured allocator mode.
enum RegionArena {
    Buddy(BuddyArena),
    SizeClasses(SlotArena),
}

/// Creates one segment's memory, prepares its Local arena when needed, and
/// registers it: shared memory for a Local segment, private memory for a
/// Global one.
fn create_segment(
    nixl_agent: &NixlAgent,
    client_config: &NsClientConfig,
    config: SegmentConfig,
) -> Result<CreatedSegment, CoreError> {
    match config.allocation_authority() {
        AllocationAuthority::NsClient => {
            let memory = SharedMemory::create_with_page_size(
                &memfd_name(config.region()),
                region_length(config.region())?,
                config.region().page_size(),
            )?;
            let allocator = local_segment_allocator(client_config, config.id())?;
            let region = nixl_agent.register_region(config.region(), memory)?;
            Ok(CreatedSegment::Local(
                Segment::new(config, region)?,
                allocator,
            ))
        }
        AllocationAuthority::Manager => Ok(CreatedSegment::Global(create_global_segment(
            nixl_agent, config,
        )?)),
    }
}

/// Builds the arena of a Local segment from its configured slot geometry.
fn local_segment_allocator(
    config: &NsClientConfig,
    segment_id: SegmentId,
) -> Result<LocalSegmentAllocator, CoreError> {
    let (segment, layout) = config
        .segment(segment_id)
        .zip(config.local_layout(segment_id))
        .expect("Local segments are configured");
    Ok(match region_arena(segment.region_id(), layout)? {
        RegionArena::Buddy(arena) => LocalSegmentAllocator::new(segment_id, arena),
        RegionArena::SizeClasses(arena) => LocalSegmentAllocator::new(segment_id, arena),
    })
}

/// Combines the staging arena and the registered Local segment arenas into a
/// `LocalAllocator`.
fn build_local_allocator(
    staging_region_id: RegionId,
    staging: RegionArena,
    segments: Vec<LocalSegmentAllocator>,
) -> Result<LocalAllocator, CoreError> {
    match staging {
        RegionArena::Buddy(arena) => LocalAllocator::new(segments, arena),
        RegionArena::SizeClasses(arena) => LocalAllocator::new(segments, arena),
    }
    .map_err(|error| {
        error!(
            %error,
            "Local allocator rejected staging and the Local segments"
        );
        CoreError::AllocatorBookkeeping(staging_region_id)
    })
}

/// Builds the slot arena of region `region_id` from its slot geometry.
fn region_arena(region_id: RegionId, geometry: &SlotGeometry) -> Result<RegionArena, CoreError> {
    match geometry {
        SlotGeometry::Buddy {
            first_slot_index,
            layout,
        } => Ok(RegionArena::Buddy(buddy_arena(
            region_id,
            *first_slot_index,
            layout,
        )?)),
        SlotGeometry::SizeClasses(classes) => Ok(RegionArena::SizeClasses(size_class_arena(
            region_id, classes,
        )?)),
    }
}

/// Builds the allocator over staging and the Local segments in `live`, each
/// divided by its slot geometry.
#[cfg(test)]
fn local_allocator(
    config: &NsClientConfig,
    live: &[SegmentId],
) -> Result<LocalAllocator, CoreError> {
    let staging = region_arena(config.staging_region().id(), config.staging_layout())?;
    let mut segments = Vec::with_capacity(live.len());
    for &segment_id in live {
        segments.push(local_segment_allocator(config, segment_id)?);
    }
    build_local_allocator(config.staging_region().id(), staging, segments)
}

/// Builds the buddy arena of region `region_id`.
fn buddy_arena(
    region_id: RegionId,
    first_slot_index: SlotIndex,
    layout: &BuddyLayout,
) -> Result<BuddyArena, CoreError> {
    BuddyArena::try_new(region_id, first_slot_index, layout.clone())
        .map_err(|_| CoreError::AllocatorBookkeeping(region_id))
}

/// Builds the size-class arena of region `region_id`.
fn size_class_arena(
    region_id: RegionId,
    classes: &[(SizeClassId, SlotClassLayout)],
) -> Result<SlotArena, CoreError> {
    let classes = classes
        .iter()
        .map(|&(id, layout)| SlotClass::new(id, layout))
        .collect();
    SlotArena::try_new(region_id, classes).map_err(|_| CoreError::InvalidClassGeometry(region_id))
}

/// Returns the configured segments in ID order.
fn configured_segments(config: &NsClientConfig) -> Vec<SegmentConfig> {
    let mut segments = config.segments().copied().collect::<Vec<_>>();
    segments.sort_unstable_by_key(|segment| segment.id().get());
    segments
}

/// The segments `register_in_order` created, and those it left out.
type Registered<T> = Result<(Vec<T>, Vec<SegmentRegistrationFailure>), CoreError>;

/// Creates and registers `segments` in the given order, applying `policy`
/// to each failure.
///
/// Under `ContinueWithoutFailedSegments` a failed segment is left out and
/// recorded. Under `FailStartup` the first failure discards every segment
/// created so far, newest first, and is returned as
/// `CoreError::SegmentRegistration`.
fn register_in_order<T>(
    segments: &[SegmentConfig],
    policy: SegmentRegistrationFailurePolicy,
    mut create: impl FnMut(SegmentConfig) -> Result<T, CoreError>,
    mut discard: impl FnMut(T),
) -> Registered<T> {
    let mut created = Vec::with_capacity(segments.len());
    let mut failures = Vec::new();
    for &segment in segments {
        match create(segment) {
            Ok(value) => created.push(value),
            Err(error) => match segment_registration_failure(policy, segment.id(), error) {
                Ok(failure) => {
                    warn!(
                        segment_id = segment.id().get(),
                        region_id = segment.region_id().get(),
                        error = failure.error(),
                        "continuing without segment after registration failure"
                    );
                    failures.push(failure);
                }
                Err(error) => {
                    while let Some(value) = created.pop() {
                        discard(value);
                    }
                    return Err(error);
                }
            },
        }
    }
    Ok((created, failures))
}

/// Applies the failure policy to one segment's registration error.
fn segment_registration_failure(
    policy: SegmentRegistrationFailurePolicy,
    segment_id: SegmentId,
    error: CoreError,
) -> Result<SegmentRegistrationFailure, CoreError> {
    match policy {
        SegmentRegistrationFailurePolicy::ContinueWithoutFailedSegments => {
            Ok(SegmentRegistrationFailure {
                segment_id,
                error: error.to_string(),
            })
        }
        SegmentRegistrationFailurePolicy::FailStartup => Err(CoreError::SegmentRegistration {
            segment_id,
            error: error.to_string(),
        }),
    }
}

/// Returns a region's length as an allocation size for this process.
fn region_length(config: RegionConfig) -> Result<usize, CoreError> {
    usize::try_from(config.length())
        .map_err(|_| CoreError::RegionTooLarge(config.id(), config.length()))
}

/// Returns a debugging label for a region's memfd.
///
/// The label only appears in `/proc/<pid>/fd` and `/proc/<pid>/maps`. memfd
/// names are not a namespace: they need not be unique and nothing can open a
/// memfd by name. A connector gets the file descriptor itself, passed over its
/// Unix socket by this process.
fn memfd_name(config: RegionConfig) -> CString {
    CString::new(format!("nixl-store-region-{}", config.id().get()))
        .expect("a formatted integer contains no NUL byte")
}

/// Describes one registered global segment to the Manager.
fn build_global_segment_info(
    segment: &Segment<PrivateMemory>,
    agent_name: &str,
) -> Result<SegmentInfo, CoreError> {
    let region = segment.region();
    let memory_type = remote_memory_type(region.memory().mem_type())
        .ok_or(CoreError::UnsupportedGlobalSegmentMemoryType(segment.id()))?;
    let descriptor = NixlRemoteDescriptor::new(
        region.base_address(),
        region.memory().device_id(),
        memory_type,
        agent_name.to_owned(),
    );
    build_global_segment_info_from_parts(
        segment.config(),
        region.pool_epoch(),
        descriptor,
        region.metadata(),
    )
}

/// Joins a global segment's configuration with its registration details.
fn build_global_segment_info_from_parts(
    config: SegmentConfig,
    pool_epoch: PoolEpoch,
    descriptor: NixlRemoteDescriptor,
    metadata: &NixlRegionMetadata,
) -> Result<SegmentInfo, CoreError> {
    if config.allocation_authority() != AllocationAuthority::Manager {
        return Err(CoreError::GlobalSegmentRequiresManagerAuthority(
            config.id(),
        ));
    }

    Ok(SegmentInfo::new(
        config.id(),
        config.region_id(),
        pool_epoch,
        descriptor,
        SegmentCapacity::Manager,
        config.allocation_constraints(),
        config.total_capacity_bytes(),
        metadata.as_bytes().to_vec(),
    ))
}

/// Maps a NIXL memory type to the Manager's memory type, if it is supported.
fn remote_memory_type(memory_type: MemType) -> Option<MemoryType> {
    match memory_type {
        MemType::Dram => Some(MemoryType::CpuDram),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use nixl_store_types::internal::{AllocationConstraints, PeerId, RegionId, SlotIndex};

    use super::*;
    use crate::{AllocatorConfig, ClientSlotLayout};

    fn segment(authority: AllocationAuthority) -> SegmentConfig {
        SegmentConfig::try_new(
            SegmentId::try_new(7, authority).unwrap(),
            RegionConfig::try_new(RegionId::new(3), 4096).unwrap(),
            AllocationConstraints::new(1, 4096, 64),
            4096,
        )
        .unwrap()
    }

    fn descriptor() -> NixlRemoteDescriptor {
        NixlRemoteDescriptor::new(0x1000, 0, MemoryType::CpuDram, "agent".to_owned())
    }

    #[test]
    fn the_staging_allocator_hands_out_slots_of_the_staging_region() {
        let staging = RegionConfig::try_new(RegionId::new(1), 256).unwrap();
        let global = segment(AllocationAuthority::Manager);
        let staging_classes = vec![(
            SizeClassId::new(1),
            SlotClassLayout::try_new(SlotIndex::new(0), 4, 64, 0, 64, 256).unwrap(),
        )];
        let config = NsClientConfig::try_new(
            staging,
            AllocatorConfig::SizeClasses {
                staging_classes,
                client_slot_layout: ClientSlotLayout::default(),
            },
            vec![global],
        )
        .unwrap();

        let allocator = local_allocator(&config, &[]).unwrap();
        let slot = allocator.allocate_staging(64).unwrap();
        assert_eq!(slot.region_id(), RegionId::new(1));
        assert_eq!(slot.capacity(), 64);
        assert!(allocator.allocate_staging(65).is_err());
    }

    #[test]
    fn global_segment_snapshot_joins_static_and_registered_state() {
        let segment = segment(AllocationAuthority::Manager);
        let info = build_global_segment_info_from_parts(
            segment,
            PoolEpoch::INITIAL,
            descriptor(),
            &NixlRegionMetadata::new(vec![1, 2, 3]),
        )
        .unwrap();

        assert_eq!(info.segment_id(), segment.id());
        assert_eq!(info.region_id(), RegionId::new(3));
        assert_eq!(info.pool_epoch(), PoolEpoch::INITIAL);
        assert_eq!(info.remote_descriptor(), &descriptor());
        assert_eq!(info.allocation_authority(), AllocationAuthority::Manager);
        assert!(info.capacity_report().is_none());
        assert_eq!(info.transport_metadata(), &[1, 2, 3]);
    }

    #[test]
    fn global_segment_snapshot_rejects_local_segments() {
        let local = segment(AllocationAuthority::NsClient);
        assert_eq!(
            build_global_segment_info_from_parts(
                local,
                PoolEpoch::INITIAL,
                descriptor(),
                &NixlRegionMetadata::new(vec![]),
            )
            .unwrap_err(),
            CoreError::GlobalSegmentRequiresManagerAuthority(local.id())
        );
    }

    #[test]
    fn segment_registration_policy_controls_partial_startup() {
        let segment_id = SegmentId::try_new(7, AllocationAuthority::Manager).unwrap();
        let failure = segment_registration_failure(
            SegmentRegistrationFailurePolicy::ContinueWithoutFailedSegments,
            segment_id,
            CoreError::Nixl("registration failed".into()),
        )
        .unwrap();
        assert_eq!(failure.segment_id(), segment_id);
        assert!(failure.error().contains("registration failed"));

        assert!(matches!(
            segment_registration_failure(
                SegmentRegistrationFailurePolicy::FailStartup,
                segment_id,
                CoreError::Nixl("registration failed".into()),
            ),
            Err(CoreError::SegmentRegistration {
                segment_id: failed,
                ..
            }) if failed == segment_id
        ));
    }

    fn segments(ids: &[u64]) -> Vec<SegmentConfig> {
        ids.iter()
            .map(|&id| {
                SegmentConfig::try_new(
                    SegmentId::try_new(id, AllocationAuthority::Manager).unwrap(),
                    RegionConfig::try_new(RegionId::new(id), 4096).unwrap(),
                    AllocationConstraints::new(1, 4096, 64),
                    4096,
                )
                .unwrap()
            })
            .collect()
    }

    fn id(id: u64) -> SegmentId {
        SegmentId::try_new(id, AllocationAuthority::Manager).unwrap()
    }

    /// Registers `ids`, failing the one in `failing`, and records the order
    /// of creation and of discarding.
    fn register(
        ids: &[u64],
        failing: u64,
        policy: SegmentRegistrationFailurePolicy,
    ) -> (Registered<SegmentId>, Vec<SegmentId>, Vec<SegmentId>) {
        let mut created = Vec::new();
        let mut discarded = Vec::new();
        let result = register_in_order(
            &segments(ids),
            policy,
            |config| {
                created.push(config.id());
                if config.id() == id(failing) {
                    Err(CoreError::Nixl("registration failed".into()))
                } else {
                    Ok(config.id())
                }
            },
            |segment| discarded.push(segment),
        );
        (result, created, discarded)
    }

    #[test]
    fn continue_policy_skips_failed_segments() {
        let (result, _, discarded) = register(
            &[1, 2, 3],
            2,
            SegmentRegistrationFailurePolicy::ContinueWithoutFailedSegments,
        );
        let (live, failures) = result.unwrap();
        assert_eq!(live, vec![id(1), id(3)]);
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].segment_id(), id(2));
        assert!(discarded.is_empty());
    }

    #[test]
    fn fail_startup_discards_every_created_segment() {
        let (result, _, discarded) =
            register(&[1, 2, 3], 3, SegmentRegistrationFailurePolicy::FailStartup);
        assert!(matches!(
            result,
            Err(CoreError::SegmentRegistration { segment_id, .. }) if segment_id == id(3)
        ));
        assert_eq!(discarded, vec![id(2), id(1)]);
    }

    #[test]
    fn registration_runs_in_the_given_order() {
        let (_, created, _) = register(
            &[3, 1, 2],
            0,
            SegmentRegistrationFailurePolicy::ContinueWithoutFailedSegments,
        );
        assert_eq!(created, vec![id(3), id(1), id(2)]);
    }

    #[test]
    fn local_allocator_covers_only_live_segments() {
        let local = |id| SegmentId::try_new(id, AllocationAuthority::NsClient).unwrap();
        let first = SlotIndex::FIRST_LOCAL.get();
        let classes = |first_index: u64, count| {
            vec![(
                SizeClassId::new(1),
                SlotClassLayout::try_new(SlotIndex::new(first_index), count, 64, 0, 64, 64 * count)
                    .unwrap(),
            )]
        };
        let segment = |id, region| {
            SegmentConfig::try_new(
                local(id),
                RegionConfig::try_new(RegionId::new(region), 128).unwrap(),
                AllocationConstraints::new(1, 1, 1),
                128,
            )
            .unwrap()
        };
        let config = NsClientConfig::try_new(
            RegionConfig::try_new(RegionId::new(1), 64).unwrap(),
            AllocatorConfig::SizeClasses {
                staging_classes: classes(0, 1),
                client_slot_layout: ClientSlotLayout::try_new(vec![
                    crate::SegmentSlotLayout::new(
                        local(10),
                        crate::SlotIndexRange::try_new(SlotIndex::new(first), 2).unwrap(),
                        classes(first, 2),
                    ),
                    crate::SegmentSlotLayout::new(
                        local(20),
                        crate::SlotIndexRange::try_new(SlotIndex::new(first + 2), 2).unwrap(),
                        classes(first + 2, 2),
                    ),
                ])
                .unwrap(),
            },
            vec![segment(10, 2), segment(20, 3)],
        )
        .unwrap();

        let allocator = local_allocator(&config, &[local(20)]).unwrap();
        assert_eq!(
            allocator.allocate_local(local(10), 1),
            Err(nixl_store_allocator::AllocatorError::UnknownLocalSegment(
                local(10)
            ))
        );
        let allocation = allocator.allocate_local(local(20), 1).unwrap();
        assert_eq!(allocation.region_id(), RegionId::new(3));
        allocator.release_local(allocation).unwrap();
        assert_eq!(
            allocator.local_segment_ids().collect::<Vec<_>>(),
            vec![local(20)]
        );
    }

    #[test]
    fn only_dram_is_a_supported_remote_memory_type() {
        assert_eq!(remote_memory_type(MemType::Dram), Some(MemoryType::CpuDram));
        assert_eq!(remote_memory_type(MemType::Vram), None);
    }

    #[test]
    fn local_slots_cover_only_live_segments() {
        let local = |id| SegmentId::try_new(id, AllocationAuthority::NsClient).unwrap();
        let segment = |id, region| {
            SegmentConfig::try_new(
                local(id),
                RegionConfig::try_new(RegionId::new(region), 128).unwrap(),
                AllocationConstraints::new(64, 128, 64),
                128,
            )
            .unwrap()
        };
        let config = NsClientConfig::try_new(
            RegionConfig::try_new(RegionId::new(1), 64).unwrap(),
            AllocatorConfig::Buddy {
                staging_buffers: 64..=64,
            },
            vec![segment(10, 2), segment(20, 3)],
        )
        .unwrap();

        let segment = local_segment_allocator(&config, local(20)).unwrap();
        let constraints = config.segment(local(20)).unwrap().allocation_constraints();
        let slots = LocalSlots::new(vec![(segment, PoolEpoch::INITIAL, constraints)]);
        let counts = slots.counts();
        assert_eq!(counts.len(), 1);
        assert_eq!(counts[0].0, local(20));
        let slot = slots.propose(PeerId::new(1), 100).unwrap();
        assert_eq!(slot.range().region_id(), RegionId::new(3));
        // Segment 10 has three blocks: its 128-byte block and the halves.
        assert_eq!(
            slot.slot_ref().slot_id().slot_index(),
            SlotIndex::new(SlotIndex::FIRST_LOCAL.get() + 3)
        );
        assert_eq!(slots.counts()[0].1.allocated_bytes, 128);
        slots.release_unpublished(slot);
        assert_eq!(slots.counts()[0].1.allocated_bytes, 0);
    }

    #[test]
    fn local_slots_propose_only_within_segment_object_size_limits() {
        let settings = crate::settings::Settings::from_toml(
            r#"
            global_segment = []

            [[local_segment]]
            length = "4KiB"
            min_object = 1024
            max_object = 1536

            [[local_segment]]
            length = "4KiB"
            min_object = 1
            max_object = "4KiB"
            "#,
        )
        .unwrap();
        let config = settings.nsclient_config().unwrap();
        let local = |id| SegmentId::try_new(id, AllocationAuthority::NsClient).unwrap();
        let (first, second) = (local(1), local(2));
        let entry = |id| {
            (
                local_segment_allocator(&config, id).unwrap(),
                PoolEpoch::INITIAL,
                config.segment(id).unwrap().allocation_constraints(),
            )
        };
        let only_first = LocalSlots::new(vec![entry(first)]);
        let peer = PeerId::new(1);
        assert!(only_first.propose(peer, 64).is_none());
        assert!(only_first.propose(peer, 1700).is_none());

        let slots = LocalSlots::new(vec![entry(first), entry(second)]);

        // 64 < 1024 and 1700 > 1536 both fit in segment 1's buddy blocks
        // (1024..=2048), yet segment 1's object-size limits reject both.
        let small = slots.propose(peer, 64).unwrap();
        assert_eq!(small.segment_id(), second);
        slots.release_unpublished(small);

        let above = slots.propose(peer, 1700).unwrap();
        assert_eq!(above.segment_id(), second);
        slots.release_unpublished(above);

        let exact_min = slots.propose(peer, 1024).unwrap();
        assert_eq!(exact_min.segment_id(), first);
        slots.release_unpublished(exact_min);

        let exact_max = slots.propose(peer, 1536).unwrap();
        assert_eq!(exact_max.segment_id(), first);
        slots.release_unpublished(exact_max);
    }

    #[test]
    fn buddy_local_allocator_covers_only_live_segments() {
        let local = |id| SegmentId::try_new(id, AllocationAuthority::NsClient).unwrap();
        let first = SlotIndex::FIRST_LOCAL.get();
        let segment = |id, region| {
            SegmentConfig::try_new(
                local(id),
                RegionConfig::try_new(RegionId::new(region), 128).unwrap(),
                AllocationConstraints::new(1, 1, 1),
                128,
            )
            .unwrap()
        };
        let config = NsClientConfig::try_new(
            RegionConfig::try_new(RegionId::new(1), 64).unwrap(),
            AllocatorConfig::Buddy {
                staging_buffers: 64..=64,
            },
            vec![segment(20, 3), segment(10, 2)],
        )
        .unwrap();

        let allocator = local_allocator(&config, &[local(20)]).unwrap();
        assert_eq!(
            allocator.allocate_local(local(10), 1),
            Err(nixl_store_allocator::AllocatorError::UnknownLocalSegment(
                local(10)
            ))
        );
        let allocation = allocator.allocate_local(local(20), 1).unwrap();
        assert_eq!(allocation.region_id(), RegionId::new(3));
        // Segment 10 comes first in ID order and has 128 one-byte blocks.
        assert_eq!(allocation.slot_index(), SlotIndex::new(first + 128));
        allocator.release_local(allocation).unwrap();
        assert_eq!(
            allocator.local_segment_ids().collect::<Vec<_>>(),
            vec![local(20)]
        );
    }
}
