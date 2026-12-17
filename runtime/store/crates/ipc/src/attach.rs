// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Attachment handshake: the three messages that open a connection.
//!
//! The connector sends Hello with its namespace, requested record capacity
//! and liveness memfd. NSClient replies with Offer, which carries the
//! session, the granted capacity, the region table and, in `SCM_RIGHTS`, one
//! memfd per region, the completion memfd and both directed eventfds; or
//! with Rejected. The connector validates and maps everything, then confirms
//! with Attached. NSClient then tests the connector's liveness lock (see
//! [`crate::liveness`]). The format is specified in
//! `docs/ipc-attach-handshake.md`.

use std::collections::{HashMap, HashSet};
use std::io;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::time::Instant;

use anodized::spec;
use nixl_store_types::api::{IdentifierLimits, IdentifierTooLong, Namespace};
use nixl_store_types::internal::{IpcRegionInfo, IpcRegionKind, IpcSessionId, PoolEpoch, RegionId};
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::completion::{CompletionError, CompletionMapping, ConnectorRecords, PeerRecords};
pub use crate::frame::FrameError;
use crate::frame::{self, MAX_FDS};
use crate::liveness::{LivenessError, LivenessLock, PeerLiveness};
use crate::{MemfdError, SealedMemfd, SharedMapping};

/// Version of the IPC protocol. Every handshake message starts with it.
pub const IPC_PROTOCOL_VERSION: u16 = 2;

/// Most regions that one Offer describes, so that its descriptors fit one
/// `sendmsg`: one per region, the completion memfd and two eventfds.
pub const MAX_REGIONS: usize = MAX_FDS - 3;

/// Largest handshake message. An Offer of [`MAX_REGIONS`] regions fits.
const MAX_MESSAGE: u32 = 64 << 10;

/// Why NSClient refused an attachment.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum AttachRejection {
    /// The connector does not run as NSClient's effective uid.
    PeerNotAdmitted,
    /// The connector speaks another protocol version.
    ProtocolVersion,
    /// Hello is not a valid frame or message, or does not carry exactly one
    /// descriptor.
    Malformed,
    /// The namespace is longer than NSClient admits.
    Namespace,
    /// The requested record capacity is zero.
    Capacity,
    /// NSClient declined for a reason of its own, such as shutting down.
    Refused,
    /// Hello's descriptor is not a liveness memfd, or its lock is not held.
    Liveness,
}

#[derive(Debug, thiserror::Error)]
pub enum HandshakeError {
    #[error(transparent)]
    Frame(#[from] FrameError),
    #[error("peer speaks IPC protocol version {peer}, this process {local}")]
    VersionMismatch { peer: u16, local: u16 },
    #[error("malformed handshake message: {0}")]
    Decode(#[from] postcard::Error),
    #[error("handshake message has {0} trailing bytes")]
    TrailingBytes(usize),
    #[error("NSClient rejected the attachment: {0:?}")]
    Rejected(AttachRejection),
    #[error("peer {0:?} does not run as this process's effective uid")]
    PeerNotAdmitted(PeerCredentials),
    #[error("setting up the socket failed: {0}")]
    Socket(io::Error),
    #[error("reading the peer's credentials failed: {0}")]
    Credentials(io::Error),
    #[error("namespace of {} bytes exceeds the limit of {}", .0.length(), .0.maximum())]
    Namespace(IdentifierTooLong),
    #[error("requested record capacity is zero")]
    ZeroCapacity,
    #[error("NSClient granted record capacity {granted}, requested {requested}")]
    Capacity { requested: u32, granted: u32 },
    #[error("Offer describes {0} regions, more than {MAX_REGIONS}")]
    TooManyRegions(usize),
    #[error("Offer names region {0:?} twice")]
    DuplicateRegion(RegionId),
    #[error("Offer descriptors {first} and {second} are the same memfd")]
    SharedMemfd { first: usize, second: usize },
    #[error("message carried {actual} file descriptors, expected {expected}")]
    FdCount { expected: usize, actual: usize },
    #[error("connector confirmed session {actual:?}, offered {expected:?}")]
    SessionMismatch {
        expected: IpcSessionId,
        actual: IpcSessionId,
    },
    #[error("received region memfd is invalid: {0}")]
    Memfd(#[from] MemfdError),
    #[error("received completion memfd or eventfds are invalid: {0}")]
    Completion(#[from] CompletionError),
    #[error("liveness lock: {0}")]
    Liveness(#[from] LivenessError),
}

/// Credentials of the peer process, as the kernel recorded them when the
/// socket connected. The pid is 0 when the peer is outside this process's pid
/// namespace.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PeerCredentials {
    pid: i32,
    uid: u32,
    gid: u32,
}

impl PeerCredentials {
    pub const fn pid(self) -> i32 {
        self.pid
    }

    pub const fn uid(self) -> u32 {
        self.uid
    }

    pub const fn gid(self) -> u32 {
        self.gid
    }
}

// Wire messages. Field order is the encoding; see the handshake spec.

#[derive(Serialize, Deserialize)]
struct Hello {
    namespace: Vec<u8>,
    capacity: u32,
}

#[derive(Serialize, Deserialize)]
enum Reply {
    Offer(Offer),
    Rejected(AttachRejection),
}

#[derive(Serialize, Deserialize)]
struct Offer {
    session: u64,
    capacity: u32,
    regions: Vec<WireRegion>,
}

#[derive(Serialize, Deserialize)]
struct WireRegion {
    region_id: u64,
    kind: WireRegionKind,
    length: u64,
    pool_epoch: u64,
}

#[derive(Serialize, Deserialize)]
enum WireRegionKind {
    Staging,
    Local,
}

#[derive(Serialize, Deserialize)]
struct Attached {
    session: u64,
}

impl From<IpcRegionInfo> for WireRegion {
    fn from(info: IpcRegionInfo) -> Self {
        Self {
            region_id: info.region_id().get(),
            kind: match info.kind() {
                IpcRegionKind::Staging => WireRegionKind::Staging,
                IpcRegionKind::Local => WireRegionKind::Local,
            },
            length: info.length(),
            pool_epoch: info.pool_epoch().get(),
        }
    }
}

impl From<&WireRegion> for IpcRegionInfo {
    fn from(region: &WireRegion) -> Self {
        let kind = match region.kind {
            WireRegionKind::Staging => IpcRegionKind::Staging,
            WireRegionKind::Local => IpcRegionKind::Local,
        };
        IpcRegionInfo::new(
            RegionId::new(region.region_id),
            kind,
            region.length,
            PoolEpoch::new(region.pool_epoch),
        )
    }
}

fn send<T: Serialize>(
    stream: &UnixStream,
    message: &T,
    fds: &[BorrowedFd<'_>],
    deadline: Instant,
) -> Result<(), HandshakeError> {
    let payload = postcard::to_extend(message, postcard::to_allocvec(&IPC_PROTOCOL_VERSION)?)?;
    frame::send(stream, &payload, fds, deadline)?;
    Ok(())
}

/// Receives one message and the descriptors of its frame. On any error the
/// descriptors are closed.
fn receive<T: DeserializeOwned>(
    stream: &UnixStream,
    deadline: Instant,
) -> Result<(T, Vec<OwnedFd>), HandshakeError> {
    let (payload, fds) = frame::receive(stream, MAX_MESSAGE, deadline)?;
    Ok((decode(&payload)?, fds))
}

fn decode<T: DeserializeOwned>(payload: &[u8]) -> Result<T, HandshakeError> {
    let (peer, rest) = postcard::take_from_bytes::<u16>(payload)?;
    if peer != IPC_PROTOCOL_VERSION {
        return Err(HandshakeError::VersionMismatch {
            peer,
            local: IPC_PROTOCOL_VERSION,
        });
    }
    let (message, rest) = postcard::take_from_bytes(rest)?;
    if !rest.is_empty() {
        return Err(HandshakeError::TrailingBytes(rest.len()));
    }
    Ok(message)
}

fn expect_fds(fds: &[OwnedFd], expected: usize) -> Result<(), HandshakeError> {
    if fds.len() != expected {
        return Err(HandshakeError::FdCount {
            expected,
            actual: fds.len(),
        });
    }
    Ok(())
}

// NSClient side.

/// A connector's admitted Hello, waiting for NSClient to offer or reject.
#[derive(Debug)]
pub struct AttachRequest {
    stream: UnixStream,
    peer: PeerCredentials,
    peer_liveness: PeerLiveness,
    namespace: Namespace,
    capacity: u32,
    deadline: Instant,
}

/// NSClient side of a completed handshake.
#[derive(Debug)]
pub struct ClientAttachment {
    /// The connected socket, nonblocking, at a frame boundary.
    pub stream: UnixStream,
    pub peer: PeerCredentials,
    /// The connector's liveness lock: once it is gone, the connector has
    /// ended access to this attachment's memory.
    pub peer_liveness: PeerLiveness,
    pub namespace: Namespace,
    pub session: IpcSessionId,
    pub capacity: u32,
}

/// Admits the connector on `stream` and reads its Hello.
///
/// The connector must run as this process's effective uid, and must hold the
/// liveness lock of the memfd it sends with Hello. A connector that is not
/// admitted, or whose Hello is not acceptable, receives Rejected and
/// the call fails. `deadline` bounds the whole handshake, including the later
/// [`AttachRequest::offer`] or [`AttachRequest::reject`].
pub fn accept(
    stream: UnixStream,
    limits: IdentifierLimits,
    deadline: Instant,
) -> Result<AttachRequest, HandshakeError> {
    stream
        .set_nonblocking(true)
        .map_err(HandshakeError::Socket)?;
    let peer = peer_credentials(&stream)?;
    match admit(&stream, peer, limits, deadline) {
        Ok((peer_liveness, namespace, capacity)) => Ok(AttachRequest {
            stream,
            peer,
            peer_liveness,
            namespace,
            capacity,
            deadline,
        }),
        Err((Some(reason), error)) => Err(refuse(&stream, reason, deadline, error)),
        Err((None, error)) => Err(error),
    }
}

/// Checks the connector and reads and checks its Hello. An error carries
/// the reason to send in Rejected, or `None` when Hello did not arrive: on
/// end of file, at the deadline or on a socket error.
fn admit(
    stream: &UnixStream,
    peer: PeerCredentials,
    limits: IdentifierLimits,
    deadline: Instant,
) -> Result<(PeerLiveness, Namespace, u32), (Option<AttachRejection>, HandshakeError)> {
    let rejected = |reason| move |error: HandshakeError| (Some(reason), error);
    if peer.uid != rustix::process::geteuid().as_raw() {
        let error = HandshakeError::PeerNotAdmitted(peer);
        return Err(rejected(AttachRejection::PeerNotAdmitted)(error));
    }
    let (payload, fds) =
        frame::receive(stream, MAX_MESSAGE, deadline).map_err(|error| match error {
            FrameError::Closed | FrameError::Deadline | FrameError::Io(_) => (None, error.into()),
            error => (Some(AttachRejection::Malformed), error.into()),
        })?;
    let hello: Hello = decode(&payload).map_err(|error| match error {
        HandshakeError::VersionMismatch { .. } => (Some(AttachRejection::ProtocolVersion), error),
        error => (Some(AttachRejection::Malformed), error),
    })?;
    expect_fds(&fds, 1).map_err(rejected(AttachRejection::Malformed))?;
    let liveness = fds.into_iter().next().expect("one descriptor was checked");
    let peer_liveness = PeerLiveness::from_received(liveness)
        .map_err(|error| (Some(AttachRejection::Liveness), error.into()))?;
    let namespace = Namespace::try_new(&hello.namespace, limits).map_err(|error| {
        (
            Some(AttachRejection::Namespace),
            HandshakeError::Namespace(error),
        )
    })?;
    if hello.capacity == 0 {
        return Err(rejected(AttachRejection::Capacity)(
            HandshakeError::ZeroCapacity,
        ));
    }
    Ok((peer_liveness, namespace, hello.capacity))
}

/// Sends Rejected on a best-effort basis and returns `error`: the attachment
/// fails whether or not the connector learns why. Closing the socket with
/// Hello unread still lets the connector read Rejected first.
fn refuse(
    stream: &UnixStream,
    reason: AttachRejection,
    deadline: Instant,
    error: HandshakeError,
) -> HandshakeError {
    let _ = send(stream, &Reply::Rejected(reason), &[], deadline);
    error
}

/// `SO_PEERCRED`. The pid is 0 when the peer is outside this process's pid
/// namespace, which rustix's `UCred` cannot represent, so read `ucred` here.
fn peer_credentials(stream: &UnixStream) -> Result<PeerCredentials, HandshakeError> {
    let mut ucred = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let mut length = size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: the socket fd is open for the call, and `ucred` and `length` are
    // valid for writes of the sizes passed.
    let result = unsafe {
        libc::getsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&raw mut ucred).cast(),
            &mut length,
        )
    };
    if result != 0 {
        return Err(HandshakeError::Credentials(io::Error::last_os_error()));
    }
    Ok(PeerCredentials {
        pid: ucred.pid,
        uid: ucred.uid,
        gid: ucred.gid,
    })
}

impl AttachRequest {
    pub fn peer(&self) -> PeerCredentials {
        self.peer
    }

    pub fn namespace(&self) -> &Namespace {
        &self.namespace
    }

    /// Record capacity that the connector requested, at least one.
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Sends Rejected with `reason`.
    pub fn reject(self, reason: AttachRejection) -> Result<(), HandshakeError> {
        send(&self.stream, &Reply::Rejected(reason), &[], self.deadline)
    }

    /// Sends Offer with the regions and the completion records of the
    /// attachment, then waits for the connector's Attached.
    ///
    /// `records` must have been created for this attachment, with a capacity
    /// no larger than the requested one. Each region's memfd must have the
    /// region's length, and region IDs must be distinct.
    ///
    /// After Offer is sent the connector holds the memfds even if this call
    /// fails; it has no buffer grants yet.
    #[spec(requires: [
        (1..=self.capacity).contains(&records.mapping().capacity()),
        regions.len() <= MAX_REGIONS,
        regions.iter().all(|(info, memfd)| info.length() == memfd.length()),
        distinct_ids(regions.iter().map(|(info, _)| *info)),
    ])]
    pub fn offer(
        self,
        records: &PeerRecords,
        regions: &[(IpcRegionInfo, &SealedMemfd)],
    ) -> Result<ClientAttachment, HandshakeError> {
        let mapping = records.mapping();
        let session = mapping.session();
        let offer = Offer {
            session: session.get(),
            capacity: mapping.capacity(),
            regions: regions.iter().map(|(info, _)| (*info).into()).collect(),
        };
        let [to_connector, to_peer] = mapping.eventfds();
        let fds: Vec<BorrowedFd<'_>> = regions
            .iter()
            .map(|(_, memfd)| memfd.as_fd())
            .chain([mapping.as_fd(), to_connector, to_peer])
            .collect();
        send(&self.stream, &Reply::Offer(offer), &fds, self.deadline)?;
        let (attached, fds) = receive::<Attached>(&self.stream, self.deadline)?;
        expect_fds(&fds, 0)?;
        let actual = IpcSessionId::new(attached.session);
        if actual != session {
            return Err(HandshakeError::SessionMismatch {
                expected: session,
                actual,
            });
        }
        Ok(ClientAttachment {
            stream: self.stream,
            peer: self.peer,
            peer_liveness: self.peer_liveness,
            namespace: self.namespace,
            session,
            capacity: mapping.capacity(),
        })
    }
}

fn distinct_ids(regions: impl Iterator<Item = IpcRegionInfo>) -> bool {
    let mut seen = HashSet::new();
    regions
        .into_iter()
        .all(|info| seen.insert(info.region_id()))
}

// Connector side.

/// Connector side of a completed handshake.
pub struct ConnectorAttachment {
    /// The connected socket, nonblocking, at a frame boundary.
    pub stream: UnixStream,
    pub session: IpcSessionId,
    /// Regions in the order of the Offer, each mapped.
    pub regions: Vec<MappedRegion>,
    /// The completion records. The mapping behind them, which the records'
    /// tokens share, keeps the liveness lock too.
    pub records: ConnectorRecords,
}

/// A region received in the Offer and its mapping. The region's memfd is
/// closed once mapped: the mapping keeps the memory.
#[derive(Debug)]
pub struct MappedRegion {
    info: IpcRegionInfo,
    mapping: SharedMapping,
    /// The connector's liveness lock, shared by every mapping of the
    /// attachment. Declared after `mapping`, so that it drops after the
    /// unmap: the lock ends only when the last mapping does.
    #[allow(dead_code, reason = "held for the lock, which dropping it releases")]
    liveness: Arc<LivenessLock>,
}

impl MappedRegion {
    pub fn info(&self) -> IpcRegionInfo {
        self.info
    }

    pub fn mapping(&self) -> &SharedMapping {
        &self.mapping
    }
}

/// Attaches to the NSClient on `stream` with `namespace`, asking for
/// `capacity` completion records.
///
/// Sends Hello with a new liveness lock, checks the Offer, its memfds and
/// eventfds, maps the regions and the completion records, and confirms with
/// Attached. Every mapping keeps the liveness lock, which ends when the last
/// of them, including the records' tokens, is gone. Fails, without
/// sending Attached, on a rejection or on any invalid part of the Offer, and
/// then closes `stream`.
///
/// # Safety
/// As [`CompletionMapping::map_received`]: every alias of the completion
/// memfd, here and in NSClient, must obey `docs/ipc-shared-completion.md`.
pub unsafe fn attach(
    stream: UnixStream,
    namespace: &Namespace,
    capacity: u32,
    deadline: Instant,
) -> Result<ConnectorAttachment, HandshakeError> {
    if capacity == 0 {
        return Err(HandshakeError::ZeroCapacity);
    }
    stream
        .set_nonblocking(true)
        .map_err(HandshakeError::Socket)?;
    let liveness = LivenessLock::new()?;
    let hello = Hello {
        namespace: namespace.as_bytes().to_vec(),
        capacity,
    };
    send(&stream, &hello, &[liveness.as_fd()], deadline)?;
    let (reply, fds) = receive::<Reply>(&stream, deadline)?;
    let offer = match reply {
        Reply::Offer(offer) => offer,
        Reply::Rejected(reason) => {
            expect_fds(&fds, 0)?;
            return Err(HandshakeError::Rejected(reason));
        }
    };
    if !(1..=capacity).contains(&offer.capacity) {
        return Err(HandshakeError::Capacity {
            requested: capacity,
            granted: offer.capacity,
        });
    }
    if offer.regions.len() > MAX_REGIONS {
        return Err(HandshakeError::TooManyRegions(offer.regions.len()));
    }
    let infos: Vec<IpcRegionInfo> = offer.regions.iter().map(IpcRegionInfo::from).collect();
    let mut seen = HashSet::new();
    if let Some(duplicate) = infos.iter().find(|info| !seen.insert(info.region_id())) {
        return Err(HandshakeError::DuplicateRegion(duplicate.region_id()));
    }
    expect_fds(&fds, infos.len() + 3)?;
    let mut fds = fds.into_iter();
    let memfds = infos
        .iter()
        .zip(fds.by_ref())
        .map(|(info, fd)| SealedMemfd::from_received(fd, info.length()))
        .collect::<Result<Vec<_>, _>>()?;
    let (Some(completion), Some(to_connector), Some(to_peer)) =
        (fds.next(), fds.next(), fds.next())
    else {
        unreachable!("descriptor count was checked");
    };
    distinct_files(
        memfds
            .iter()
            .map(SealedMemfd::as_fd)
            .chain([completion.as_fd()]),
    )?;
    let session = IpcSessionId::new(offer.session);
    // SAFETY: the caller accepts the completion contract. This memfd was just
    // received and is none of the region memfds, so this is its only
    // connector mapping.
    let records = unsafe {
        CompletionMapping::map_received(
            completion,
            [to_connector, to_peer],
            session,
            offer.capacity,
        )?
    };
    let liveness = Arc::new(liveness);
    let kept = records.mapping().keep_until_unmapped(liveness.clone());
    assert!(kept.is_ok(), "a mapping just made keeps nothing yet");
    let regions = infos
        .into_iter()
        .zip(memfds)
        .map(|(info, memfd)| {
            Ok(MappedRegion {
                info,
                mapping: memfd.map()?,
                liveness: Arc::clone(&liveness),
            })
        })
        .collect::<Result<Vec<_>, MemfdError>>()?;
    send(
        &stream,
        &Attached {
            session: session.get(),
        },
        &[],
        deadline,
    )?;
    Ok(ConnectorAttachment {
        stream,
        session,
        regions,
        records,
    })
}

/// Fails if two of `memfds`, in Offer order, are the same file.
fn distinct_files<'a>(memfds: impl Iterator<Item = BorrowedFd<'a>>) -> Result<(), HandshakeError> {
    let mut seen = HashMap::new();
    for (position, fd) in memfds.enumerate() {
        let stat = rustix::fs::fstat(fd).map_err(MemfdError::from)?;
        if let Some(first) = seen.insert((stat.st_dev, stat.st_ino), position) {
            return Err(HandshakeError::SharedMemfd {
                first,
                second: position,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    const SESSION: IpcSessionId = IpcSessionId::new(9);

    fn pair() -> (UnixStream, UnixStream) {
        let (a, b) = UnixStream::pair().unwrap();
        b.set_nonblocking(true).unwrap();
        (a, b)
    }

    fn soon() -> Instant {
        Instant::now() + Duration::from_secs(5)
    }

    fn limits() -> IdentifierLimits {
        IdentifierLimits::new(64, 8)
    }

    fn namespace() -> Namespace {
        Namespace::try_new(b"tenant", limits()).unwrap()
    }

    fn records(session: IpcSessionId, capacity: u32) -> PeerRecords {
        // SAFETY: no test writes through the received connector role.
        unsafe { CompletionMapping::create(session, capacity).unwrap() }
    }

    fn region(id: u64, kind: IpcRegionKind, length: u64) -> (IpcRegionInfo, SealedMemfd) {
        let info = IpcRegionInfo::new(RegionId::new(id), kind, length, PoolEpoch::INITIAL);
        (info, SealedMemfd::create(c"attach-test", length).unwrap())
    }

    fn payload<T: Serialize>(version: u16, message: &T) -> Vec<u8> {
        postcard::to_extend(message, postcard::to_allocvec(&version).unwrap()).unwrap()
    }

    fn reply(stream: &UnixStream) -> Reply {
        receive::<Reply>(stream, soon()).unwrap().0
    }

    fn hello(capacity: u32) -> Hello {
        Hello {
            namespace: b"tenant".to_vec(),
            capacity,
        }
    }

    fn offer(capacity: u32, regions: &[(IpcRegionInfo, SealedMemfd)]) -> Reply {
        Reply::Offer(Offer {
            session: SESSION.get(),
            capacity,
            regions: regions.iter().map(|(info, _)| (*info).into()).collect(),
        })
    }

    /// A liveness lock for the scripted side of a test, held for the whole
    /// test run.
    fn lock() -> BorrowedFd<'static> {
        static LOCK: std::sync::LazyLock<LivenessLock> =
            std::sync::LazyLock::new(|| LivenessLock::new().unwrap());
        LOCK.as_fd()
    }

    /// The fds of a well-formed Offer for `regions` and `records`.
    fn offer_fds<'a>(
        regions: &'a [(IpcRegionInfo, SealedMemfd)],
        records: &'a PeerRecords,
    ) -> Vec<BorrowedFd<'a>> {
        let [to_connector, to_peer] = records.mapping().eventfds();
        regions
            .iter()
            .map(|(_, memfd)| memfd.as_fd())
            .chain([records.mapping().as_fd(), to_connector, to_peer])
            .collect()
    }

    /// Runs `attach` against a scripted NSClient on the other end.
    fn attach_against(
        nsclient: impl FnOnce(&UnixStream) + Send,
    ) -> Result<ConnectorAttachment, HandshakeError> {
        let (connector, client) = pair();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let (_, fds): (Hello, _) = receive(&client, soon()).unwrap();
                assert_eq!(fds.len(), 1);
                nsclient(&client);
            });
            // SAFETY: the tests write no records through either role.
            unsafe { attach(connector, &namespace(), 4, soon()) }
        })
    }

    /// Runs `accept` against a connector that sends `hello` with `fds`.
    fn accept_hello(hello: &[u8], fds: &[BorrowedFd<'_>]) -> (HandshakeError, Reply) {
        let (connector, client) = pair();
        connector.set_nonblocking(true).unwrap();
        frame::send(&connector, hello, fds, soon()).unwrap();
        let error = accept(client, limits(), soon()).unwrap_err();
        (error, reply(&connector))
    }

    #[test]
    fn accept_rejects_another_protocol_version() {
        for version in [1, IPC_PROTOCOL_VERSION + 1] {
            let (error, reply) = accept_hello(&payload(version, &hello(4)), &[]);
            assert!(
                matches!(error, HandshakeError::VersionMismatch { peer, .. } if peer == version)
            );
            assert!(matches!(
                reply,
                Reply::Rejected(AttachRejection::ProtocolVersion)
            ));
        }
    }

    #[test]
    fn accept_rejects_a_malformed_hello() {
        let (error, reply) = accept_hello(&payload(IPC_PROTOCOL_VERSION, &1u8), &[]);
        assert!(matches!(error, HandshakeError::Decode(_)));
        assert!(matches!(reply, Reply::Rejected(AttachRejection::Malformed)));

        let mut trailing = payload(IPC_PROTOCOL_VERSION, &hello(4));
        trailing.push(0);
        let (error, reply) = accept_hello(&trailing, &[]);
        assert!(matches!(error, HandshakeError::TrailingBytes(1)));
        assert!(matches!(reply, Reply::Rejected(AttachRejection::Malformed)));
    }

    #[test]
    fn accept_rejects_an_oversized_hello() {
        let (error, reply) = accept_hello(&vec![0; MAX_MESSAGE as usize + 1], &[]);
        assert!(matches!(
            error,
            HandshakeError::Frame(FrameError::Length { .. })
        ));
        assert!(matches!(reply, Reply::Rejected(AttachRejection::Malformed)));
    }

    #[test]
    fn accept_rejects_a_hello_without_exactly_one_descriptor() {
        let hello = payload(IPC_PROTOCOL_VERSION, &hello(4));
        for fds in [&[][..], &[lock(), lock()][..]] {
            let (error, reply) = accept_hello(&hello, fds);
            assert!(matches!(
                error,
                HandshakeError::FdCount { expected: 1, actual } if actual == fds.len()
            ));
            assert!(matches!(reply, Reply::Rejected(AttachRejection::Malformed)));
        }
    }

    #[test]
    fn accept_rejects_a_hello_without_a_liveness_memfd() {
        let memfd = SealedMemfd::create(c"not-liveness", 4096).unwrap();
        let hello = payload(IPC_PROTOCOL_VERSION, &hello(4));
        let (error, reply) = accept_hello(&hello, &[memfd.as_fd()]);
        assert!(matches!(
            error,
            HandshakeError::Liveness(LivenessError::NotLivenessMemfd)
        ));
        assert!(matches!(reply, Reply::Rejected(AttachRejection::Liveness)));
    }

    #[test]
    fn accept_rejects_a_long_namespace_and_zero_capacity() {
        let long = Hello {
            namespace: vec![b'n'; 9],
            capacity: 4,
        };
        let (error, reply) = accept_hello(&payload(IPC_PROTOCOL_VERSION, &long), &[lock()]);
        assert!(matches!(error, HandshakeError::Namespace(too_long) if too_long.length() == 9));
        assert!(matches!(reply, Reply::Rejected(AttachRejection::Namespace)));

        let (error, reply) = accept_hello(&payload(IPC_PROTOCOL_VERSION, &hello(0)), &[lock()]);
        assert!(matches!(error, HandshakeError::ZeroCapacity));
        assert!(matches!(reply, Reply::Rejected(AttachRejection::Capacity)));
    }

    #[test]
    fn offer_fails_on_another_session_in_attached() {
        let (connector, client) = pair();
        connector.set_nonblocking(true).unwrap();
        send(&connector, &hello(4), &[lock()], soon()).unwrap();
        let request = accept(client, limits(), soon()).unwrap();
        let records = records(SESSION, 4);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let (_, fds): (Reply, _) = receive(&connector, soon()).unwrap();
                assert_eq!(fds.len(), 3);
                send(&connector, &Attached { session: 10 }, &[], soon()).unwrap();
            });
            assert!(matches!(
                request.offer(&records, &[]),
                Err(HandshakeError::SessionMismatch { actual, .. }) if actual.get() == 10
            ));
        });
    }

    #[test]
    #[should_panic(expected = "precondition failed")]
    fn offer_requires_a_capacity_within_the_request() {
        let (connector, client) = pair();
        connector.set_nonblocking(true).unwrap();
        send(&connector, &hello(4), &[lock()], soon()).unwrap();
        let request = accept(client, limits(), soon()).unwrap();
        let _ = request.offer(&records(SESSION, 5), &[]);
    }

    #[test]
    fn attach_reports_a_rejection() {
        let result = attach_against(|client| {
            send(
                client,
                &Reply::Rejected(AttachRejection::Refused),
                &[],
                soon(),
            )
            .unwrap();
        });
        assert!(matches!(
            result,
            Err(HandshakeError::Rejected(AttachRejection::Refused))
        ));
    }

    #[test]
    fn attach_rejects_another_protocol_version() {
        let result = attach_against(|client| {
            let reply = Reply::Rejected(AttachRejection::ProtocolVersion);
            let bytes = payload(IPC_PROTOCOL_VERSION + 1, &reply);
            frame::send(client, &bytes, &[], soon()).unwrap();
        });
        assert!(matches!(
            result,
            Err(HandshakeError::VersionMismatch { .. })
        ));
    }

    #[test]
    fn attach_rejects_a_capacity_above_the_request() {
        let records = records(SESSION, 5);
        let result = attach_against(|client| {
            send(client, &offer(5, &[]), &offer_fds(&[], &records), soon()).unwrap();
        });
        assert!(matches!(
            result,
            Err(HandshakeError::Capacity {
                requested: 4,
                granted: 5
            })
        ));
    }

    #[test]
    fn attach_rejects_a_repeated_region() {
        let records = records(SESSION, 4);
        let regions = [
            region(1, IpcRegionKind::Staging, 4096),
            region(1, IpcRegionKind::Local, 4096),
        ];
        let result = attach_against(|client| {
            let fds = offer_fds(&regions, &records);
            send(client, &offer(4, &regions), &fds, soon()).unwrap();
        });
        assert!(matches!(result, Err(HandshakeError::DuplicateRegion(id)) if id.get() == 1));
    }

    #[test]
    fn attach_rejects_a_memfd_offered_twice() {
        let records = records(SESSION, 4);
        // The completion memfd again as a region of its own length.
        let table = rustix::fs::fstat(records.mapping().as_fd())
            .unwrap()
            .st_size as u64;
        let regions = [region(1, IpcRegionKind::Staging, table)];
        let result = attach_against(|client| {
            let mut fds = offer_fds(&regions, &records);
            fds[0] = records.mapping().as_fd();
            send(client, &offer(4, &regions), &fds, soon()).unwrap();
        });
        assert!(matches!(
            result,
            Err(HandshakeError::SharedMemfd {
                first: 0,
                second: 1
            })
        ));

        // One memfd for two regions.
        let regions = [
            region(1, IpcRegionKind::Staging, 4096),
            region(2, IpcRegionKind::Local, 4096),
        ];
        let result = attach_against(|client| {
            let mut fds = offer_fds(&regions, &records);
            fds[1] = fds[0];
            send(client, &offer(4, &regions), &fds, soon()).unwrap();
        });
        assert!(matches!(
            result,
            Err(HandshakeError::SharedMemfd {
                first: 0,
                second: 1
            })
        ));
    }

    #[test]
    fn attach_rejects_a_missing_descriptor() {
        let records = records(SESSION, 4);
        let regions = [region(1, IpcRegionKind::Staging, 4096)];
        let result = attach_against(|client| {
            let fds = offer_fds(&regions, &records);
            send(client, &offer(4, &regions), &fds[1..], soon()).unwrap();
        });
        assert!(matches!(
            result,
            Err(HandshakeError::FdCount {
                expected: 4,
                actual: 3
            })
        ));
    }

    #[test]
    fn attach_rejects_a_region_memfd_of_another_length() {
        let records = records(SESSION, 4);
        let (_, memfd) = region(1, IpcRegionKind::Staging, 4096);
        let announced = region(1, IpcRegionKind::Staging, 8192);
        let result = attach_against(|client| {
            let mut fds = offer_fds(std::slice::from_ref(&announced), &records);
            fds[0] = memfd.as_fd();
            send(
                client,
                &offer(4, std::slice::from_ref(&announced)),
                &fds,
                soon(),
            )
            .unwrap();
        });
        assert!(matches!(
            result,
            Err(HandshakeError::Memfd(MemfdError::LengthMismatch {
                expected: 8192,
                actual: 4096
            }))
        ));
    }

    #[test]
    fn attach_rejects_an_unsealed_region_memfd() {
        let records = records(SESSION, 4);
        let unsealed =
            rustix::fs::memfd_create(c"unsealed", rustix::fs::MemfdFlags::CLOEXEC).unwrap();
        rustix::fs::ftruncate(&unsealed, 4096).unwrap();
        let info = IpcRegionInfo::new(
            RegionId::new(1),
            IpcRegionKind::Staging,
            4096,
            PoolEpoch::INITIAL,
        );
        let regions = [(info, SealedMemfd::unchecked(unsealed, 4096))];
        let result = attach_against(|client| {
            let fds = offer_fds(&regions, &records);
            send(client, &offer(4, &regions), &fds, soon()).unwrap();
        });
        assert!(matches!(
            result,
            Err(HandshakeError::Memfd(MemfdError::NotSealed(_)))
        ));
    }

    #[test]
    fn attach_rejects_completion_records_of_another_session() {
        let records = records(IpcSessionId::new(10), 4);
        let result = attach_against(|client| {
            send(client, &offer(4, &[]), &offer_fds(&[], &records), soon()).unwrap();
        });
        assert!(matches!(
            result,
            Err(HandshakeError::Completion(CompletionError::HeaderMismatch))
        ));
    }

    #[test]
    fn attach_leaves_the_next_frame_and_its_descriptors_in_the_socket() {
        let records = records(SESSION, 4);
        let extra = SealedMemfd::create(c"next-frame", 4096).unwrap();
        let attachment = attach_against(|client| {
            send(client, &offer(4, &[]), &offer_fds(&[], &records), soon()).unwrap();
            frame::send(client, b"next", &[extra.as_fd()], soon()).unwrap();
            let (attached, _): (Attached, _) = receive(client, soon()).unwrap();
            assert_eq!(attached.session, SESSION.get());
        })
        .unwrap();
        let (payload, fds) = frame::receive(&attachment.stream, 64, soon()).unwrap();
        assert_eq!((payload.as_slice(), fds.len()), (&b"next"[..], 1));
    }

    #[test]
    fn attach_gives_up_at_the_deadline() {
        let (connector, _client) = pair();
        let deadline = Instant::now() + Duration::from_millis(50);
        // SAFETY: nothing is received, so nothing is mapped.
        let result = unsafe { attach(connector, &namespace(), 4, deadline) };
        assert!(matches!(
            result,
            Err(HandshakeError::Frame(FrameError::Deadline))
        ));
    }
}
