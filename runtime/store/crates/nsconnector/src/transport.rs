// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::Options;
use nixl_store_ipc::{
    attach::{self, HandshakeError, MappedRegion},
    completion::ConnectorRecords,
    session::ConnectorChannel,
};
use rustix::net::{AddressFamily, SocketAddrUnix, SocketFlags, SocketType};
use std::{
    io,
    os::unix::net::UnixStream,
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Debug, thiserror::Error)]
pub enum ConnectError {
    #[error("invalid connector options")]
    InvalidOptions,
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Handshake(#[from] HandshakeError),
}
/// The only current transport: fixed mappings and the production IPC roles.
pub(crate) struct Transport {
    pub channel: ConnectorChannel,
    pub records: ConnectorRecords,
    pub regions: Vec<Arc<MappedRegion>>,
}
impl Transport {
    pub fn connect(options: &Options) -> Result<Self, ConnectError> {
        if !options.valid() {
            return Err(ConnectError::InvalidOptions);
        }
        let deadline = Instant::now() + options.connect_timeout;
        let address = SocketAddrUnix::new(&options.socket).map_err(io::Error::from)?;
        let fd = rustix::net::socket_with(
            AddressFamily::UNIX,
            SocketType::STREAM,
            SocketFlags::NONBLOCK | SocketFlags::CLOEXEC,
            None,
        )
        .map_err(io::Error::from)?;
        loop {
            match rustix::net::connect(&fd, &address) {
                Ok(()) => break,
                Err(rustix::io::Errno::AGAIN | rustix::io::Errno::INTR) => {
                    let left = deadline.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        return Err(io::Error::from(io::ErrorKind::TimedOut).into());
                    }
                    // A full Unix listen backlog reports EAGAIN, not an in-progress connect.
                    std::thread::sleep(left.min(Duration::from_millis(1)));
                }
                Err(error) => return Err(io::Error::from(error).into()),
            }
        }
        let stream = UnixStream::from(fd);
        // SAFETY: one serialized coordinator owns this role and its tokens;
        // peer publications are checked by IPC. No raw record accesses here.
        let attached = unsafe {
            attach::attach(
                stream,
                &options.namespace,
                options.record_capacity,
                deadline,
            )
        }?;
        Ok(Self {
            channel: ConnectorChannel::new(attached.stream)?,
            records: attached.records,
            regions: attached.regions.into_iter().map(Arc::new).collect(),
        })
    }
}
