// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::io;
use std::time::Duration;

use nixl_store_types::manager_rpc::wire;
use socket2::{SockRef, TcpKeepalive};
use tokio::net::TcpStream;

use crate::{ConfigError, FrameError, FrameReader, OutgoingFrame, ReadProgress, validate_nonzero};

/// TCP keepalive settings. Durations must be whole seconds.
#[derive(Clone, Debug)]
pub struct TcpKeepaliveConfig {
    pub idle: Duration,
    pub interval: Duration,
    pub retries: u32,
}

/// Socket options common to connected and accepted RPC sockets.
#[derive(Clone, Debug)]
pub struct TcpOptions {
    pub tcp_nodelay: bool,
    /// None disables TCP keepalive.
    pub tcp_keepalive: Option<TcpKeepaliveConfig>,
    /// Requested OS buffer sizes; the OS may adjust the actual sizes.
    pub send_buffer_bytes: Option<usize>,
    pub recv_buffer_bytes: Option<usize>,
}

impl Default for TcpOptions {
    fn default() -> Self {
        Self {
            tcp_nodelay: true,
            tcp_keepalive: None,
            send_buffer_bytes: None,
            recv_buffer_bytes: None,
        }
    }
}

impl TcpOptions {
    pub fn validate(&self) -> Result<(), ConfigError> {
        for (field, value) in [
            ("send_buffer_bytes", self.send_buffer_bytes),
            ("recv_buffer_bytes", self.recv_buffer_bytes),
        ] {
            if let Some(value) = value {
                validate_nonzero(field, value)?;
                if u32::try_from(value).is_err() {
                    return Err(ConfigError::SocketBufferOutOfRange { field });
                }
            }
        }
        if let Some(keepalive) = &self.tcp_keepalive {
            for (field, value) in [
                ("tcp_keepalive.idle", keepalive.idle),
                ("tcp_keepalive.interval", keepalive.interval),
            ] {
                if value.as_secs() == 0
                    || value.subsec_nanos() != 0
                    || value.as_secs() > u64::from(u32::MAX)
                {
                    return Err(ConfigError::InvalidKeepaliveDuration { field });
                }
            }
            if keepalive.retries == 0 {
                return Err(ConfigError::Zero {
                    field: "tcp_keepalive.retries",
                });
            }
        }
        Ok(())
    }

    /// Apply before connect on the NSClient, or to the accepted Manager socket.
    pub fn apply_buffers(&self, socket: &SockRef<'_>) -> io::Result<()> {
        if let Some(size) = self.send_buffer_bytes {
            socket.set_send_buffer_size(size)?;
        }
        if let Some(size) = self.recv_buffer_bytes {
            socket.set_recv_buffer_size(size)?;
        }
        Ok(())
    }

    /// Apply options that do not need to precede connection establishment.
    pub fn apply_stream_options(&self, stream: &TcpStream) -> io::Result<()> {
        stream.set_nodelay(self.tcp_nodelay)?;
        let socket = SockRef::from(stream);
        if let Some(keepalive) = &self.tcp_keepalive {
            socket.set_tcp_keepalive(
                &TcpKeepalive::new()
                    .with_time(keepalive.idle)
                    .with_interval(keepalive.interval)
                    .with_retries(keepalive.retries),
            )?;
        } else {
            socket.set_keepalive(false)?;
        }
        Ok(())
    }
}

/// Read one frame. Keep the reader across calls and cancelled waits so partial
/// input remains available. EOF between frames returns FrameError::Closed.
pub async fn receive_frame(
    stream: &TcpStream,
    reader: &mut FrameReader,
) -> Result<wire::Message, FrameError> {
    loop {
        match reader.read_with(|bytes| stream.try_read(bytes))? {
            ReadProgress::Message(message) => return Ok(message),
            ReadProgress::WouldBlock => stream.readable().await?,
            ReadProgress::Closed => return Err(FrameError::Closed),
        }
    }
}

/// Finish a frame. Retain it across cancelled waits to preserve its write offset.
pub async fn send_frame(stream: &TcpStream, frame: &mut OutgoingFrame) -> Result<(), FrameError> {
    while !frame.is_complete() {
        stream.writable().await?;
        frame.write_with(|bytes| stream.try_write(bytes))?;
    }
    Ok(())
}
