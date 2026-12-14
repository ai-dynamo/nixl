// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Length-delimited frames on a nonblocking Unix stream socket.
//!
//! A frame is a 4-byte little-endian payload length followed by the payload.
//! File descriptors travel in `SCM_RIGHTS` on the frame's first byte. The
//! receiver reads exactly one frame, so the socket stays at a frame boundary
//! and the next frame keeps its descriptors.
//!
//! [`FrameReader`] and [`FrameWriter`] move one frame across as many calls as
//! the socket needs and return when the socket would block, so an event loop
//! can drive them from its own `poll` over many descriptors.
//! [`StreamReader`] reads ahead instead, many frames per `recvmsg`, from a
//! socket on which no frame carries descriptors. [`send`] and
//! [`receive`] drive them to completion, waiting for the socket with `poll`
//! until a deadline; the handshake uses them.
//!
//! Any error can leave the socket inside a frame, so the caller closes it.

use std::io::{IoSlice, IoSliceMut};
use std::mem::MaybeUninit;
use std::os::fd::{BorrowedFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

use rustix::event::{PollFd, PollFlags, Timespec};
use rustix::io::Errno;
use rustix::net::{
    RecvAncillaryBuffer, RecvAncillaryMessage, RecvFlags, ReturnFlags, SendAncillaryBuffer,
    SendAncillaryMessage, SendFlags,
};

const LENGTH_PREFIX: usize = 4;

/// Most descriptors that one `sendmsg` can carry on Linux (`SCM_MAX_FD`).
pub(crate) const MAX_FDS: usize = 253;

#[derive(Debug, thiserror::Error)]
pub enum FrameError {
    #[error("peer closed the connection")]
    Closed,
    #[error("deadline passed")]
    Deadline,
    #[error("frame length {length} is outside 1..={maximum}")]
    Length { length: u32, maximum: u32 },
    #[error("file descriptors arrived after the read of a frame's first byte")]
    LateDescriptors,
    #[error("ancillary data was truncated")]
    ControlTruncated,
    #[error("descriptors arrived on a socket whose frames carry none")]
    Descriptors,
    #[error("socket I/O failed: {0}")]
    Io(Errno),
}

impl From<Errno> for FrameError {
    fn from(errno: Errno) -> Self {
        match errno {
            Errno::PIPE | Errno::CONNRESET => Self::Closed,
            other => Self::Io(other),
        }
    }
}

/// Sends frames on a nonblocking socket, one at a time, each across as many
/// calls as the socket needs.
///
/// The writer keeps only its progress through the current frame; the caller
/// keeps the frame and passes it on every call, so a queue can own its frames.
pub(crate) struct FrameWriter {
    space: Vec<MaybeUninit<u8>>,
    /// Bytes of the current frame sent so far, prefix included.
    sent: usize,
}

impl FrameWriter {
    pub(crate) fn new() -> Self {
        Self {
            space: vec![MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(MAX_FDS))],
            sent: 0,
        }
    }

    /// Sends as much of the frame `payload`, with `fds` on its first byte, as
    /// the socket takes now. Returns whether the whole frame is sent; the
    /// writer is then ready for the next frame. If not, call again with the
    /// same `payload` and `fds` once the socket is writable.
    ///
    /// `payload` must be nonempty and at most `u32::MAX` bytes, and `fds` at
    /// most [`MAX_FDS`] long.
    pub(crate) fn write(
        &mut self,
        stream: &UnixStream,
        payload: &[u8],
        fds: &[BorrowedFd<'_>],
    ) -> Result<bool, FrameError> {
        assert!(!payload.is_empty() && fds.len() <= MAX_FDS);
        let prefix = u32::try_from(payload.len())
            .expect("frame payload fits u32")
            .to_le_bytes();
        let total = LENGTH_PREFIX + payload.len();
        while self.sent < total {
            let mut control = SendAncillaryBuffer::new(&mut self.space);
            // Until the first byte is out, every attempt carries the descriptors.
            if self.sent == 0 && !fds.is_empty() {
                let pushed = control.push(SendAncillaryMessage::ScmRights(fds));
                assert!(pushed, "control space fits the descriptors");
            }
            let iov = if self.sent < LENGTH_PREFIX {
                [IoSlice::new(&prefix[self.sent..]), IoSlice::new(payload)]
            } else {
                [
                    IoSlice::new(&[]),
                    IoSlice::new(&payload[self.sent - LENGTH_PREFIX..]),
                ]
            };
            match rustix::net::sendmsg(stream, &iov, &mut control, SendFlags::NOSIGNAL) {
                Ok(n) => self.sent += n,
                Err(Errno::AGAIN) => return Ok(false),
                Err(Errno::INTR) => {}
                Err(errno) => return Err(errno.into()),
            }
        }
        self.sent = 0;
        Ok(true)
    }
}

/// A received frame: its payload and the descriptors that arrived with its
/// first byte, which are close-on-exec.
pub(crate) type Frame = (Vec<u8>, Vec<OwnedFd>);

/// Receives frames from a nonblocking socket, one at a time, each across as
/// many calls as the socket needs.
///
/// The reader never reads past the end of the current frame, so the next
/// frame's bytes and descriptors stay in the socket.
///
/// The kernel does not say which byte descriptors were sent on: one `recvmsg`
/// returns the bytes of earlier sends without descriptors together with the
/// descriptors of the next send. Descriptors are therefore accepted only in
/// the `recvmsg` that returns the frame's first byte.
pub(crate) struct FrameReader {
    maximum: u32,
    space: Vec<MaybeUninit<u8>>,
    prefix: [u8; LENGTH_PREFIX],
    payload: Vec<u8>,
    /// Bytes of the current frame read so far, prefix included.
    filled: usize,
    fds: Vec<OwnedFd>,
}

impl FrameReader {
    /// A reader of frames of at most `maximum` payload bytes.
    pub(crate) fn new(maximum: u32) -> Self {
        Self {
            maximum,
            space: vec![MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(MAX_FDS))],
            prefix: [0; LENGTH_PREFIX],
            payload: Vec::new(),
            filled: 0,
            fds: Vec::new(),
        }
    }

    /// Whether no byte of a frame has been read: the socket is between frames.
    pub(crate) fn at_boundary(&self) -> bool {
        self.filled == 0
    }

    /// Reads what the socket holds of the current frame. Returns the frame
    /// once it is complete, or `None` when the socket has no more bytes now;
    /// then call again once the socket is readable.
    pub(crate) fn read(&mut self, stream: &UnixStream) -> Result<Option<Frame>, FrameError> {
        loop {
            let buf = if self.filled < LENGTH_PREFIX {
                &mut self.prefix[self.filled..]
            } else {
                &mut self.payload[self.filled - LENGTH_PREFIX..]
            };
            let mut control = RecvAncillaryBuffer::new(&mut self.space);
            let result = rustix::net::recvmsg(
                stream,
                &mut [IoSliceMut::new(buf)],
                &mut control,
                RecvFlags::CMSG_CLOEXEC,
            );
            let message = match result {
                Ok(message) => message,
                Err(Errno::AGAIN) => return Ok(None),
                Err(Errno::INTR) => continue,
                Err(errno) => return Err(errno.into()),
            };
            // Take ownership first, so that every error below closes them.
            let mut received = Vec::new();
            for ancillary in control.drain() {
                if let RecvAncillaryMessage::ScmRights(rights) = ancillary {
                    received.extend(rights);
                }
            }
            if message.flags.contains(ReturnFlags::CTRUNC) {
                return Err(FrameError::ControlTruncated);
            }
            if message.bytes == 0 {
                return Err(FrameError::Closed);
            }
            if !received.is_empty() && self.filled != 0 {
                return Err(FrameError::LateDescriptors);
            }
            self.fds.extend(received);
            self.filled += message.bytes;
            if self.filled == LENGTH_PREFIX {
                let length = u32::from_le_bytes(self.prefix);
                if length == 0 || length > self.maximum {
                    return Err(FrameError::Length {
                        length,
                        maximum: self.maximum,
                    });
                }
                self.payload = vec![0; length as usize];
            } else if self.filled == LENGTH_PREFIX + self.payload.len() {
                self.filled = 0;
                let frame = (
                    std::mem::take(&mut self.payload),
                    std::mem::take(&mut self.fds),
                );
                return Ok(Some(frame));
            }
        }
    }
}

/// Receives frames from a nonblocking socket on which no frame carries
/// descriptors, reading as many bytes per `recvmsg` as its buffer holds.
///
/// The buffer holds one largest frame and is reused for every frame. Any
/// descriptor, or truncated ancillary data, is an error: with reads past a
/// frame boundary, a descriptor could not be told apart from the frame it
/// was sent with.
pub(crate) struct StreamReader {
    maximum: u32,
    buffer: Box<[u8]>,
    /// Start of the bytes not yet returned as frames.
    start: usize,
    /// End of the bytes read.
    end: usize,
    space: Vec<MaybeUninit<u8>>,
}

/// What [`StreamReader::fill`] read.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Filled {
    /// Some bytes; look for frames again.
    Bytes,
    /// The socket holds no bytes now.
    WouldBlock,
    /// The peer closed the socket.
    Closed,
}

impl StreamReader {
    /// A reader of frames of at most `maximum` payload bytes.
    pub(crate) fn new(maximum: u32) -> Self {
        Self {
            maximum,
            buffer: vec![0; LENGTH_PREFIX + maximum as usize].into_boxed_slice(),
            start: 0,
            end: 0,
            // Room for one descriptor, so that a descriptor shows up as one
            // rather than only as truncation.
            space: vec![MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(1))],
        }
    }

    /// Whether every byte read has been returned in a frame: the socket is
    /// between frames.
    pub(crate) fn at_boundary(&self) -> bool {
        self.start == self.end
    }

    /// The payload of the next frame in the buffer, or `None` if the buffer
    /// holds no whole frame; then [`fill`](Self::fill) it.
    pub(crate) fn frame(&mut self) -> Result<Option<&[u8]>, FrameError> {
        let held = &self.buffer[self.start..self.end];
        let Some(prefix) = held.first_chunk::<LENGTH_PREFIX>() else {
            return Ok(None);
        };
        let length = u32::from_le_bytes(*prefix);
        if length == 0 || length > self.maximum {
            return Err(FrameError::Length {
                length,
                maximum: self.maximum,
            });
        }
        let total = LENGTH_PREFIX + length as usize;
        if held.len() < total {
            return Ok(None);
        }
        let payload = self.start + LENGTH_PREFIX..self.start + total;
        self.start += total;
        Ok(Some(&self.buffer[payload]))
    }

    /// Reads what the socket holds, up to the free space of the buffer. Call
    /// it only after [`frame`](Self::frame) returned `None`.
    pub(crate) fn fill(&mut self, stream: &UnixStream) -> Result<Filled, FrameError> {
        // Move the partial frame, if any, to the front, so that the read has
        // all the rest of the buffer.
        self.buffer.copy_within(self.start..self.end, 0);
        self.end -= self.start;
        self.start = 0;
        // The buffer holds less than one frame, which fits it whole.
        debug_assert!(self.end < self.buffer.len());
        loop {
            let mut control = RecvAncillaryBuffer::new(&mut self.space);
            let result = rustix::net::recvmsg(
                stream,
                &mut [IoSliceMut::new(&mut self.buffer[self.end..])],
                &mut control,
                RecvFlags::CMSG_CLOEXEC,
            );
            let message = match result {
                Ok(message) => message,
                Err(Errno::AGAIN) => return Ok(Filled::WouldBlock),
                // Retrying is safe: the socket is nonblocking.
                Err(Errno::INTR) => continue,
                Err(errno) => return Err(errno.into()),
            };
            // Owning the descriptors closes them on return.
            let received: Vec<OwnedFd> = control
                .drain()
                .filter_map(|ancillary| match ancillary {
                    RecvAncillaryMessage::ScmRights(rights) => Some(rights),
                    _ => None,
                })
                .flatten()
                .collect();
            if !received.is_empty() || message.flags.contains(ReturnFlags::CTRUNC) {
                return Err(FrameError::Descriptors);
            }
            if message.bytes == 0 {
                return Ok(Filled::Closed);
            }
            self.end += message.bytes;
            return Ok(Filled::Bytes);
        }
    }
}

/// Sends `payload` as one frame with `fds` on its first byte, waiting for the
/// socket until `deadline`. Fails without sending if `deadline` has passed.
/// See [`FrameWriter::write`] for the limits.
pub(crate) fn send(
    stream: &UnixStream,
    payload: &[u8],
    fds: &[BorrowedFd<'_>],
    deadline: Instant,
) -> Result<(), FrameError> {
    let mut writer = FrameWriter::new();
    before(deadline)?;
    while !writer.write(stream, payload, fds)? {
        wait(stream, PollFlags::OUT, deadline)?;
    }
    Ok(())
}

/// Receives one frame of at most `maximum` payload bytes, waiting for the
/// socket until `deadline`. Fails without reading if `deadline` has passed.
/// See [`FrameReader`] for the descriptor rule.
pub(crate) fn receive(
    stream: &UnixStream,
    maximum: u32,
    deadline: Instant,
) -> Result<Frame, FrameError> {
    let mut reader = FrameReader::new(maximum);
    before(deadline)?;
    loop {
        if let Some(frame) = reader.read(stream)? {
            return Ok(frame);
        }
        wait(stream, PollFlags::IN, deadline)?;
    }
}

/// The time left before `deadline`, or [`FrameError::Deadline`] if none.
fn before(deadline: Instant) -> Result<Duration, FrameError> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|remaining| !remaining.is_zero())
        .ok_or(FrameError::Deadline)
}

/// Waits until `stream` is ready for `flags`, or fails at `deadline`.
fn wait(stream: &UnixStream, flags: PollFlags, deadline: Instant) -> Result<(), FrameError> {
    loop {
        let remaining = before(deadline)?;
        let timeout = Timespec::try_from(remaining).map_err(|_| FrameError::Deadline)?;
        let mut fds = [PollFd::new(stream, flags)];
        match rustix::event::poll(&mut fds, Some(&timeout)) {
            // Readiness includes hangup and error; the next call reports them.
            Ok(ready) if ready > 0 => return Ok(()),
            // Retrying is safe: the socket is nonblocking, and every wait is
            // bounded by `deadline`, which the next iteration checks first.
            Ok(_) | Err(Errno::INTR) => {}
            Err(errno) => return Err(errno.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::os::fd::AsFd;

    use super::*;

    fn pair() -> (UnixStream, UnixStream) {
        let (a, b) = UnixStream::pair().unwrap();
        a.set_nonblocking(true).unwrap();
        b.set_nonblocking(true).unwrap();
        (a, b)
    }

    fn soon() -> Instant {
        Instant::now() + Duration::from_secs(5)
    }

    fn eventfd() -> OwnedFd {
        rustix::event::eventfd(0, rustix::event::EventfdFlags::CLOEXEC).unwrap()
    }

    #[test]
    fn frames_keep_their_descriptors_apart() {
        let (a, b) = pair();
        let (one, two) = (eventfd(), eventfd());
        send(&a, b"first", &[one.as_fd()], soon()).unwrap();
        send(&a, b"second", &[two.as_fd(), one.as_fd()], soon()).unwrap();
        let (payload, fds) = receive(&b, 64, soon()).unwrap();
        assert_eq!((payload.as_slice(), fds.len()), (&b"first"[..], 1));
        let (payload, fds) = receive(&b, 64, soon()).unwrap();
        assert_eq!((payload.as_slice(), fds.len()), (&b"second"[..], 2));
        for fd in &fds {
            let flags = rustix::io::fcntl_getfd(fd).unwrap();
            assert!(flags.contains(rustix::io::FdFlags::CLOEXEC));
        }
    }

    #[test]
    fn rejects_descriptors_after_the_first_byte() {
        let (mut a, b) = pair();
        a.write_all(&5u32.to_le_bytes()).unwrap();
        let fd = eventfd();
        let fds = [fd.as_fd()];
        let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(1))];
        let mut control = SendAncillaryBuffer::new(&mut space);
        assert!(control.push(SendAncillaryMessage::ScmRights(&fds)));
        rustix::net::sendmsg(
            &a,
            &[IoSlice::new(b"hello")],
            &mut control,
            SendFlags::empty(),
        )
        .unwrap();
        assert!(matches!(
            receive(&b, 64, soon()),
            Err(FrameError::LateDescriptors)
        ));
    }

    #[test]
    fn accepts_descriptors_in_the_read_of_the_first_byte() {
        // The descriptor rides on the second send, but one recvmsg returns
        // the first byte together with it.
        let (mut a, b) = pair();
        let prefix = 5u32.to_le_bytes();
        a.write_all(&prefix[..1]).unwrap();
        let fd = eventfd();
        let fds = [fd.as_fd()];
        let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(1))];
        let mut control = SendAncillaryBuffer::new(&mut space);
        assert!(control.push(SendAncillaryMessage::ScmRights(&fds)));
        let rest = [IoSlice::new(&prefix[1..]), IoSlice::new(b"hello")];
        rustix::net::sendmsg(&a, &rest, &mut control, SendFlags::empty()).unwrap();
        let (payload, fds) = receive(&b, 64, soon()).unwrap();
        assert_eq!((payload.as_slice(), fds.len()), (&b"hello"[..], 1));
    }

    #[test]
    fn rejects_empty_and_oversized_frames() {
        let (mut a, b) = pair();
        a.write_all(&0u32.to_le_bytes()).unwrap();
        assert!(matches!(
            receive(&b, 64, soon()),
            Err(FrameError::Length { length: 0, .. })
        ));
        let (mut a, b) = pair();
        a.write_all(&65u32.to_le_bytes()).unwrap();
        assert!(matches!(
            receive(&b, 64, soon()),
            Err(FrameError::Length {
                length: 65,
                maximum: 64
            })
        ));
    }

    #[test]
    fn reports_a_peer_that_closes_inside_a_frame() {
        let (mut a, b) = pair();
        a.write_all(&8u32.to_le_bytes()).unwrap();
        a.write_all(b"abc").unwrap();
        drop(a);
        assert!(matches!(receive(&b, 64, soon()), Err(FrameError::Closed)));
    }

    #[test]
    fn a_frame_stays_readable_after_the_sender_closes_with_unread_data() {
        let (a, b) = pair();
        send(&a, b"unread", &[], soon()).unwrap();
        send(&b, b"reply", &[], soon()).unwrap();
        drop(b);
        let (payload, _) = receive(&a, 64, soon()).unwrap();
        assert_eq!(payload, b"reply");
        assert!(matches!(receive(&a, 64, soon()), Err(FrameError::Closed)));
    }

    #[test]
    fn a_passed_deadline_fails_even_on_a_ready_socket() {
        let (a, b) = pair();
        send(&a, b"ready", &[], soon()).unwrap();
        let passed = Instant::now();
        assert!(matches!(
            send(&a, b"late", &[], passed),
            Err(FrameError::Deadline)
        ));
        assert!(matches!(receive(&b, 64, passed), Err(FrameError::Deadline)));
        // Neither call touched the socket: the first frame is still there,
        // and nothing follows it.
        let (payload, _) = receive(&b, 64, soon()).unwrap();
        assert_eq!(payload, b"ready");
        assert!(FrameReader::new(64).read(&b).unwrap().is_none());
    }

    #[test]
    fn gives_up_at_the_deadline() {
        let (_a, b) = pair();
        let deadline = Instant::now() + Duration::from_millis(50);
        assert!(matches!(
            receive(&b, 64, deadline),
            Err(FrameError::Deadline)
        ));
    }

    /// Sends `bytes` in one `sendmsg`, with `fds` on them.
    fn send_raw(stream: &UnixStream, bytes: &[u8], fds: &[BorrowedFd<'_>]) {
        let mut space = vec![MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(fds.len()))];
        let mut control = SendAncillaryBuffer::new(&mut space);
        if !fds.is_empty() {
            assert!(control.push(SendAncillaryMessage::ScmRights(fds)));
        }
        let sent = rustix::net::sendmsg(
            stream,
            &[IoSlice::new(bytes)],
            &mut control,
            SendFlags::empty(),
        )
        .unwrap();
        assert_eq!(sent, bytes.len());
    }

    #[test]
    fn a_reader_resumes_a_frame_across_calls() {
        let (a, b) = pair();
        let mut reader = FrameReader::new(64);
        assert!(reader.read(&b).unwrap().is_none());
        let prefix = 5u32.to_le_bytes();
        let fd = eventfd();
        send_raw(&a, &prefix[..2], &[fd.as_fd()]);
        assert!(reader.read(&b).unwrap().is_none());
        send_raw(&a, &[&prefix[2..], b"hel"].concat(), &[]);
        assert!(reader.read(&b).unwrap().is_none());
        send_raw(&a, b"lo", &[]);
        send(&a, b"next", &[fd.as_fd(), fd.as_fd()], soon()).unwrap();
        let (payload, fds) = reader.read(&b).unwrap().unwrap();
        assert_eq!((payload.as_slice(), fds.len()), (&b"hello"[..], 1));
        let (payload, fds) = reader.read(&b).unwrap().unwrap();
        assert_eq!((payload.as_slice(), fds.len()), (&b"next"[..], 2));
        assert!(reader.read(&b).unwrap().is_none());
    }

    #[test]
    fn a_writer_resumes_when_the_socket_drains() {
        // One thread drives both ends, as an event loop would, without waiting.
        let (a, b) = pair();
        let payload = vec![7; 4 << 20];
        let fd = eventfd();
        let fds = [fd.as_fd()];
        let mut writer = FrameWriter::new();
        let mut reader = FrameReader::new(8 << 20);
        assert!(
            !writer.write(&a, &payload, &fds).unwrap(),
            "the socket buffer is smaller"
        );
        let (mut sent, mut frame) = (false, None);
        while frame.is_none() {
            sent = sent || writer.write(&a, &payload, &fds).unwrap();
            frame = reader.read(&b).unwrap();
        }
        let (received, fds) = frame.unwrap();
        assert!(sent);
        assert_eq!((received.len(), fds.len()), (payload.len(), 1));
        assert!(received.iter().all(|&byte| byte == 7));
    }

    #[test]
    fn one_writer_sends_successive_frames() {
        let (a, b) = pair();
        let mut writer = FrameWriter::new();
        assert!(writer.write(&a, b"one", &[]).unwrap());
        assert!(writer.write(&a, b"two", &[]).unwrap());
        assert_eq!(receive(&b, 64, soon()).unwrap().0, b"one");
        assert_eq!(receive(&b, 64, soon()).unwrap().0, b"two");
    }

    #[test]
    fn the_reader_is_at_a_boundary_only_between_frames() {
        let (a, b) = pair();
        let mut reader = FrameReader::new(64);
        assert!(reader.at_boundary());
        send_raw(&a, &5u32.to_le_bytes(), &[]);
        send_raw(&a, b"ab", &[]);
        assert!(reader.read(&b).unwrap().is_none());
        assert!(!reader.at_boundary());
        send_raw(&a, b"cde", &[]);
        assert_eq!(reader.read(&b).unwrap().unwrap().0, b"abcde");
        assert!(reader.at_boundary());
    }

    #[test]
    fn sends_a_frame_larger_than_the_socket_buffer() {
        let (a, b) = pair();
        let payload = vec![7; 4 << 20];
        let fd = eventfd();
        std::thread::scope(|scope| {
            scope.spawn(|| send(&a, &payload, &[fd.as_fd()], soon()).unwrap());
            let (received, fds) = receive(&b, 8 << 20, soon()).unwrap();
            assert_eq!((received.len(), fds.len()), (payload.len(), 1));
            assert!(received.iter().all(|&byte| byte == 7));
        });
    }

    fn frame_bytes(payload: &[u8]) -> Vec<u8> {
        let mut bytes = (payload.len() as u32).to_le_bytes().to_vec();
        bytes.extend_from_slice(payload);
        bytes
    }

    #[test]
    fn stream_reader_takes_many_frames_from_one_read() {
        let (mut a, b) = pair();
        for n in 1..=3u8 {
            a.write_all(&frame_bytes(&[n; 5])).unwrap();
        }
        let mut reader = StreamReader::new(64);
        assert_eq!(reader.fill(&b).unwrap(), Filled::Bytes);
        for n in 1..=3u8 {
            assert_eq!(reader.frame().unwrap(), Some(&[n; 5][..]));
        }
        assert_eq!(reader.frame().unwrap(), None);
        assert!(reader.at_boundary());
        assert_eq!(reader.fill(&b).unwrap(), Filled::WouldBlock);
    }

    #[test]
    fn stream_reader_carries_a_partial_frame_to_the_next_read() {
        // A buffer of 20 bytes, frames of 14: each read ends inside a frame.
        let (mut a, b) = pair();
        let payloads: Vec<[u8; 10]> = (0..5u8).map(|n| [n; 10]).collect();
        for payload in &payloads {
            a.write_all(&frame_bytes(payload)).unwrap();
        }
        drop(a);
        let mut reader = StreamReader::new(16);
        let mut got = Vec::new();
        loop {
            while let Some(payload) = reader.frame().unwrap() {
                got.push(payload.to_vec());
            }
            if reader.fill(&b).unwrap() == Filled::Closed {
                break;
            }
        }
        assert!(reader.at_boundary());
        assert_eq!(got, payloads.iter().map(|p| p.to_vec()).collect::<Vec<_>>());
    }

    #[test]
    fn stream_reader_rejects_descriptors_and_bad_lengths() {
        let fd = rustix::event::eventfd(0, rustix::event::EventfdFlags::CLOEXEC).unwrap();
        for count in [1, 2] {
            let (a, b) = pair();
            let fds = vec![fd.as_fd(); count];
            send(&a, &[1], &fds, Instant::now() + Duration::from_secs(5)).unwrap();
            assert!(matches!(
                StreamReader::new(64).fill(&b),
                Err(FrameError::Descriptors)
            ));
        }

        let (mut a, b) = pair();
        a.write_all(&0u32.to_le_bytes()).unwrap();
        let mut reader = StreamReader::new(64);
        assert_eq!(reader.fill(&b).unwrap(), Filled::Bytes);
        assert!(matches!(
            reader.frame(),
            Err(FrameError::Length { length: 0, .. })
        ));

        let (mut a, b) = pair();
        a.write_all(&65u32.to_le_bytes()).unwrap();
        let mut reader = StreamReader::new(64);
        assert_eq!(reader.fill(&b).unwrap(), Filled::Bytes);
        assert!(matches!(
            reader.frame(),
            Err(FrameError::Length {
                length: 65,
                maximum: 64
            })
        ));
    }
}
