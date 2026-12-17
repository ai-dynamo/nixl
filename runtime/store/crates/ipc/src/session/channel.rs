// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A session's socket, driven by the caller's event loop.

use std::collections::VecDeque;
use std::io;
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;

use super::{MAX_PAYLOAD, MessageFault, SessionMessage, payload_length};
use crate::frame::{Filled, FrameError, FrameReader, FrameWriter, StreamReader};

/// One end of a session's connected socket after the handshake. The owner of
/// the channel sends `Out` messages to the peer at the other end and receives
/// `In` messages from it.
///
/// Both ends use this type, with the message types swapped: NSClient owns a
/// [`NsClientChannel`](super::NsClientChannel) and the connector a
/// [`ConnectorChannel`](super::ConnectorChannel). In this version only the
/// connector sends messages, but the channel carries them both ways, so that
/// NSClient messages need no other channel.
///
/// The channel never waits. [`send`](Self::send) only queues; [`flush`]
/// and [`read`] do as much I/O as the socket allows now and return. The
/// caller waits for the socket itself, through [`AsFd`], from a `poll` loop
/// or an async runtime: readable for `read`, and writable for `flush` while
/// [`wants_write`](Self::wants_write).
///
/// A queued message is sent only once [`flush`] returns [`Flushed::Empty`].
/// Dropping the channel earlier discards what is still queued, a final
/// message such as Detach included.
///
/// With Tokio, wrap the channel in `AsyncFd` and, inside `try_io`, turn
/// [`Flushed::WouldBlock`] into an [`io::ErrorKind::WouldBlock`] error, so
/// that the readiness clears. Do the same with [`Received::WouldBlock`] only
/// when that `read` appended no message. When it appended some, return
/// success, so that the caller handles them now: if the caller waited for
/// the socket again first, they would wait for the next frame.
///
/// The channel checks every message it receives with
/// [`SessionMessage::check`] and hands out only messages that pass.
///
/// Every [`ChannelError`] ends the session: the channel fails and returns
/// [`ChannelError::Failed`] from then on.
///
/// If `In` frames carry no descriptors ([`SessionMessage::CARRIES_DESCRIPTORS`]),
/// the channel reads as many frames per `recvmsg` as fit one largest frame,
/// and any descriptor received is an error. Otherwise it reads exactly one
/// frame at a time, so that each frame keeps its descriptors.
///
/// [`flush`]: Self::flush
/// [`read`]: Self::read
pub struct SessionChannel<Out, In> {
    stream: UnixStream,
    reader: Reader,
    writer: FrameWriter,
    queue: VecDeque<OutFrame>,
    writing: Writing,
    reading: Reading,
    /// A [`ChannelError`] ended the channel; it outlasts both states.
    failed: bool,
    messages: PhantomData<fn(Out) -> In>,
}

/// What the owner may still send.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Writing {
    Open,
    /// The owner sent its final message.
    Final,
}

/// What the peer may still send.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Reading {
    Open,
    /// The peer sent its final message; only end of file may follow.
    PeerFinal,
    /// The peer closed the socket between frames.
    Eof {
        after_final: bool,
    },
}

enum Reader {
    /// One frame at a time, for frames that can carry descriptors.
    Exact(FrameReader),
    /// Many frames per `recvmsg`, for frames that carry none.
    Ahead(StreamReader),
}

/// The outcome of reading one message.
enum Next<In> {
    Message(In),
    WouldBlock,
    Eof,
}

struct OutFrame {
    payload: Vec<u8>,
    /// Descriptors on the frame's first byte; no session message has any yet.
    fds: Vec<OwnedFd>,
}

/// What [`SessionChannel::flush`] left.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Flushed {
    /// Every queued message is sent.
    Empty,
    /// The socket is full; flush again once it is writable.
    WouldBlock,
}

/// Why [`SessionChannel::read`] returned.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Received {
    /// The budget is used up; more may be waiting. Read again before
    /// waiting for the socket.
    More,
    /// The socket holds no complete frame now.
    WouldBlock,
    /// The peer closed the socket between frames. `after_final` tells
    /// whether the peer sent its final message first: for NSClient, whether
    /// the connector sent Detach. Every later read returns the same `Eof`.
    Eof { after_final: bool },
}

/// A failure to queue a message. The channel preserves previously queued frames.
#[derive(Debug, thiserror::Error)]
pub enum SendError {
    #[error("message does not encode: {0}")]
    Encode(postcard::Error),
    #[error("message encodes to {length} bytes, above {maximum}")]
    TooLarge { length: usize, maximum: u32 },
    #[error("a message after the owner's final message")]
    AfterFinal,
    #[error("the channel failed earlier")]
    Failed,
}

/// A failure that ends the session.
#[derive(Debug, thiserror::Error)]
pub enum ChannelError {
    #[error(transparent)]
    Frame(#[from] FrameError),
    #[error("message does not decode: {0}")]
    Decode(#[from] postcard::Error),
    #[error("{0} bytes follow the message")]
    TrailingBytes(usize),
    #[error(transparent)]
    Message(#[from] MessageFault),
    #[error("a frame after the peer's final message")]
    AfterFinal,
    #[error("the channel failed earlier")]
    Failed,
}

impl<Out: SessionMessage, In: SessionMessage> SessionChannel<Out, In> {
    /// Takes over `stream`, which must be at a frame boundary, as it is after
    /// the handshake, and makes it nonblocking.
    pub fn new(stream: UnixStream) -> io::Result<Self> {
        stream.set_nonblocking(true)?;
        Ok(Self {
            stream,
            reader: if In::CARRIES_DESCRIPTORS {
                Reader::Exact(FrameReader::new(MAX_PAYLOAD))
            } else {
                Reader::Ahead(StreamReader::new(MAX_PAYLOAD))
            },
            writer: FrameWriter::new(),
            queue: VecDeque::new(),
            writing: Writing::Open,
            reading: Reading::Open,
            failed: false,
            messages: PhantomData,
        })
    }

    /// Queues `message` for [`flush`](Self::flush) with the protocol payload limit.
    pub fn send(&mut self, message: &Out) -> Result<(), SendError> {
        self.send_with_limit(message, MAX_PAYLOAD as usize)
    }

    /// Queues `message` for [`flush`](Self::flush) without doing I/O.
    /// Rejects payloads above the smaller of `maximum` and [`MAX_PAYLOAD`]
    /// before encoding.
    pub fn send_with_limit(&mut self, message: &Out, maximum: usize) -> Result<(), SendError> {
        if self.failed {
            return Err(SendError::Failed);
        }
        if self.writing == Writing::Final {
            return Err(SendError::AfterFinal);
        }
        let maximum = maximum.min(MAX_PAYLOAD as usize);
        let length = payload_length(message).map_err(SendError::Encode)?;
        if length > maximum {
            return Err(SendError::TooLarge {
                length,
                maximum: maximum as u32,
            });
        }
        let payload = postcard::to_allocvec(message).map_err(SendError::Encode)?;
        assert_eq!(payload.len(), length, "postcard measured the payload");
        assert!(
            !payload.is_empty(),
            "a session message encodes to at least one byte"
        );
        if message.is_final() {
            self.writing = Writing::Final;
        }
        self.queue.push_back(OutFrame {
            payload,
            fds: Vec::new(),
        });
        Ok(())
    }

    /// Whether queued messages wait for [`flush`](Self::flush).
    pub fn wants_write(&self) -> bool {
        !self.queue.is_empty()
    }

    /// Sends queued messages in order until the queue is empty or the socket
    /// is full.
    pub fn flush(&mut self) -> Result<Flushed, ChannelError> {
        if self.failed {
            return Err(ChannelError::Failed);
        }
        while let Some(frame) = self.queue.front() {
            let fds: Vec<BorrowedFd<'_>> = frame.fds.iter().map(AsFd::as_fd).collect();
            match self.writer.write(&self.stream, &frame.payload, &fds) {
                Ok(true) => {
                    self.queue.pop_front();
                }
                Ok(false) => return Ok(Flushed::WouldBlock),
                Err(error) => return Err(self.fail(error.into())),
            }
        }
        Ok(Flushed::Empty)
    }

    /// Appends to `into` the messages from the peer that the socket holds now,
    /// at most `budget`.
    pub fn read(
        &mut self,
        into: &mut Vec<In>,
        budget: NonZeroUsize,
    ) -> Result<Received, ChannelError> {
        if self.failed {
            return Err(ChannelError::Failed);
        }
        if let Reading::Eof { after_final } = self.reading {
            return Ok(Received::Eof { after_final });
        }
        for _ in 0..budget.get() {
            match self.next() {
                Ok(Next::Message(message)) => {
                    if message.is_final() {
                        self.reading = Reading::PeerFinal;
                    }
                    into.push(message);
                }
                Ok(Next::WouldBlock) => return Ok(Received::WouldBlock),
                Ok(Next::Eof) => {
                    let after_final = self.reading == Reading::PeerFinal;
                    self.reading = Reading::Eof { after_final };
                    return Ok(Received::Eof { after_final });
                }
                Err(error) => return Err(self.fail(error)),
            }
        }
        Ok(Received::More)
    }

    /// Reads one message, if the socket holds one.
    fn next(&mut self) -> Result<Next<In>, ChannelError> {
        let peer_final = self.reading == Reading::PeerFinal;
        match &mut self.reader {
            Reader::Exact(reader) => match reader.read(&self.stream) {
                Ok(Some((payload, fds))) => {
                    if !fds.is_empty() {
                        return Err(FrameError::Descriptors.into());
                    }
                    decode(&payload, peer_final).map(Next::Message)
                }
                Ok(None) => Ok(Next::WouldBlock),
                Err(FrameError::Closed) if reader.at_boundary() => Ok(Next::Eof),
                Err(error) => Err(error.into()),
            },
            Reader::Ahead(reader) => loop {
                if let Some(payload) = reader.frame()? {
                    return decode(payload, peer_final).map(Next::Message);
                }
                match reader.fill(&self.stream)? {
                    Filled::Bytes => {}
                    Filled::WouldBlock => return Ok(Next::WouldBlock),
                    Filled::Closed if reader.at_boundary() => return Ok(Next::Eof),
                    Filled::Closed => return Err(FrameError::Closed.into()),
                }
            },
        }
    }

    fn fail(&mut self, error: ChannelError) -> ChannelError {
        self.failed = true;
        error
    }
}

impl<Out, In> AsFd for SessionChannel<Out, In> {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.stream.as_fd()
    }
}

impl<Out, In> AsRawFd for SessionChannel<Out, In> {
    fn as_raw_fd(&self) -> RawFd {
        self.stream.as_raw_fd()
    }
}

fn decode<In: SessionMessage>(payload: &[u8], peer_final: bool) -> Result<In, ChannelError> {
    if peer_final {
        return Err(ChannelError::AfterFinal);
    }
    let (message, rest) = postcard::take_from_bytes(payload)?;
    if !rest.is_empty() {
        return Err(ChannelError::TrailingBytes(rest.len()));
    }
    In::check(&message)?;
    Ok(message)
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::num::NonZeroUsize;
    use std::os::fd::{AsFd, OwnedFd};
    use std::os::unix::net::UnixStream;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::frame::FrameError;
    use crate::session::{
        ConnectorChannel as Connector, ConnectorMessage, MAX_PAYLOAD, NsClientChannel as Client,
        Request, RequestItem, Requests,
    };
    use nixl_store_types::internal::{IpcOperationId, RecordIndex};

    fn pair() -> (Connector, Client) {
        let (a, b) = UnixStream::pair().unwrap();
        (Connector::new(a).unwrap(), Client::new(b).unwrap())
    }

    /// The connector's raw end and NSClient's channel.
    fn raw_to_client() -> (UnixStream, Client) {
        let (a, b) = UnixStream::pair().unwrap();
        (a, Client::new(b).unwrap())
    }

    fn budget(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).unwrap()
    }

    fn soon() -> Instant {
        Instant::now() + Duration::from_secs(5)
    }

    fn eventfd() -> OwnedFd {
        rustix::event::eventfd(0, rustix::event::EventfdFlags::CLOEXEC).unwrap()
    }

    fn with_key(key: Vec<u8>) -> ConnectorMessage {
        ConnectorMessage::Requests(Requests {
            items: vec![RequestItem {
                operation: IpcOperationId::new(1),
                record: RecordIndex::new(0),
                key,
                request: Request::Clear,
            }],
        })
    }

    fn clear(operation: u64) -> ConnectorMessage {
        with_key(operation.to_le_bytes().to_vec())
    }

    #[test]
    fn send_does_no_io() {
        let (mut connector, mut client) = pair();
        connector.send(&clear(1)).unwrap();
        let mut got = Vec::new();
        assert_eq!(
            client.read(&mut got, budget(4)).unwrap(),
            Received::WouldBlock
        );
        assert!(got.is_empty());
        assert!(connector.wants_write());
    }

    #[test]
    fn messages_arrive_in_order_when_the_socket_fills() {
        let (mut connector, mut client) = pair();
        let message = |n: u8| with_key(vec![n; 60_000]);
        for n in 0..64 {
            connector.send(&message(n)).unwrap();
        }
        assert_eq!(connector.flush().unwrap(), Flushed::WouldBlock);
        let mut got = Vec::new();
        while connector.flush().unwrap() == Flushed::WouldBlock || got.len() < 64 {
            client.read(&mut got, budget(8)).unwrap();
        }
        assert_eq!(got, (0..64).map(message).collect::<Vec<_>>());
        assert!(!connector.wants_write());
    }

    #[test]
    fn read_stops_at_the_budget() {
        let (mut connector, mut client) = pair();
        for n in 0..5 {
            connector.send(&clear(n)).unwrap();
        }
        assert_eq!(connector.flush().unwrap(), Flushed::Empty);
        let mut got = Vec::new();
        assert_eq!(client.read(&mut got, budget(2)).unwrap(), Received::More);
        assert_eq!(got.len(), 2);
        assert_eq!(client.read(&mut got, budget(2)).unwrap(), Received::More);
        assert_eq!(got.len(), 4);
        assert_eq!(
            client.read(&mut got, budget(2)).unwrap(),
            Received::WouldBlock
        );
        assert_eq!(got.len(), 5);
    }

    #[test]
    fn the_largest_message_fits() {
        let encoded = |length| {
            postcard::to_allocvec(&with_key(vec![7; length]))
                .unwrap()
                .len()
        };
        // The key's length prefix is 3 bytes for any length near the limit.
        let length = MAX_PAYLOAD as usize - (encoded(60_000) - 60_000);
        assert_eq!(encoded(length), MAX_PAYLOAD as usize);
        let largest = with_key(vec![7; length]);
        assert_eq!(payload_length(&largest).unwrap(), MAX_PAYLOAD as usize);
        let (mut connector, mut client) = pair();
        connector.send(&largest).unwrap();
        let mut got = Vec::new();
        while connector.flush().unwrap() == Flushed::WouldBlock || got.is_empty() {
            client.read(&mut got, budget(1)).unwrap();
        }
        assert_eq!(got, [largest]);
        assert!(matches!(
            connector.send_with_limit(&with_key(vec![7; length + 1]), usize::MAX),
            Err(SendError::TooLarge {
                length: 65537,
                maximum: 65536
            })
        ));
        assert!(!connector.wants_write());
    }

    #[test]
    fn send_checks_the_caller_payload_limit() {
        let (mut connector, mut client) = pair();
        let message = clear(1);
        let length = payload_length(&message).unwrap();
        assert!(matches!(
            connector.send_with_limit(&message, length - 1),
            Err(SendError::TooLarge { length: actual, maximum })
                if actual == length && maximum as usize == length - 1
        ));
        assert!(!connector.wants_write());

        connector.send_with_limit(&message, length).unwrap();
        assert_eq!(connector.flush().unwrap(), Flushed::Empty);
        let mut got = Vec::new();
        assert_eq!(client.read(&mut got, budget(1)).unwrap(), Received::More);
        assert_eq!(got, [message]);
    }

    #[test]
    fn frames_before_eof_are_delivered() {
        let (mut connector, mut client) = pair();
        connector.send(&clear(1)).unwrap();
        connector.send(&clear(2)).unwrap();
        assert_eq!(connector.flush().unwrap(), Flushed::Empty);
        drop(connector);
        let mut got = Vec::new();
        assert_eq!(
            client.read(&mut got, budget(8)).unwrap(),
            Received::Eof { after_final: false }
        );
        assert_eq!(got, [clear(1), clear(2)]);
    }

    #[test]
    fn eof_inside_a_frame_is_an_error() {
        let (mut raw, mut client) = raw_to_client();
        raw.write_all(&10u32.to_le_bytes()).unwrap();
        raw.write_all(&[0, 1, 2]).unwrap();
        drop(raw);
        assert!(matches!(
            client.read(&mut Vec::new(), budget(1)),
            Err(ChannelError::Frame(FrameError::Closed))
        ));
    }

    #[test]
    fn rejects_a_frame_above_the_largest_payload() {
        let (mut raw, mut client) = raw_to_client();
        raw.write_all(&(MAX_PAYLOAD + 1).to_le_bytes()).unwrap();
        assert!(matches!(
            client.read(&mut Vec::new(), budget(1)),
            Err(ChannelError::Frame(FrameError::Length {
                length: 65537,
                maximum: 65536
            }))
        ));
    }

    #[test]
    fn the_channel_exposes_its_raw_descriptor() {
        use std::os::fd::AsRawFd;
        let (a, _b) = UnixStream::pair().unwrap();
        let expected = a.as_raw_fd();
        let connector = Connector::new(a).unwrap();
        assert_eq!(connector.as_raw_fd(), expected);
        assert_eq!(connector.as_fd().as_raw_fd(), expected);
    }

    #[test]
    fn rejects_descriptors_trailing_bytes_and_any_nsclient_frame() {
        // NSClient reads ahead; the connector reads exact frames.
        let (raw, mut client) = raw_to_client();
        let fd = eventfd();
        crate::frame::send(&raw, &[1], &[fd.as_fd()], soon()).unwrap();
        assert!(matches!(
            client.read(&mut Vec::new(), budget(1)),
            Err(ChannelError::Frame(FrameError::Descriptors))
        ));
        let (connector_end, raw) = UnixStream::pair().unwrap();
        let mut connector = Connector::new(connector_end).unwrap();
        crate::frame::send(&raw, &[0], &[fd.as_fd()], soon()).unwrap();
        assert!(matches!(
            connector.read(&mut Vec::new(), budget(1)),
            Err(ChannelError::Frame(FrameError::Descriptors))
        ));

        let (raw, mut client) = raw_to_client();
        crate::frame::send(&raw, &[1, 0], &[], soon()).unwrap();
        assert!(matches!(
            client.read(&mut Vec::new(), budget(1)),
            Err(ChannelError::TrailingBytes(1))
        ));

        let (connector_end, raw) = UnixStream::pair().unwrap();
        let mut connector = Connector::new(connector_end).unwrap();
        crate::frame::send(&raw, &[0], &[], soon()).unwrap();
        assert!(matches!(
            connector.read(&mut Vec::new(), budget(1)),
            Err(ChannelError::Decode(_))
        ));
    }

    #[test]
    fn a_message_that_fails_its_check_fails_the_channel() {
        // Requests (0) with no items, after one valid message.
        let (raw, mut client) = raw_to_client();
        let valid = postcard::to_allocvec(&clear(1)).unwrap();
        crate::frame::send(&raw, &valid, &[], soon()).unwrap();
        crate::frame::send(&raw, &[0, 0], &[], soon()).unwrap();
        let mut got = Vec::new();
        assert!(matches!(
            client.read(&mut got, budget(4)),
            Err(ChannelError::Message(MessageFault::Empty))
        ));
        assert_eq!(got, [clear(1)]);
        assert!(matches!(
            client.read(&mut got, budget(4)),
            Err(ChannelError::Failed)
        ));
    }

    #[test]
    fn a_frame_after_detach_is_an_error() {
        let (raw, mut client) = raw_to_client();
        crate::frame::send(&raw, &[1], &[], soon()).unwrap();
        crate::frame::send(&raw, &[1], &[], soon()).unwrap();
        let mut got = Vec::new();
        assert!(matches!(
            client.read(&mut got, budget(4)),
            Err(ChannelError::AfterFinal)
        ));
        assert_eq!(got, [ConnectorMessage::Detach]);
    }

    #[test]
    fn send_after_the_final_message_is_refused() {
        let (mut connector, mut client) = pair();
        connector.send(&ConnectorMessage::Detach).unwrap();
        assert!(matches!(
            connector.send(&clear(1)),
            Err(SendError::AfterFinal)
        ));
        assert_eq!(connector.flush().unwrap(), Flushed::Empty);
        drop(connector);
        let mut got = Vec::new();
        assert_eq!(
            client.read(&mut got, budget(4)).unwrap(),
            Received::Eof { after_final: true }
        );
        assert_eq!(got, [ConnectorMessage::Detach]);
        assert_eq!(
            client.read(&mut got, budget(4)).unwrap(),
            Received::Eof { after_final: true }
        );
    }

    #[test]
    fn flush_to_a_closed_peer_fails() {
        let (mut connector, client) = pair();
        drop(client);
        connector.send(&clear(1)).unwrap();
        assert!(matches!(
            connector.flush(),
            Err(ChannelError::Frame(FrameError::Closed))
        ));
    }

    #[test]
    fn the_end_is_sticky() {
        let (connector, mut client) = pair();
        drop(connector);
        assert_eq!(
            client.read(&mut Vec::new(), budget(1)).unwrap(),
            Received::Eof { after_final: false }
        );
        assert_eq!(
            client.read(&mut Vec::new(), budget(1)).unwrap(),
            Received::Eof { after_final: false }
        );

        let (raw, mut client) = raw_to_client();
        let fd = eventfd();
        crate::frame::send(&raw, &[1], &[fd.as_fd()], soon()).unwrap();
        assert!(client.read(&mut Vec::new(), budget(1)).is_err());
        assert!(matches!(
            client.read(&mut Vec::new(), budget(1)),
            Err(ChannelError::Failed)
        ));
        assert!(matches!(client.flush(), Err(ChannelError::Failed)));
        let (mut connector, client) = pair();
        connector.send(&clear(1)).unwrap();
        drop(client);
        assert!(connector.flush().is_err());
        assert!(matches!(connector.send(&clear(2)), Err(SendError::Failed)));
    }
}
