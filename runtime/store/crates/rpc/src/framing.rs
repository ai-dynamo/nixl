// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use nixl_store_types::manager_rpc::wire;
use prost::Message as _;
use prost::bytes::BufMut as _;
use std::collections::{TryReserveError, VecDeque};
use std::io;

use crate::send_queue::SendBudget;
use crate::{
    ConfigError, DEFAULT_SEND_BATCH_BYTES, DEFAULT_SEND_BATCH_FRAMES, FRAME_HEADER_BYTES,
    normalize_read_ahead_bytes, validate_frame_limit,
};

/// Framing and socket errors, separate from envelope and business validation.
#[derive(Debug, thiserror::Error)]
pub enum FrameError {
    #[error(transparent)]
    InvalidLimit(#[from] ConfigError),
    #[error("RPC payload length {size} exceeds configured maximum {maximum}")]
    TooLarge { size: usize, maximum: usize },
    #[error("RPC payload length mismatch: expected {expected}, got {actual}")]
    PayloadLengthMismatch { expected: usize, actual: usize },
    #[error("could not encode RPC protobuf: {0}")]
    Encode(#[from] prost::EncodeError),
    #[error("could not decode RPC protobuf: {0}")]
    Decode(#[from] prost::DecodeError),
    #[error("could not allocate RPC frame: {0}")]
    Allocation(#[from] TryReserveError),
    #[error("RPC socket I/O failed: {0}")]
    Io(#[from] io::Error),
    #[error("peer closed the TCP connection")]
    Closed,
    #[error("frame I/O state cannot be reused after a fatal error")]
    Failed,
    #[error("outgoing RPC frame does not fit in the current send batch")]
    BatchFull,
    #[error("drain the current RPC send batch before appending another frame")]
    BatchInProgress,
}

/// One read result; only one message is returned at a time.
#[derive(Debug, PartialEq)]
pub enum ReadProgress {
    Message(wire::Message),
    WouldBlock,
    /// EOF between frames. EOF partway through a frame is an error instead.
    Closed,
}

#[derive(Debug)]
enum ReadState {
    Header {
        bytes: [u8; FRAME_HEADER_BYTES],
        filled: usize,
    },
    Body {
        bytes: Vec<u8>,
        filled: usize,
    },
    Closed,
    Failed,
}

impl ReadState {
    fn header() -> Self {
        Self::Header {
            bytes: [0; FRAME_HEADER_BYTES],
            filled: 0,
        }
    }

    fn body(size: usize, buffered: &[u8]) -> Result<Self, FrameError> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size)?;
        bytes.extend_from_slice(buffered);
        bytes.resize(size, 0);
        Ok(Self::Body {
            bytes,
            filled: buffered.len(),
        })
    }
}

#[derive(Debug)]
struct ReadBuffer {
    bytes: Vec<u8>,
    start: usize,
    end: usize,
}

impl ReadBuffer {
    fn new(capacity: usize) -> Result<Self, TryReserveError> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(capacity)?;
        bytes.resize(capacity, 0);
        Ok(Self {
            bytes,
            start: 0,
            end: 0,
        })
    }

    fn len(&self) -> usize {
        self.end - self.start
    }

    fn readable(&self) -> &[u8] {
        &self.bytes[self.start..self.end]
    }

    fn writable(&mut self) -> &mut [u8] {
        if self.end == self.bytes.len() {
            // A full buffer must have yielded a message or a large-frame body.
            debug_assert!(self.start > 0);
            self.bytes.copy_within(self.start..self.end, 0);
            self.end -= self.start;
            self.start = 0;
        }
        &mut self.bytes[self.end..]
    }

    fn consume(&mut self, count: usize) {
        self.start += count;
        if self.start == self.end {
            self.start = 0;
            self.end = 0;
        }
    }
}

/// Incrementally reads length-prefixed protobuf messages from one connection.
///
/// Reads up to the end of each frame until read-ahead is enabled. The advertised
/// length is checked before allocating a body. Create a reader per connection.
/// Fatal errors make the reader unusable.
#[derive(Debug)]
pub struct FrameReader {
    maximum: usize,
    state: ReadState,
    read_ahead: Option<ReadBuffer>,
}

impl FrameReader {
    pub fn new(max_frame_bytes: usize) -> Result<Self, ConfigError> {
        validate_frame_limit(max_frame_bytes)?;
        Ok(Self {
            maximum: max_frame_bytes,
            state: ReadState::header(),
            read_ahead: None,
        })
    }

    /// Tries to enable read-ahead for subsequent frames. If allocation fails,
    /// the reader continues with exact reads.
    pub fn enable_read_ahead(&mut self, requested: usize) -> Result<(), ConfigError> {
        if self.read_ahead.is_some() {
            return Ok(());
        }
        let capacity = normalize_read_ahead_bytes(requested)?;
        self.install_read_ahead(capacity, ReadBuffer::new(capacity));
        Ok(())
    }

    fn install_read_ahead(&mut self, capacity: usize, buffer: Result<ReadBuffer, TryReserveError>) {
        match buffer {
            Ok(buffer) => self.read_ahead = Some(buffer),
            Err(error) => tracing::warn!(
                capacity_bytes = capacity,
                %error,
                "Using exact RPC reads after read-ahead allocation failed"
            ),
        }
    }

    /// Runs read operations until one message, EOF, or `WouldBlock` is reached.
    ///
    /// The callback follows [`io::Read::read`] conventions. It can call a standard
    /// socket's `read` or Tokio's `try_read` after a readiness event. `Interrupted`
    /// is retried. An empty protobuf payload decodes to the default message;
    /// [`crate::validate_message`] handles the missing envelope payload separately.
    pub fn read_with(
        &mut self,
        mut read: impl FnMut(&mut [u8]) -> io::Result<usize>,
    ) -> Result<ReadProgress, FrameError> {
        let result = self.read_inner(&mut read);
        if result.is_err() {
            self.state = ReadState::Failed;
        }
        result
    }

    /// Decodes the next frame already complete in the read-ahead buffer, without
    /// socket I/O. Returns `None` when no complete frame is buffered, including
    /// before read-ahead is enabled and while a large frame is being read; use
    /// [`Self::read_with`] to make progress then. Errors are fatal as for
    /// [`Self::read_with`].
    pub fn next_buffered(&mut self) -> Result<Option<wire::Message>, FrameError> {
        if matches!(self.state, ReadState::Failed) {
            return Err(FrameError::Failed);
        }
        let result = self.buffered_message();
        if result.is_err() {
            self.state = ReadState::Failed;
        }
        result
    }

    fn buffered_message(&mut self) -> Result<Option<wire::Message>, FrameError> {
        let (ReadState::Header { filled: 0, .. }, Some(buffer)) =
            (&self.state, &mut self.read_ahead)
        else {
            return Ok(None);
        };
        let Some((prefix, body)) = buffer.readable().split_first_chunk() else {
            return Ok(None);
        };
        let size = payload_length(*prefix, self.maximum)?;
        if body.len() < size {
            return Ok(None);
        }
        let message = wire::Message::decode(&body[..size])?;
        buffer.consume(FRAME_HEADER_BYTES + size);
        Ok(Some(message))
    }

    fn read_inner(
        &mut self,
        read: &mut impl FnMut(&mut [u8]) -> io::Result<usize>,
    ) -> Result<ReadProgress, FrameError> {
        loop {
            match &mut self.state {
                ReadState::Header { bytes, filled } => {
                    if *filled == 0
                        && let Some(buffer) = &mut self.read_ahead
                    {
                        let buffered = buffer.len();
                        if buffered >= FRAME_HEADER_BYTES {
                            let (prefix, body) = buffer.readable().split_at(FRAME_HEADER_BYTES);
                            let size = payload_length(prefix.try_into().unwrap(), self.maximum)?;
                            let frame_bytes = FRAME_HEADER_BYTES + size;
                            if body.len() >= size {
                                let message = wire::Message::decode(&body[..size])?;
                                buffer.consume(frame_bytes);
                                return Ok(ReadProgress::Message(message));
                            }
                            if frame_bytes > buffer.bytes.len() {
                                // Since the frame exceeds capacity, every
                                // buffered byte belongs to this frame.
                                self.state = ReadState::body(size, body)?;
                                buffer.consume(buffered);
                                continue;
                            }
                        }
                        match read_some(read, buffer.writable())? {
                            None => return Ok(ReadProgress::WouldBlock),
                            Some(0) if buffered == 0 => {
                                self.state = ReadState::Closed;
                                return Ok(ReadProgress::Closed);
                            }
                            Some(0) => {
                                return Err(truncated_frame(if buffered < FRAME_HEADER_BYTES {
                                    "header"
                                } else {
                                    "body"
                                }));
                            }
                            Some(count) => buffer.end += count,
                        }
                        continue;
                    }

                    match read_some(read, &mut bytes[*filled..])? {
                        None => return Ok(ReadProgress::WouldBlock),
                        Some(0) if *filled == 0 => {
                            self.state = ReadState::Closed;
                            return Ok(ReadProgress::Closed);
                        }
                        Some(0) => return Err(truncated_frame("header")),
                        Some(count) => *filled += count,
                    }
                    if *filled == FRAME_HEADER_BYTES {
                        let size = payload_length(*bytes, self.maximum)?;
                        self.state = ReadState::body(size, &[])?;
                    }
                }
                ReadState::Body { bytes, filled } => {
                    if *filled == bytes.len() {
                        let message = wire::Message::decode(bytes.as_slice())?;
                        self.state = ReadState::header();
                        return Ok(ReadProgress::Message(message));
                    }
                    match read_some(read, &mut bytes[*filled..])? {
                        None => return Ok(ReadProgress::WouldBlock),
                        Some(0) => return Err(truncated_frame("body")),
                        Some(count) => *filled += count,
                    }
                }
                ReadState::Closed => return Ok(ReadProgress::Closed),
                ReadState::Failed => return Err(FrameError::Failed),
            }
        }
    }
}

fn payload_length(prefix: [u8; FRAME_HEADER_BYTES], maximum: usize) -> Result<usize, FrameError> {
    let size = u32::from_be_bytes(prefix) as usize;
    if size > maximum {
        return Err(FrameError::TooLarge { size, maximum });
    }
    Ok(size)
}

fn read_some(
    read: &mut impl FnMut(&mut [u8]) -> io::Result<usize>,
    buffer: &mut [u8],
) -> io::Result<Option<usize>> {
    debug_assert!(!buffer.is_empty());
    loop {
        match read(buffer) {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => return Ok(None),
            result => return result.map(Some),
        }
    }
}

fn truncated_frame(part: &str) -> FrameError {
    io::Error::new(
        io::ErrorKind::UnexpectedEof,
        format!("connection closed during RPC frame {part}"),
    )
    .into()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WriteProgress {
    Complete,
    WouldBlock,
}

fn encoded_payload_size(
    message: &wire::Message,
    payload_bytes: Option<usize>,
    maximum: usize,
) -> Result<usize, FrameError> {
    validate_frame_limit(maximum)?;
    let size = payload_bytes.unwrap_or_else(|| message.encoded_len());
    if size > maximum {
        return Err(FrameError::TooLarge { size, maximum });
    }
    Ok(size)
}

fn encode_prefixed(
    message: &wire::Message,
    size: usize,
    bytes: &mut Vec<u8>,
) -> Result<(), FrameError> {
    let start = bytes.len();
    bytes.extend_from_slice(&(size as u32).to_be_bytes());
    let payload_start = bytes.len();
    let mismatch = |actual| FrameError::PayloadLengthMismatch {
        expected: size,
        actual,
    };
    let error = match message.encode(&mut (&mut *bytes).limit(size)) {
        Ok(()) => {
            let actual = bytes.len() - payload_start;
            if actual == size {
                return Ok(());
            }
            mismatch(actual)
        }
        Err(error) if error.required_capacity() > size => mismatch(error.required_capacity()),
        Err(error) => error.into(),
    };
    bytes.truncate(start);
    Err(error)
}

fn write_some(
    write: &mut impl FnMut(&[u8]) -> io::Result<usize>,
    bytes: &[u8],
) -> Result<Option<usize>, FrameError> {
    debug_assert!(!bytes.is_empty());
    loop {
        match write(bytes) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "connection wrote no bytes from the RPC frame",
                )
                .into());
            }
            Ok(count) => return Ok(Some(count)),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => return Ok(None),
            Err(error) => return Err(error.into()),
        }
    }
}

/// One encoded frame and its partial-write offset.
///
/// Once any byte is written, the frame must finish before another message starts.
/// Connection failure discards the frame and its offset.
#[derive(Debug)]
pub struct OutgoingFrame {
    bytes: Vec<u8>,
    offset: usize,
    failed: bool,
}

impl OutgoingFrame {
    /// Checks the protobuf length before allocating the prefixed frame buffer.
    /// Does not assign sequences or validate envelope/business fields.
    pub fn encode(message: &wire::Message, max_frame_bytes: usize) -> Result<Self, FrameError> {
        let size = encoded_payload_size(message, None, max_frame_bytes)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(FRAME_HEADER_BYTES + size)?;
        encode_prefixed(message, size, &mut bytes)?;
        Ok(Self {
            bytes,
            offset: 0,
            failed: false,
        })
    }

    pub fn is_complete(&self) -> bool {
        self.offset == self.bytes.len()
    }

    /// Writes until the frame is complete or the callback returns `WouldBlock`.
    ///
    /// The callback follows [`io::Write::write`] conventions, and can use a
    /// standard socket's `write` or Tokio's `try_write`. `Interrupted` is retried.
    /// Fatal errors make this frame unusable; repeated completed writes are no-ops.
    pub fn write_with(
        &mut self,
        mut write: impl FnMut(&[u8]) -> io::Result<usize>,
    ) -> Result<WriteProgress, FrameError> {
        if self.failed {
            return Err(FrameError::Failed);
        }
        while !self.is_complete() {
            match write_some(&mut write, &self.bytes[self.offset..]) {
                Ok(Some(count)) => self.offset += count,
                Ok(None) => return Ok(WriteProgress::WouldBlock),
                Err(error) => {
                    self.failed = true;
                    return Err(error);
                }
            }
        }
        Ok(WriteProgress::Complete)
    }
}

/// Reusable per-connection storage for consecutive outgoing frames.
///
/// A frame exceeding the batch byte budget uses a temporary buffer and is sent
/// alone. Pop completed metadata in wire order after each write attempt.
#[derive(Debug)]
pub struct OutgoingBatch<T> {
    byte_capacity: usize,
    frame_capacity: usize,
    bytes: Vec<u8>,
    large_frame: Option<Vec<u8>>,
    frames: VecDeque<(usize, T)>,
    offset: usize,
    failed: bool,
}

impl<T> Default for OutgoingBatch<T> {
    fn default() -> Self {
        Self::new(DEFAULT_SEND_BATCH_BYTES, DEFAULT_SEND_BATCH_FRAMES)
    }
}

impl<T> OutgoingBatch<T> {
    /// Creates a writer with the connection's send buffer capacity and frame limit.
    pub fn new(byte_capacity: usize, frame_capacity: usize) -> Self {
        Self {
            byte_capacity,
            frame_capacity,
            bytes: Vec::new(),
            large_frame: None,
            frames: VecDeque::new(),
            offset: 0,
            failed: false,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Returns the remaining byte and frame budget.
    /// [`Self::append`] also checks the writer state and frame size limit.
    pub fn budget(&self) -> SendBudget {
        let used = self.large_frame.as_ref().map_or(self.bytes.len(), Vec::len);
        SendBudget::new(
            self.byte_capacity.saturating_sub(used),
            self.frame_capacity.saturating_sub(self.frames.len()),
            self.is_empty(),
        )
    }

    /// Appends a complete frame to the current batch.
    ///
    /// # Errors
    ///
    /// Returns [`FrameError::Failed`] after a fatal write error and
    /// [`FrameError::BatchInProgress`] once bytes have been written, until the
    /// batch is fully written and all completed metadata has been popped.
    /// Returns [`FrameError::BatchFull`] if the byte or frame count limit
    /// prevents appending.
    pub fn append(
        &mut self,
        message: &wire::Message,
        max_frame_bytes: usize,
        metadata: T,
    ) -> Result<(), FrameError> {
        self.append_frame(message, None, max_frame_bytes, metadata)
    }

    /// Like [`Self::append`], but reuses the message's encoded payload length.
    /// Returns [`FrameError::PayloadLengthMismatch`] if encoding reveals that
    /// the supplied length is wrong.
    pub fn append_sized(
        &mut self,
        message: &wire::Message,
        payload_bytes: usize,
        max_frame_bytes: usize,
        metadata: T,
    ) -> Result<(), FrameError> {
        self.append_frame(message, Some(payload_bytes), max_frame_bytes, metadata)
    }

    fn append_frame(
        &mut self,
        message: &wire::Message,
        payload_bytes: Option<usize>,
        max_frame_bytes: usize,
        metadata: T,
    ) -> Result<(), FrameError> {
        if self.failed {
            return Err(FrameError::Failed);
        }
        if self.offset != 0 {
            return Err(FrameError::BatchInProgress);
        }
        let size = encoded_payload_size(message, payload_bytes, max_frame_bytes)?;
        if !self.budget().admit(size) {
            return Err(FrameError::BatchFull);
        }
        let frame_bytes = FRAME_HEADER_BYTES + size;
        self.frames.try_reserve(1)?;
        let end = if frame_bytes > self.byte_capacity {
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(frame_bytes)?;
            encode_prefixed(message, size, &mut bytes)?;
            self.large_frame = Some(bytes);
            frame_bytes
        } else {
            self.bytes
                .try_reserve_exact(self.byte_capacity - self.bytes.len())?;
            encode_prefixed(message, size, &mut self.bytes)?;
            self.bytes.len()
        };
        self.frames.push_back((end, metadata));
        Ok(())
    }

    /// Gives the socket one attempt to accept the remaining batch bytes.
    /// Retries `Interrupted` and retains the offset on `WouldBlock`.
    pub fn write_once(
        &mut self,
        mut write: impl FnMut(&[u8]) -> io::Result<usize>,
    ) -> Result<(), FrameError> {
        if self.failed {
            return Err(FrameError::Failed);
        }
        let bytes = self.large_frame.as_deref().unwrap_or(&self.bytes);
        if self.offset == bytes.len() {
            return Ok(());
        }
        match write_some(&mut write, &bytes[self.offset..]) {
            Ok(Some(count)) => self.offset += count,
            Ok(None) => {}
            Err(error) => {
                self.failed = true;
                return Err(error);
            }
        }
        Ok(())
    }

    /// Returns the next frame's metadata after the socket accepts all its bytes.
    pub fn pop_completed(&mut self) -> Option<T> {
        let (end, _) = self.frames.front()?;
        if *end > self.offset {
            return None;
        }
        let (_, metadata) = self.frames.pop_front().expect("completed frame exists");
        if self.frames.is_empty() {
            self.bytes.clear();
            self.large_frame = None;
            self.offset = 0;
        }
        Some(metadata)
    }
}

#[cfg(test)]
mod tests {
    use std::io::Read as _;

    use super::*;

    #[test]
    fn read_ahead_allocation_failure_preserves_exact_reads() {
        let mut reader = FrameReader::new(1).unwrap();
        reader.install_read_ahead(4096, ReadBuffer::new(usize::MAX));

        let two_empty_frames = [0; 2 * FRAME_HEADER_BYTES];
        let mut input = two_empty_frames.as_slice();
        assert_eq!(
            reader.read_with(|buffer| input.read(buffer)).unwrap(),
            ReadProgress::Message(wire::Message::default())
        );
        assert_eq!(input.len(), FRAME_HEADER_BYTES);
    }

    fn outgoing_message(sequence: u64) -> wire::Message {
        wire::Message {
            session_id: 17,
            sequence,
            payload: None,
        }
    }

    fn prefixed_frames(sequences: impl IntoIterator<Item = u64>) -> Vec<u8> {
        let mut bytes = Vec::new();
        for sequence in sequences {
            let message = outgoing_message(sequence);
            encode_prefixed(&message, message.encoded_len(), &mut bytes).unwrap();
        }
        bytes
    }

    #[test]
    fn next_buffered_decodes_complete_frames_without_reading() {
        let bytes = prefixed_frames(1..=3);
        let mut reader = FrameReader::new(64).unwrap();
        // Exact reads keep nothing beyond the current frame.
        assert_eq!(reader.next_buffered().unwrap(), None);
        reader.enable_read_ahead(4096).unwrap();

        // One read delivers the first frame and buffers the rest, except the
        // final byte of the third frame.
        let mut input = &bytes[..bytes.len() - 1];
        assert_eq!(
            reader.read_with(|buffer| input.read(buffer)).unwrap(),
            ReadProgress::Message(outgoing_message(1))
        );
        assert!(input.is_empty());
        assert_eq!(reader.next_buffered().unwrap(), Some(outgoing_message(2)));
        assert_eq!(reader.next_buffered().unwrap(), None);

        let mut rest = &bytes[bytes.len() - 1..];
        assert_eq!(
            reader.read_with(|buffer| rest.read(buffer)).unwrap(),
            ReadProgress::Message(outgoing_message(3))
        );
        assert_eq!(reader.next_buffered().unwrap(), None);
    }

    #[test]
    fn next_buffered_rejects_an_oversized_frame_and_fails_the_reader() {
        let mut bytes = prefixed_frames([1]);
        bytes.extend_from_slice(&65u32.to_be_bytes());
        let mut reader = FrameReader::new(64).unwrap();
        reader.enable_read_ahead(4096).unwrap();
        let mut input = bytes.as_slice();
        assert_eq!(
            reader.read_with(|buffer| input.read(buffer)).unwrap(),
            ReadProgress::Message(outgoing_message(1))
        );
        assert!(matches!(
            reader.next_buffered(),
            Err(FrameError::TooLarge {
                size: 65,
                maximum: 64
            })
        ));
        assert!(matches!(reader.next_buffered(), Err(FrameError::Failed)));
        assert!(matches!(
            reader.read_with(|_| panic!("read after fatal error")),
            Err(FrameError::Failed)
        ));
    }

    #[test]
    fn sized_append_matches_append_and_checks_the_send_limit() {
        let message = outgoing_message(1);
        let size = message.encoded_len();
        let mut measured = OutgoingBatch::default();
        measured.append(&message, 64, ()).unwrap();
        let mut sized = OutgoingBatch::default();
        sized.append_sized(&message, size, 64, ()).unwrap();
        assert_eq!(measured.bytes, sized.bytes);
        assert!(matches!(
            OutgoingBatch::default().append_sized(&message, size, size - 1, ()),
            Err(FrameError::TooLarge { .. })
        ));
    }

    #[test]
    fn sized_append_rejects_a_stale_length_without_staging_a_frame() {
        let message = outgoing_message(2);
        let size = message.encoded_len();
        for capacity in [FRAME_HEADER_BYTES, 3 * (FRAME_HEADER_BYTES + size)] {
            let mut batch = OutgoingBatch::new(capacity, 2);
            if capacity > FRAME_HEADER_BYTES {
                batch.append(&outgoing_message(1), 64, 1).unwrap();
            }
            let previous = batch.bytes.clone();
            let previous_budget = batch.budget();
            for cached in [size - 1, size + 1] {
                assert!(matches!(
                    batch.append_sized(&message, cached, 64, 2),
                    Err(FrameError::PayloadLengthMismatch { expected, actual })
                        if expected == cached && actual == size
                ));
                assert_eq!(batch.bytes, previous);
                assert!(batch.large_frame.is_none());
                assert_eq!(batch.budget(), previous_budget);
            }
            batch.append_sized(&message, size, 64, 2).unwrap();
            batch
                .write_once(|bytes| {
                    let mut expected = previous.clone();
                    expected.extend(prefixed_frames([2]));
                    assert_eq!(bytes, expected);
                    Ok(bytes.len())
                })
                .unwrap();
            if !previous.is_empty() {
                assert_eq!(batch.pop_completed(), Some(1));
            }
            assert_eq!(batch.pop_completed(), Some(2));
            assert!(batch.is_empty());
        }
    }

    #[test]
    fn one_write_offers_multiple_length_prefixed_frames() {
        let mut batch = OutgoingBatch::new(16, usize::MAX);
        batch.append(&outgoing_message(1), 64, 1).unwrap();
        batch.append(&outgoing_message(2), 64, 2).unwrap();
        assert!(matches!(
            batch.append(&outgoing_message(3), 64, 3),
            Err(FrameError::BatchFull)
        ));
        let expected = [0, 0, 0, 4, 8, 17, 16, 1, 0, 0, 0, 4, 8, 17, 16, 2];
        let mut calls = 0;
        batch
            .write_once(|bytes| {
                calls += 1;
                assert_eq!(bytes, expected);
                Ok(bytes.len())
            })
            .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(batch.pop_completed(), Some(1));
        assert_eq!(batch.pop_completed(), Some(2));
        assert!(batch.is_empty());
    }

    #[test]
    fn short_write_crosses_frame_boundary_and_keeps_unwritten_bytes() {
        let mut batch = OutgoingBatch::default();
        batch.append(&outgoing_message(1), 64, 1).unwrap();
        batch.append(&outgoing_message(2), 64, 2).unwrap();
        let mut calls = 0;
        batch
            .write_once(|bytes| {
                calls += 1;
                assert_eq!(bytes.len(), 16);
                Ok(9)
            })
            .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(batch.pop_completed(), Some(1));
        assert_eq!(batch.pop_completed(), None);

        let rest = [0, 0, 4, 8, 17, 16, 2];
        batch
            .write_once(|bytes| {
                assert_eq!(bytes, rest);
                Err(io::ErrorKind::WouldBlock.into())
            })
            .unwrap();
        assert_eq!(batch.pop_completed(), None);
        let mut first_attempt = true;
        batch
            .write_once(|bytes| {
                assert_eq!(bytes, rest);
                if std::mem::take(&mut first_attempt) {
                    Err(io::ErrorKind::Interrupted.into())
                } else {
                    Ok(bytes.len())
                }
            })
            .unwrap();
        assert_eq!(batch.pop_completed(), Some(2));
        assert!(batch.is_empty());
    }

    #[test]
    fn large_frame_is_sent_alone_without_replacing_the_reusable_buffer() {
        let byte_capacity = 32;
        let small = outgoing_message(1);
        let large = wire::Message {
            payload: Some(wire::message::Payload::GenericResponse(
                wire::GenericResponse {
                    code: 0,
                    reason: "x".repeat(byte_capacity),
                },
            )),
            ..outgoing_message(2)
        };
        let mut batch = OutgoingBatch::new(byte_capacity, DEFAULT_SEND_BATCH_FRAMES);
        batch.append(&small, byte_capacity * 2, 1).unwrap();
        let buffer = batch.bytes.as_ptr();
        assert!(matches!(
            batch.append(&large, byte_capacity * 2, 2),
            Err(FrameError::BatchFull)
        ));
        batch.write_once(|bytes| Ok(bytes.len())).unwrap();
        assert_eq!(batch.pop_completed(), Some(1));

        batch.append(&large, byte_capacity * 2, 2).unwrap();
        assert!(matches!(
            batch.append(&small, byte_capacity * 2, 3),
            Err(FrameError::BatchFull)
        ));
        batch
            .write_once(|bytes| {
                assert_eq!(bytes.len(), FRAME_HEADER_BYTES + large.encoded_len());
                Ok(bytes.len())
            })
            .unwrap();
        assert_eq!(batch.pop_completed(), Some(2));
        assert!(batch.large_frame.is_none());

        batch.append(&small, byte_capacity * 2, 3).unwrap();
        assert_eq!(batch.bytes.as_ptr(), buffer);
    }

    #[test]
    fn send_batch_rejects_frames_past_its_count_budget() {
        for capacity in [1, DEFAULT_SEND_BATCH_FRAMES + 1] {
            let mut batch = OutgoingBatch::new(DEFAULT_SEND_BATCH_BYTES, capacity);
            for metadata in 0..capacity {
                batch.append(&outgoing_message(1), 64, metadata).unwrap();
            }
            assert!(matches!(
                batch.append(&outgoing_message(1), 64, capacity),
                Err(FrameError::BatchFull)
            ));
            batch.write_once(|bytes| Ok(bytes.len())).unwrap();
            for metadata in 0..capacity {
                assert_eq!(batch.pop_completed(), Some(metadata));
            }
            assert!(batch.is_empty());
        }
    }

    #[test]
    fn selection_and_append_agree_on_what_fits() {
        let messages: VecDeque<_> = [0, 1, 7, 20, 3, 60, 0, 12, 5, 33, 2, 2, 2, 90, 1]
            .into_iter()
            .enumerate()
            .map(|(sequence, reason)| wire::Message {
                payload: Some(wire::message::Payload::GenericResponse(
                    wire::GenericResponse {
                        code: 0,
                        reason: "x".repeat(reason),
                    },
                )),
                ..outgoing_message(sequence as u64)
            })
            .collect();
        for (byte_capacity, frame_capacity) in [(4, 8), (24, 3), (32, 32), (64, 2), (1024, 4)] {
            let mut queued = messages.clone();
            let mut selected = Vec::new();
            let mut batch = OutgoingBatch::new(byte_capacity, frame_capacity);
            while !queued.is_empty() {
                crate::take_send_batch(&mut queued, &mut selected, 0, batch.budget(), |message| {
                    (message.encoded_len(), false)
                });
                assert!(!selected.is_empty());
                for message in selected.drain(..) {
                    batch.append(&message, 1024, ()).unwrap();
                }
                if let Some(next) = queued.front() {
                    assert!(matches!(
                        batch.append(next, 1024, ()),
                        Err(FrameError::BatchFull)
                    ));
                }
                batch.write_once(|bytes| Ok(bytes.len())).unwrap();
                while batch.pop_completed().is_some() {}
                assert!(batch.is_empty());
            }
        }
    }

    #[test]
    fn send_batch_must_drain_before_appending_again() {
        let first = outgoing_message(1);
        let mut batch = OutgoingBatch::new(DEFAULT_SEND_BATCH_BYTES, 2);
        batch.append(&first, 64, 1).unwrap();
        batch.append(&outgoing_message(2), 64, 2).unwrap();

        let first_frame_bytes = FRAME_HEADER_BYTES + first.encoded_len();
        batch.write_once(|_| Ok(first_frame_bytes + 1)).unwrap();
        assert_eq!(batch.pop_completed(), Some(1));
        let next = outgoing_message(3);
        assert!(matches!(
            batch.append(&next, 0, 3),
            Err(FrameError::BatchInProgress)
        ));

        batch.write_once(|bytes| Ok(bytes.len())).unwrap();
        assert!(matches!(
            batch.append(&next, 64, 3),
            Err(FrameError::BatchInProgress)
        ));
        assert_eq!(batch.pop_completed(), Some(2));

        batch.append(&next, 64, 3).unwrap();
        batch.write_once(|bytes| Ok(bytes.len())).unwrap();
        assert_eq!(batch.pop_completed(), Some(3));
    }

    #[test]
    fn write_zero_makes_send_batch_unusable_without_completing_a_frame() {
        let mut batch = OutgoingBatch::default();
        batch.append(&outgoing_message(1), 64, 1).unwrap();
        assert!(matches!(
            batch.write_once(|_| Ok(0)),
            Err(FrameError::Io(error)) if error.kind() == io::ErrorKind::WriteZero
        ));
        assert_eq!(batch.pop_completed(), None);
        assert!(matches!(
            batch.append(&outgoing_message(2), 0, 2),
            Err(FrameError::Failed)
        ));
        assert!(matches!(
            batch.write_once(|_| panic!("write after fatal error")),
            Err(FrameError::Failed)
        ));
    }
}
