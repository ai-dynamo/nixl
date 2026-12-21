// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::io::{self, Cursor, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::Duration;

use nixl_store_rpc::{
    ConfigError, Endpoint, FrameError, FrameReader, OutgoingFrame, ProtocolError, ReadProgress,
    WriteProgress, receive_frame, send_frame, validate_message,
};
use nixl_store_types::manager_rpc::wire::{self, message::Payload};
use prost::Message as _;

const MAX_FRAME_BYTES: usize = 4096;

fn message(sequence: u64) -> wire::Message {
    message_with_reason(sequence, "the incoming request queue is full".to_owned())
}

fn message_with_reason(sequence: u64, reason: String) -> wire::Message {
    wire::Message {
        session_id: 17,
        sequence,
        payload: Some(Payload::GenericResponse(wire::GenericResponse {
            code: wire::GenericResponseCode::Overloaded as i32,
            reason,
        })),
    }
}

// Construct test input independently of OutgoingFrame, which is itself under test.
fn framed(message: &wire::Message) -> Vec<u8> {
    let payload = message.encode_to_vec();
    let mut bytes = Vec::from(u32::try_from(payload.len()).unwrap().to_be_bytes());
    bytes.extend_from_slice(&payload);
    bytes
}

fn message_with_frame_size(size: usize) -> wire::Message {
    let sample_reason_len = size - 32;
    let sample = message_with_reason(1, "x".repeat(sample_reason_len));
    let overhead = 4 + sample.encoded_len() - sample_reason_len;
    let message = message_with_reason(1, "x".repeat(size - overhead));
    assert_eq!(4 + message.encoded_len(), size);
    message
}

fn assert_message(progress: ReadProgress, expected: &wire::Message) {
    match progress {
        ReadProgress::Message(actual) => assert_eq!(&actual, expected),
        other => panic!("expected a decoded message, got {other:?}"),
    }
}

fn would_block() -> io::Error {
    io::ErrorKind::WouldBlock.into()
}

#[test]
fn framing_matches_independently_written_wire_bytes() {
    // Fields: session_id = 17, sequence = 129.
    // The five-byte protobuf payload excludes the four-byte length prefix.
    let expected = [0, 0, 0, 5, 0x08, 0x11, 0x10, 0x81, 0x01];
    let message = wire::Message {
        session_id: 17,
        sequence: 129,
        payload: None,
    };
    let mut output = Vec::new();
    let mut frame = OutgoingFrame::encode(&message, MAX_FRAME_BYTES).unwrap();
    assert!(!frame.is_complete());
    assert!(matches!(
        frame.write_with(|bytes| output.write(bytes)).unwrap(),
        WriteProgress::Complete
    ));
    assert_eq!(output, expected);

    let mut input = Cursor::new(expected);
    let mut reader = FrameReader::new(MAX_FRAME_BYTES).unwrap();
    assert_message(
        reader.read_with(|bytes| input.read(bytes)).unwrap(),
        &message,
    );
}

#[test]
fn reader_preserves_progress_at_every_header_and_body_boundary() {
    let message = message(129);
    let bytes = framed(&message);
    for split in 0..bytes.len() {
        let mut reader = FrameReader::new(MAX_FRAME_BYTES).unwrap();
        let mut first = Cursor::new(&bytes[..split]);
        let progress = reader
            .read_with(|buffer| {
                if first.position() == split as u64 {
                    Err(would_block())
                } else {
                    first.read(buffer)
                }
            })
            .unwrap();
        assert!(
            matches!(progress, ReadProgress::WouldBlock),
            "split {split}"
        );
        assert_eq!(first.position(), split as u64);

        let mut rest = Cursor::new(&bytes[split..]);
        assert_message(
            reader.read_with(|buffer| rest.read(buffer)).unwrap(),
            &message,
        );
        assert_eq!(rest.position(), (bytes.len() - split) as u64);
    }
}

#[test]
fn reader_preserves_bytewise_progress_across_interrupted_and_would_block() {
    let message = message(129);
    let bytes = framed(&message);
    let mut input = Cursor::new(&bytes);
    let mut reader = FrameReader::new(MAX_FRAME_BYTES).unwrap();
    for offset in 0..bytes.len() {
        let mut interrupted = false;
        let mut read = false;
        let progress = reader
            .read_with(|buffer| {
                if !interrupted {
                    interrupted = true;
                    return Err(io::ErrorKind::Interrupted.into());
                }
                if read {
                    return Err(would_block());
                }
                read = true;
                input.read(&mut buffer[..1])
            })
            .unwrap();
        assert_eq!(input.position(), (offset + 1) as u64);
        if offset + 1 < bytes.len() {
            assert!(matches!(progress, ReadProgress::WouldBlock));
        } else {
            assert_message(progress, &message);
        }
    }
}

#[test]
fn reader_leaves_following_frames_unread_and_clean_eof_is_final() {
    let messages = [message(1), message(2), message(129)];
    let frames: Vec<_> = messages.iter().map(framed).collect();
    let bytes: Vec<_> = frames.iter().flatten().copied().collect();
    let mut input = Cursor::new(bytes);
    let mut reader = FrameReader::new(MAX_FRAME_BYTES).unwrap();
    let mut consumed = 0;
    for (message, frame) in messages.iter().zip(&frames) {
        assert_message(
            reader.read_with(|buffer| input.read(buffer)).unwrap(),
            message,
        );
        consumed += frame.len();
        assert_eq!(input.position(), consumed as u64);
    }
    assert!(matches!(
        reader.read_with(|buffer| input.read(buffer)).unwrap(),
        ReadProgress::Closed
    ));
    assert!(matches!(
        reader
            .read_with(|_| panic!("read after clean EOF"))
            .unwrap(),
        ReadProgress::Closed
    ));
}

#[test]
fn read_ahead_compacts_partial_headers_and_bodies_only_when_tail_is_full() {
    let capacity = 287;
    let expected = message(129);
    let frame = framed(&expected);
    let following = message(3);
    let following_bytes = framed(&following);

    // Start the next frame two or six bytes before the end to exhaust the
    // tail with a partial header or body.
    for tail in [2, 6] {
        let padding = message_with_frame_size(capacity - tail);
        let padding_bytes = framed(&padding);

        let mut reader = FrameReader::new(capacity).unwrap();
        reader.enable_read_ahead(capacity).unwrap();
        let first_read = [padding_bytes.as_slice(), &frame[..1]].concat();
        let mut input = first_read.as_slice();
        assert_message(
            reader.read_with(|buffer| input.read(buffer)).unwrap(),
            &padding,
        );
        assert!(input.is_empty());

        let mut input = &frame[1..tail];
        let mut reads = 0;
        let progress = reader
            .read_with(|buffer| {
                reads += 1;
                match reads {
                    1 => {
                        assert_eq!(buffer.len(), tail - 1);
                        input.read(buffer)
                    }
                    2 => {
                        assert_eq!(buffer.len(), capacity - tail);
                        Err(would_block())
                    }
                    _ => panic!("unexpected read"),
                }
            })
            .unwrap();
        assert_eq!(reads, 2);
        assert_eq!(progress, ReadProgress::WouldBlock);
        assert!(input.is_empty());

        let final_read = [&frame[tail..], &following_bytes].concat();
        let mut input = final_read.as_slice();
        assert_message(
            reader.read_with(|buffer| input.read(buffer)).unwrap(),
            &expected,
        );
        assert!(input.is_empty());
        assert_message(
            reader
                .read_with(|_| panic!("following frame is already buffered"))
                .unwrap(),
            &following,
        );
    }
}

#[test]
fn read_ahead_keeps_a_frame_that_exactly_fills_the_buffer_in_place() {
    let capacity = 287;
    let expected = message_with_frame_size(capacity);
    let frame = framed(&expected);
    let mut reader = FrameReader::new(expected.encoded_len()).unwrap();
    reader.enable_read_ahead(capacity).unwrap();

    let split = 8;
    let mut buffer_start = None::<*const u8>;
    let progress = reader
        .read_with(|buffer| {
            if let Some(start) = buffer_start {
                // An exact-fit frame keeps receiving into the buffer after
                // parsing its length.
                assert_eq!(buffer.as_ptr(), start.wrapping_add(split));
                assert_eq!(buffer.len(), capacity - split);
                buffer.copy_from_slice(&frame[split..]);
                Ok(buffer.len())
            } else {
                assert_eq!(buffer.len(), capacity);
                buffer_start = Some(buffer.as_ptr());
                buffer[..split].copy_from_slice(&frame[..split]);
                Ok(split)
            }
        })
        .unwrap();
    assert_message(progress, &expected);
}

#[test]
fn read_ahead_accepts_a_buffer_as_small_as_the_frame_header() {
    let messages = [wire::Message::default(), message(1)];
    let bytes: Vec<_> = messages.iter().flat_map(framed).collect();
    let mut input = bytes.as_slice();
    let mut reader = FrameReader::new(MAX_FRAME_BYTES).unwrap();
    reader.enable_read_ahead(1).unwrap();

    for expected in &messages {
        assert_message(
            reader.read_with(|buffer| input.read(buffer)).unwrap(),
            expected,
        );
    }
    assert!(input.is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn read_ahead_returns_multiple_frames_from_one_socket_read() {
    let messages = [message(1), message(2), message(129)];
    let bytes: Vec<_> = messages.iter().flat_map(framed).collect();
    let mut reader = FrameReader::new(MAX_FRAME_BYTES).unwrap();
    reader.enable_read_ahead(32 * 1024).unwrap();
    let mut reads = 0;
    assert_message(
        reader
            .read_with(|buffer| {
                reads += 1;
                buffer[..bytes.len()].copy_from_slice(&bytes);
                Ok(bytes.len())
            })
            .unwrap(),
        &messages[0],
    );
    assert_eq!(reads, 1);
    assert_message(
        reader
            .read_with(|_| panic!("second frame is already buffered"))
            .unwrap(),
        &messages[1],
    );

    // Keep an open socket with no incoming bytes to verify receive_frame
    // returns the buffered frame even without socket readability.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let stream = tokio::net::TcpStream::connect(listener.local_addr().unwrap())
        .await
        .unwrap();
    let _peer = listener.accept().unwrap();
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(5), receive_frame(&stream, &mut reader))
            .await
            .unwrap()
            .unwrap(),
        messages[2],
    );
}

#[test]
fn read_ahead_finishes_a_large_frame_before_reading_the_next_frame() {
    let capacity = 287;
    let large = message_with_reason(1, "large frame ".repeat(capacity / 4));
    let following = message(2);
    let first = framed(&large);
    let bytes = [first.as_slice(), &framed(&following)].concat();
    let mut input = Cursor::new(bytes);
    let mut reader = FrameReader::new(large.encoded_len()).unwrap();
    reader.enable_read_ahead(capacity).unwrap();

    let mut reads = 0;
    let progress = reader
        .read_with(|buffer| {
            reads += 1;
            match reads {
                1 => {
                    assert_eq!(buffer.len(), capacity);
                    input.read(buffer)
                }
                2 => Err(io::ErrorKind::Interrupted.into()),
                3 => input.read(&mut buffer[..7]),
                4 => Err(would_block()),
                _ => panic!("unexpected read"),
            }
        })
        .unwrap();
    assert_eq!(progress, ReadProgress::WouldBlock);
    assert_eq!(input.position() as usize, capacity + 7);

    assert_message(
        reader.read_with(|buffer| input.read(buffer)).unwrap(),
        &large,
    );
    assert_eq!(input.position() as usize, first.len());
    assert_message(
        reader.read_with(|buffer| input.read(buffer)).unwrap(),
        &following,
    );
    assert_eq!(input.position() as usize, input.get_ref().len());
}

#[test]
fn read_ahead_poisons_reader_on_a_malformed_buffered_frame() {
    let valid = message(1);
    let frame = framed(&valid);
    // One-byte payload with an illegal protobuf field tag, between valid frames.
    let bytes = [frame.as_slice(), &[0, 0, 0, 1, 0], frame.as_slice()].concat();
    let mut input = bytes.as_slice();
    let mut reader = FrameReader::new(MAX_FRAME_BYTES).unwrap();
    reader.enable_read_ahead(287).unwrap();

    assert_message(
        reader.read_with(|buffer| input.read(buffer)).unwrap(),
        &valid,
    );
    assert!(input.is_empty());
    assert!(matches!(
        reader.read_with(|_| panic!("malformed frame is already buffered")),
        Err(FrameError::Decode(_))
    ));
    assert!(matches!(
        reader.read_with(|_| panic!("read after decode failure")),
        Err(FrameError::Failed)
    ));
}

#[test]
fn read_ahead_distinguishes_clean_eof_from_a_truncated_buffered_frame() {
    let valid = message(1);
    let frame = framed(&valid);
    // EOF immediately after the valid frame, partway through a second header,
    // and partway through a second body.
    for truncated in [0, 2, 6] {
        let bytes = [frame.as_slice(), &frame[..truncated]].concat();
        let mut input = bytes.as_slice();
        let mut reader = FrameReader::new(MAX_FRAME_BYTES).unwrap();
        reader.enable_read_ahead(287).unwrap();

        assert_message(
            reader.read_with(|buffer| input.read(buffer)).unwrap(),
            &valid,
        );
        assert!(input.is_empty());
        let result = reader.read_with(|buffer| input.read(buffer));
        if truncated == 0 {
            assert_eq!(result.unwrap(), ReadProgress::Closed);
            assert_eq!(
                reader
                    .read_with(|_| panic!("read after clean EOF"))
                    .unwrap(),
                ReadProgress::Closed
            );
        } else {
            assert!(matches!(
                result,
                Err(FrameError::Io(error)) if error.kind() == io::ErrorKind::UnexpectedEof
            ));
            assert!(matches!(
                reader.read_with(|_| panic!("read after truncated frame")),
                Err(FrameError::Failed)
            ));
        }
    }
}

#[test]
fn frame_limits_are_validated_before_io_or_encoding() {
    let message = message(1);
    assert!(matches!(
        FrameReader::new(0),
        Err(ConfigError::Zero {
            field: "max_frame_bytes"
        })
    ));
    assert!(matches!(
        OutgoingFrame::encode(&message, 0),
        Err(FrameError::InvalidLimit(ConfigError::Zero {
            field: "max_frame_bytes"
        }))
    ));

    #[cfg(target_pointer_width = "64")]
    for maximum in [u32::MAX as usize + 1, usize::MAX] {
        assert!(matches!(
            FrameReader::new(maximum),
            Err(ConfigError::FrameLengthOutOfRange)
        ));
        assert!(matches!(
            OutgoingFrame::encode(&message, maximum),
            Err(FrameError::InvalidLimit(ConfigError::FrameLengthOutOfRange))
        ));
    }
}

#[test]
fn exact_payload_limit_is_accepted_and_one_byte_less_is_rejected() {
    let message = message(129);
    let bytes = framed(&message);
    let size = message.encoded_len();
    assert!(OutgoingFrame::encode(&message, size).is_ok());
    assert!(matches!(
        OutgoingFrame::encode(&message, size - 1),
        Err(FrameError::TooLarge { size: actual, maximum })
            if actual == size && maximum == size - 1
    ));

    let mut reader = FrameReader::new(size).unwrap();
    let mut input = Cursor::new(&bytes);
    assert_message(
        reader.read_with(|buffer| input.read(buffer)).unwrap(),
        &message,
    );

    let mut reader = FrameReader::new(size - 1).unwrap();
    let mut input = Cursor::new(&bytes);
    assert!(matches!(
        reader.read_with(|buffer| input.read(buffer)),
        Err(FrameError::TooLarge { size: actual, maximum })
            if actual == size && maximum == size - 1
    ));
    // Even though the complete payload was available, none was consumed.
    assert_eq!(input.position(), 4);
    assert!(matches!(
        reader.read_with(|_| panic!("read after oversized frame")),
        Err(FrameError::Failed)
    ));
}

#[test]
fn u32_maximum_length_is_rejected_from_the_prefix_alone() {
    let mut reader = FrameReader::new(MAX_FRAME_BYTES).unwrap();
    let mut input = Cursor::new(u32::MAX.to_be_bytes());
    assert!(matches!(
        reader.read_with(|buffer| input.read(buffer)),
        Err(FrameError::TooLarge { size, maximum: MAX_FRAME_BYTES })
            if size == u32::MAX as usize
    ));
    assert_eq!(input.position(), 4);
}

#[test]
fn malformed_protobuf_poisoning_prevents_consumption_of_the_next_frame() {
    let valid = framed(&message(1));
    for payload in [&[0x00][..], &[0x08, 0x80][..]] {
        let mut bytes = Vec::from(u32::try_from(payload.len()).unwrap().to_be_bytes());
        bytes.extend_from_slice(payload);
        bytes.extend_from_slice(&valid);
        let mut input = Cursor::new(bytes);
        let mut reader = FrameReader::new(MAX_FRAME_BYTES).unwrap();
        assert!(matches!(
            reader.read_with(|buffer| input.read(buffer)),
            Err(FrameError::Decode(_))
        ));
        assert_eq!(input.position(), (4 + payload.len()) as u64);
        assert!(matches!(
            reader.read_with(|_| panic!("read after decode failure")),
            Err(FrameError::Failed)
        ));
    }
}

#[test]
fn every_truncated_header_or_body_is_unexpected_eof_and_poisons_reader() {
    let bytes = framed(&message(129));
    for length in 1..bytes.len() {
        let mut input = Cursor::new(&bytes[..length]);
        let mut reader = FrameReader::new(MAX_FRAME_BYTES).unwrap();
        match reader.read_with(|buffer| input.read(buffer)) {
            Err(FrameError::Io(error)) => assert_eq!(
                error.kind(),
                io::ErrorKind::UnexpectedEof,
                "truncated at {length} bytes"
            ),
            other => panic!("expected truncated frame at {length} bytes, got {other:?}"),
        }
        assert!(matches!(
            reader.read_with(|_| panic!("read after truncated frame")),
            Err(FrameError::Failed)
        ));
    }
}

#[test]
fn fatal_read_error_after_partial_header_is_preserved_and_poisons_reader() {
    let mut reader = FrameReader::new(MAX_FRAME_BYTES).unwrap();
    let mut first = true;
    match reader.read_with(|buffer| {
        if first {
            first = false;
            buffer[..2].copy_from_slice(&[0, 0]);
            Ok(2)
        } else {
            Err(io::Error::new(io::ErrorKind::ConnectionReset, "test reset"))
        }
    }) {
        Err(FrameError::Io(error)) => {
            assert_eq!(error.kind(), io::ErrorKind::ConnectionReset);
            assert_eq!(error.to_string(), "test reset");
        }
        other => panic!("expected connection reset, got {other:?}"),
    }
    assert!(matches!(
        reader.read_with(|_| panic!("read after fatal I/O error")),
        Err(FrameError::Failed)
    ));
}

#[test]
fn zero_length_frame_is_valid_framing_and_envelope_validation_is_separate() {
    let mut input = Cursor::new([0, 0, 0, 0]);
    let mut reader = FrameReader::new(1).unwrap();
    assert_message(
        reader.read_with(|buffer| input.read(buffer)).unwrap(),
        &wire::Message::default(),
    );
    assert_eq!(
        validate_message(&wire::Message::default(), Endpoint::Manager),
        Err(ProtocolError::MissingPayload)
    );

    let mut output = Vec::new();
    let mut frame = OutgoingFrame::encode(&wire::Message::default(), 1).unwrap();
    assert!(matches!(
        frame.write_with(|buffer| output.write(buffer)).unwrap(),
        WriteProgress::Complete
    ));
    assert_eq!(output, [0, 0, 0, 0]);
}

#[test]
fn writer_preserves_partial_progress_across_would_block_and_interrupted() {
    let message = message(129);
    let expected = framed(&message);
    let mut frame = OutgoingFrame::encode(&message, MAX_FRAME_BYTES).unwrap();
    let mut output = Vec::new();
    for offset in 0..expected.len() {
        let mut interrupted = false;
        let mut wrote = false;
        let progress = frame
            .write_with(|buffer| {
                assert_eq!(buffer, &expected[output.len()..]);
                if !interrupted {
                    interrupted = true;
                    return Err(io::ErrorKind::Interrupted.into());
                }
                if wrote {
                    return Err(would_block());
                }
                wrote = true;
                output.push(buffer[0]);
                Ok(1)
            })
            .unwrap();
        assert_eq!(output.len(), offset + 1);
        if offset + 1 < expected.len() {
            assert!(matches!(progress, WriteProgress::WouldBlock));
            assert!(!frame.is_complete());
        } else {
            assert!(matches!(progress, WriteProgress::Complete));
            assert!(frame.is_complete());
        }
    }
    assert_eq!(output, expected);
    assert_eq!(wire::Message::decode(&output[4..]).unwrap(), message);
    assert!(matches!(
        frame
            .write_with(|_| panic!("write after completion"))
            .unwrap(),
        WriteProgress::Complete
    ));
}

#[test]
fn would_block_before_first_write_does_not_advance_frame() {
    let message = message(1);
    let mut frame = OutgoingFrame::encode(&message, MAX_FRAME_BYTES).unwrap();
    assert!(matches!(
        frame.write_with(|_| Err(would_block())).unwrap(),
        WriteProgress::WouldBlock
    ));
    assert!(!frame.is_complete());
    let mut output = Vec::new();
    assert!(matches!(
        frame.write_with(|buffer| output.write(buffer)).unwrap(),
        WriteProgress::Complete
    ));
    assert_eq!(output, framed(&message));
}

#[test]
fn zero_write_or_fatal_error_after_partial_write_poison_frame() {
    for error_kind in [io::ErrorKind::WriteZero, io::ErrorKind::BrokenPipe] {
        let mut frame = OutgoingFrame::encode(&message(1), MAX_FRAME_BYTES).unwrap();
        let mut output = Vec::new();
        match frame.write_with(|buffer| {
            if output.is_empty() {
                output.extend_from_slice(&buffer[..2]);
                Ok(2)
            } else if error_kind == io::ErrorKind::WriteZero {
                Ok(0)
            } else {
                Err(error_kind.into())
            }
        }) {
            Err(FrameError::Io(error)) => assert_eq!(error.kind(), error_kind),
            other => panic!("expected {error_kind:?}, got {other:?}"),
        }
        assert_eq!(output.len(), 2);
        assert!(!frame.is_complete());
        assert!(matches!(
            frame.write_with(|_| panic!("write after fatal I/O error")),
            Err(FrameError::Failed)
        ));
    }
}

fn configure_socket(stream: &TcpStream) {
    let timeout = Some(Duration::from_secs(5));
    stream.set_read_timeout(timeout).unwrap();
    stream.set_write_timeout(timeout).unwrap();
}

fn send_messages(stream: &mut TcpStream, messages: &[wire::Message]) {
    for message in messages {
        let mut frame = OutgoingFrame::encode(message, MAX_FRAME_BYTES).unwrap();
        assert!(matches!(
            frame.write_with(|buffer| stream.write(buffer)).unwrap(),
            WriteProgress::Complete
        ));
    }
}

fn receive_messages(stream: &mut TcpStream, messages: &[wire::Message]) {
    let mut reader = FrameReader::new(MAX_FRAME_BYTES).unwrap();
    for message in messages {
        assert_message(
            reader.read_with(|buffer| stream.read(buffer)).unwrap(),
            message,
        );
    }
}

#[test]
fn multiple_frames_travel_in_both_directions_over_real_tcp() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        configure_socket(&stream);
        // Both peers originate traffic before consuming incoming frames. The
        // deliberately small batch fits socket buffers without timing assumptions.
        send_messages(&mut stream, &[message(101), message(102)]);
        receive_messages(&mut stream, &[message(1), message(2), message(3)]);
    });
    let mut client = TcpStream::connect_timeout(&address, Duration::from_secs(5)).unwrap();
    configure_socket(&client);
    send_messages(&mut client, &[message(1), message(2), message(3)]);
    receive_messages(&mut client, &[message(101), message(102)]);
    server.join().unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn tokio_helpers_exchange_frames_with_an_independent_peer_and_report_eof() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        configure_socket(&stream);
        let mut prefix = [0; 4];
        stream.read_exact(&mut prefix).unwrap();
        let length = u32::from_be_bytes(prefix) as usize;
        assert!(length <= MAX_FRAME_BYTES);
        let mut payload = vec![0; length];
        stream.read_exact(&mut payload).unwrap();
        assert_eq!(
            wire::Message::decode(payload.as_slice()).unwrap(),
            message(1)
        );

        let first = framed(&message(101));
        stream.write_all(&first[..2]).unwrap();
        let mut remaining = first[2..].to_vec();
        remaining.extend_from_slice(&framed(&message(102)));
        stream.write_all(&remaining).unwrap();
    });

    tokio::time::timeout(Duration::from_secs(5), async {
        let stream = tokio::net::TcpStream::connect(address).await.unwrap();
        let mut outgoing = OutgoingFrame::encode(&message(1), MAX_FRAME_BYTES).unwrap();
        send_frame(&stream, &mut outgoing).await.unwrap();
        assert!(outgoing.is_complete());
        let mut reader = FrameReader::new(MAX_FRAME_BYTES).unwrap();
        for sequence in [101, 102] {
            assert_eq!(
                receive_frame(&stream, &mut reader).await.unwrap(),
                message(sequence)
            );
        }
        assert!(matches!(
            receive_frame(&stream, &mut reader).await,
            Err(FrameError::Closed)
        ));
    })
    .await
    .unwrap();
    server.join().unwrap();
}
