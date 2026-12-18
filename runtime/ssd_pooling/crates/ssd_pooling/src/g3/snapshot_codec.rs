// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Bounded incremental Zstandard encoding and decoding.

use std::io;

use zstd::stream::raw::{CParameter, DParameter, Decoder, Encoder, Operation, OutBuffer};

const BUFFER_BYTES: usize = 128 * 1024;
const ENCODER_WINDOW_LOG: u32 = 20;
const DECODER_WINDOW_LOG: u32 = 23;

/// A streaming encoder that consumes owned chunks independently of the Agent state.
pub(super) struct SnapshotEncoder {
    encoder: Encoder<'static>,
}

impl SnapshotEncoder {
    pub fn new() -> io::Result<Self> {
        let mut encoder = Encoder::new(1)?;
        encoder.set_parameter(CParameter::WindowLog(ENCODER_WINDOW_LOG))?;
        Ok(Self { encoder })
    }

    /// Encode one chunk; output is bounded by the caller's 256-record capture chunk.
    pub fn push(&mut self, mut input: &[u8]) -> io::Result<Vec<u8>> {
        if input.len() > 256 * 576 {
            return Err(io::Error::other("snapshot input chunk too large"));
        }
        let mut result = Vec::new();
        let mut buffer = vec![0; BUFFER_BYTES];
        while !input.is_empty() {
            let status = self.encoder.run_on_buffers(input, &mut buffer)?;
            if status.bytes_read == 0 && status.bytes_written == 0 {
                return Err(io::Error::other("snapshot encoder made no progress"));
            }
            result.extend_from_slice(&buffer[..status.bytes_written]);
            input = &input[status.bytes_read..];
        }
        Ok(result)
    }

    /// Finish exactly one frame.
    pub fn finish(mut self) -> io::Result<Vec<u8>> {
        let mut result = Vec::new();
        let mut buffer = vec![0; BUFFER_BYTES];
        loop {
            let mut output = OutBuffer::around(buffer.as_mut_slice());
            let remaining = self.encoder.finish(&mut output, false)?;
            let written = output.pos();
            result.extend_from_slice(&buffer[..written]);
            if remaining == 0 {
                return Ok(result);
            }
        }
    }
}

/// Streaming decoder with an exact single-frame and output limit.
pub(super) struct SnapshotDecoder {
    decoder: Decoder<'static>,
    remaining_output: u64,
    finished: bool,
}

impl SnapshotDecoder {
    pub fn new(decoded_len: u64) -> io::Result<Self> {
        let mut decoder = Decoder::new()?;
        decoder.set_parameter(DParameter::WindowLogMax(DECODER_WINDOW_LOG))?;
        Ok(Self {
            decoder,
            remaining_output: decoded_len,
            finished: false,
        })
    }

    /// Decode one bounded step and return its consumed input and output bytes.
    pub fn step(&mut self, input: &[u8]) -> io::Result<(usize, Vec<u8>)> {
        if self.finished {
            return if input.is_empty() {
                Ok((0, Vec::new()))
            } else {
                Err(io::Error::other("trailing snapshot frame data"))
            };
        }
        let mut buffer = vec![0; BUFFER_BYTES];
        let status = self.decoder.run_on_buffers(input, &mut buffer)?;
        self.remaining_output = self
            .remaining_output
            .checked_sub(status.bytes_written as u64)
            .ok_or_else(|| io::Error::other("snapshot output exceeds declared length"))?;
        buffer.truncate(status.bytes_written);
        if status.remaining == 0 {
            self.finished = true;
            if status.bytes_read != input.len() {
                return Err(io::Error::other("trailing snapshot frame data"));
            }
        } else if !input.is_empty() && status.bytes_read == 0 && status.bytes_written == 0 {
            return Err(io::Error::other("snapshot decoder made no progress"));
        }
        Ok((status.bytes_read, buffer))
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    pub fn finish(self) -> io::Result<()> {
        if self.finished && self.remaining_output == 0 {
            Ok(())
        } else {
            Err(io::Error::other("incomplete snapshot frame"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_roundtrip_and_reject_trailing_data() {
        let input = vec![42; 147456];
        let mut encoder = SnapshotEncoder::new().unwrap();
        let mut encoded = encoder.push(&input[..50000]).unwrap();
        encoded.extend(encoder.push(&input[50000..]).unwrap());
        encoded.extend(encoder.finish().unwrap());
        let mut decoder = SnapshotDecoder::new(input.len() as u64).unwrap();
        let mut decoded = Vec::new();
        let mut remaining = encoded.as_slice();
        while !remaining.is_empty() {
            let (consumed, output) = decoder.step(remaining).unwrap();
            assert!(consumed != 0 || !output.is_empty());
            decoded.extend(output);
            remaining = &remaining[consumed..];
        }
        decoder.finish().unwrap();
        assert_eq!(decoded, input);
        encoded.push(0);
        let mut decoder = SnapshotDecoder::new(input.len() as u64).unwrap();
        let mut remaining = encoded.as_slice();
        loop {
            match decoder.step(remaining) {
                Err(_) => break,
                Ok((consumed, _)) if consumed != 0 => remaining = &remaining[consumed..],
                Ok(_) => panic!("trailing data was accepted"),
            }
        }
    }
    #[test]
    fn tiny_input_chunks_and_large_output() {
        let input = vec![b'a'; 2 * 1024 * 1024];
        let mut encoder = SnapshotEncoder::new().unwrap();
        let mut encoded = Vec::new();
        for chunk in input.chunks(256 * 576) {
            encoded.extend(encoder.push(chunk).unwrap());
        }
        encoded.extend(encoder.finish().unwrap());
        let mut decoder = SnapshotDecoder::new(input.len() as u64).unwrap();
        let mut decoded = Vec::new();
        for chunk in encoded.chunks(3) {
            let mut remaining = chunk;
            while !remaining.is_empty() {
                let (consumed, output) = decoder.step(remaining).unwrap();
                assert!(consumed != 0 || !output.is_empty());
                decoded.extend(output);
                remaining = &remaining[consumed..];
            }
        }
        while !decoder.is_finished() {
            let (consumed, output) = decoder.step(&[]).unwrap();
            assert_eq!(consumed, 0);
            assert!(!output.is_empty(), "decoder stalled");
            decoded.extend(output);
        }
        decoder.finish().unwrap();
        assert_eq!(decoded, input);
    }
}
