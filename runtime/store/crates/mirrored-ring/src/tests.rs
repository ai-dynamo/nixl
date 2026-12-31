// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::time::Duration;

use super::DoubleMappedRing;

struct SocketPair {
    transport: UnixStream,
    peer: UnixStream,
}

impl SocketPair {
    fn new() -> Self {
        let (transport, peer) = UnixStream::pair().unwrap();
        let timeout = Some(Duration::from_secs(2));
        transport.set_read_timeout(timeout).unwrap();
        peer.set_write_timeout(timeout).unwrap();
        Self { transport, peer }
    }

    fn push(&mut self, ring: &mut DoubleMappedRing, input: &[u8]) {
        for chunk in input.chunks(1024) {
            let (window, available) = ring.writable_window();
            assert!(available >= chunk.len());
            self.peer.write_all(chunk).unwrap();
            // SAFETY: The live socket owns this fd. The ring owns the
            // writable mapping and the count fits its current window.
            let received = unsafe {
                libc::recv(
                    self.transport.as_raw_fd(),
                    window.cast(),
                    chunk.len(),
                    libc::MSG_WAITALL,
                )
            };
            assert_eq!(
                received,
                chunk.len() as isize,
                "recv: {}",
                io::Error::last_os_error()
            );
            ring.produce(chunk.len());
        }
    }
}

fn test_bytes(len: usize) -> Vec<u8> {
    (0..len).map(|index| (index % 251) as u8).collect()
}

fn readable_without_wrap(ring: &DoubleMappedRing) -> &[u8] {
    assert!(ring.len() <= ring.capacity() - ring.head);
    // SAFETY: The assertion keeps the slice within the first mapping. Test
    // writes complete synchronously and the returned borrow prevents new writes.
    unsafe { ring.readable_slice() }
}

#[test]
fn all_bytes_of_a_non_power_of_two_capacity_are_usable_in_fifo_order() {
    let capacity = 3 * rustix::param::page_size();
    let mut ring = DoubleMappedRing::new(capacity).unwrap();
    let mut sockets = SocketPair::new();
    let data = test_bytes(capacity);

    assert_eq!(ring.capacity(), capacity);
    assert!(ring.is_empty());
    assert!(readable_without_wrap(&ring).is_empty());
    assert_eq!(ring.writable_window().1, capacity);

    sockets.push(&mut ring, &data);
    assert_eq!(ring.len(), capacity);
    assert!(!ring.is_empty());
    assert_eq!(ring.writable_window().1, 0);
    assert_eq!(readable_without_wrap(&ring), data.as_slice());

    let consumed = capacity / 2;
    ring.consume(consumed);
    assert_eq!(readable_without_wrap(&ring), &data[consumed..]);
    ring.consume(capacity - consumed);
    assert_eq!(ring.len(), 0);
    assert!(ring.is_empty());
    assert_eq!(ring.writable_window().1, capacity);
}

#[test]
fn socket_receive_crosses_the_mirror_boundary() {
    let capacity = rustix::param::page_size();
    let mut ring = DoubleMappedRing::new(capacity).unwrap();
    let mut sockets = SocketPair::new();

    let before_wrap = test_bytes(capacity - 5);
    let consumed = before_wrap.len() - 3;
    sockets.push(&mut ring, &before_wrap);
    ring.consume(consumed);
    assert_eq!(readable_without_wrap(&ring), &before_wrap[consumed..]);

    // One recv writes five bytes before the boundary and the rest through
    // the mirror.
    let after_wrap = b"abcdefghijklmnop";
    assert_eq!(ring.writable_window().1, capacity - 3);
    sockets.push(&mut ring, after_wrap);
    // The next free window starts in the second mapping.
    let extra = b"tail";
    sockets.push(&mut ring, extra);
    assert_eq!(ring.len(), 3 + after_wrap.len() + extra.len());

    // After advancing through the boundary, the same bytes can be read at
    // the beginning of the first mapping.
    ring.consume(3 + 5);
    let (received, extra_received) = readable_without_wrap(&ring).split_at(after_wrap.len() - 5);
    assert_eq!(received, &after_wrap[5..]);
    assert_eq!(extra_received, extra);

    // Fill the ring again and leave one byte at the end of the first mapping.
    let refill = test_bytes(capacity);
    let available = capacity - ring.len();
    sockets.push(&mut ring, &refill[..available]);
    ring.consume(capacity - 1);
    sockets.push(&mut ring, b"new");

    // Consuming two bytes crosses the boundary and leaves a nonzero head.
    ring.consume(2);
    assert_eq!(readable_without_wrap(&ring), b"ew");
    ring.consume(2);
    assert!(ring.is_empty());
    sockets.push(&mut ring, &refill);
    assert_eq!(readable_without_wrap(&ring), refill.as_slice());
}

#[test]
fn readable_slice_spans_both_mappings_at_full_capacity() {
    let capacity = rustix::param::page_size();
    let mut ring = DoubleMappedRing::new(capacity).unwrap();
    let mut sockets = SocketPair::new();
    let base = ring.mapping.base.cast_const();
    let data = test_bytes(capacity);

    sockets.push(&mut ring, &data[..capacity - 1]);
    ring.consume(capacity - 2);
    sockets.push(&mut ring, &data[1..]);

    // SAFETY: All raw writes have finished and the borrow prevents new ones.
    // The mapped range is one allocation by project decision.
    let actual = unsafe { ring.readable_slice() };
    assert_eq!(actual.as_ptr(), base.wrapping_add(capacity - 2));
    assert_eq!(actual.len(), capacity);
    assert_eq!(actual[0], data[capacity - 2]);
    assert_eq!(&actual[1..], &data[1..]);
}

#[test]
fn rejects_invalid_capacities() {
    let page = rustix::param::page_size();
    for invalid in [
        0,
        page + 1,
        usize::MAX / 4 + 1, // The doubled size exceeds isize::MAX.
        usize::MAX / 2 + 1, // Doubling overflows usize.
    ] {
        assert_eq!(
            DoubleMappedRing::new(invalid).err().unwrap().kind(),
            io::ErrorKind::InvalidInput
        );
    }
}

#[test]
fn empty_advances_leave_the_ring_unchanged() {
    let page = rustix::param::page_size();
    let mut ring = DoubleMappedRing::new(page).unwrap();
    let mut sockets = SocketPair::new();
    ring.consume(0);
    ring.produce(0);
    assert!(ring.is_empty());
    assert_eq!(ring.writable_window().1, page);

    let data = b"payload";
    sockets.push(&mut ring, data);
    ring.consume(0);
    ring.produce(0);
    assert_eq!(ring.writable_window().1, page - data.len());
    assert_eq!(readable_without_wrap(&ring), data);
}

#[test]
#[should_panic(expected = "cannot consume 8 bytes from a readable window of 7")]
fn consuming_past_the_readable_window_panics() {
    let mut ring = DoubleMappedRing::new(rustix::param::page_size()).unwrap();
    SocketPair::new().push(&mut ring, b"payload");
    ring.consume(8);
}

#[test]
#[should_panic(expected = "cannot produce")]
fn producing_past_the_writable_window_panics() {
    let page = rustix::param::page_size();
    let mut ring = DoubleMappedRing::new(page).unwrap();
    SocketPair::new().push(&mut ring, b"payload");
    ring.produce(page - 7 + 1);
}

/// The `VmFlags` of the mapping that holds `address`, from `/proc/self/smaps`.
fn vm_flags(address: usize) -> Vec<String> {
    let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
    let mut inside = false;
    for line in smaps.lines() {
        if let Some((start, end)) = line
            .split_whitespace()
            .next()
            .and_then(|range| range.split_once('-'))
            && let (Ok(start), Ok(end)) = (
                usize::from_str_radix(start, 16),
                usize::from_str_radix(end, 16),
            )
        {
            inside = start <= address && address < end;
        }
        if inside && let Some(flags) = line.strip_prefix("VmFlags:") {
            return flags.split_whitespace().map(str::to_owned).collect();
        }
    }
    panic!("no mapping holds {address:#x}");
}

#[test]
fn both_mappings_are_excluded_from_fork() {
    let capacity = rustix::param::page_size();
    let ring = DoubleMappedRing::new(capacity).unwrap();
    let base = ring.mapping.base as usize;
    for address in [base, base + capacity] {
        let flags = vm_flags(address);
        assert!(flags.iter().any(|flag| flag == "dc"), "{flags:?}");
        assert!(flags.iter().any(|flag| flag == "sh"), "{flags:?}");
    }
}

#[test]
fn creation_succeeds_while_other_threads_map_memory() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let page = rustix::param::page_size();
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    // SAFETY: A fresh kernel-chosen mapping aliases no Rust
                    // object and is unmapped before the next iteration.
                    unsafe {
                        let churn = rustix::mm::mmap_anonymous(
                            std::ptr::null_mut(),
                            page,
                            rustix::mm::ProtFlags::READ,
                            rustix::mm::MapFlags::PRIVATE,
                        )
                        .unwrap();
                        rustix::mm::munmap(churn, page).unwrap();
                    }
                }
            });
        }
        let creators: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    for _ in 0..500 {
                        DoubleMappedRing::new(page).unwrap();
                    }
                })
            })
            .collect();
        let creator_results: Vec<_> = creators.into_iter().map(|creator| creator.join()).collect();
        stop.store(true, Ordering::Relaxed);
        for result in creator_results {
            result.unwrap();
        }
    });
}
