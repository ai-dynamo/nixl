# Mirrored receive ring

The key words "MUST", "MUST NOT", "SHOULD", "SHOULD NOT" and "MAY" in this
document are to be interpreted as described in BCP 14 (RFC 2119, RFC 8174)
when, and only when, they appear in all capitals.

The `nixl-store-mirrored-ring` crate provides `DoubleMappedRing`, a Linux
byte ring for receiving from a socket. Its readable bytes and its free window
are always one contiguous address range each, even when they wrap around the
end of the ring. A receiver can therefore hand one buffer to `recv` and parse
one slice, without split reads or copies at the wrap point.

## Layout

A ring of `capacity` bytes owns an address range of `2 * capacity` bytes.
Both halves map the same memfd of `capacity` bytes, so the byte at
`base + i` and the byte at `base + capacity + i` are the same memory.

`DoubleMappedRing::new` builds the range in three steps:

1. It reserves the whole range with one anonymous `PROT_NONE` mapping. The
   kernel picks the address.
2. It maps the memfd read-write and shared over each half of the reservation
   with `MAP_FIXED`. Only pages of the ring's own reservation are replaced, so
   no other thread can claim a part of the range in between.
3. It advises `MADV_DONTFORK` on the whole range. After `new` succeeds, forked
   children do not inherit the ring's mappings. Forking concurrently with
   construction is unsupported.

The memfd carries `F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL`, so every page
of both halves stays backed. The fd is closed before `new` returns. The ring
unmaps the whole range with one `munmap` when it is dropped.

The read position `head` always lies in the first half. The readable bytes
are `base + head .. base + head + len` and the free window starts at
`base + head + len`, so both ranges end inside the second half.

## Project decision: the mapped range is one allocation

Rust requires the memory of a slice to lie within one allocation. Rust has no
rule that says whether two adjacent kernel mappings form one allocation, so a
readable slice that crosses from the first half into the second half relies on
an assumption the language does not state.

Nixl-Store treats the whole range of a ring as one allocation, and code that
uses the ring MAY rely on slices that cross the boundary between the halves.
The reasons are:

- The range comes from one `mmap` call, the reservation, and every pointer
  into the ring is derived from the address that call returned. The `MAP_FIXED`
  mappings only replace pages inside that range; they do not create pointers
  of their own.
- Every page of the range is mapped, readable and writable from the end of
  `new` until the ring is dropped, and the range is never moved or resized.
- The compiler cannot see the mappings. To it, the range is foreign memory
  behind one pointer, like any other buffer obtained from `mmap`.

Without this decision the ring would only be useful with two slices at the
wrap point, which removes the reason for mapping the memory twice.

The decision comes with the following rules for code that uses the ring:

- Code MUST NOT create a `&mut` reference to any part of the range. Writes go
  through the raw pointer of the free window only.
- Code MUST NOT write to the readable bytes, through either half, while a
  readable slice is borrowed. Writes stay inside the free window, which never
  shares memory with the readable bytes, because `len + free == capacity`.
- Code MUST finish a write into the free window before it calls `produce` and
  before it drops the ring.

The test `readable_slice_spans_both_mappings_at_full_capacity` checks a full
ring whose readable slice crosses the boundary. If a future Rust release
states a rule that contradicts this decision, the decision MUST be revisited.
