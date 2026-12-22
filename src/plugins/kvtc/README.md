<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# KVTC backend

KVTC performs lossy, model-calibrated compression and decompression of KV-cache data. Use the
local agent name as the transfer target and select KVTC explicitly via `opts.backends`. WRITE
compresses the local (plain) descriptors into the remote (packed) descriptors; READ decompresses
the remote descriptors into the local ones.

GPU compression uses CUDA VRAM for WRITE and READ. With `compressor=cpu`, WRITE synchronously
compresses DRAM into DRAM. READ uses GPU decompression: compressed pageable DRAM is first copied
to a VRAM bounce buffer, then decoded directly into CUDA-pinned DRAM. CPU decompression is not
supported.

## Dependencies

- A CUDA toolkit.
- kvtc_opt with its C API (`kvtc_opt.h`, `libkvtc_gpu.so`).
- For CPU compression, a kvtc CPU build (`codec.h`, `libkvtc_cpu.so`).

## Build

Meson builds the shared plugin when `-Dkvtc_opt_path` names a kvtc_opt source root or
installation prefix. KVTC cannot be linked statically.

```bash
meson setup build -Dkvtc_opt_path=/path/to/kvtc_opt
meson compile -C build
```

When `kvtc_opt_path` is a source tree, build the optional CPU library before configuring NIXL:

```bash
meson setup /path/to/kvtc_opt/cpu/build /path/to/kvtc_opt/cpu -Dtests=disabled
meson compile -C /path/to/kvtc_opt/cpu/build
```

## Backend parameters

Pass these to `createBackend`:

| Key | Meaning | Default |
|---|---|---|
| `kvtc_config_path` | rank-selection JSON that names the key and value calibrations | required |
| `rank_id` | rank to load from that JSON | required |
| `compressor` | compression implementation: `gpu` or `cpu` | `gpu` |
| `cuda_device` | CUDA device | `0` |
| `block_size` | token rows per block, `T` | `256` |
| `decode_batch_size` | maximum number of whole VRAM blocks per batched decode, 1–16 | `8` |
| `cuda_stream` | stream to borrow, as a decimal handle; `0` is the legacy default stream | owned stream |
| `kv_layout` | block layout in memory: `layer_major` or `token_major` (see Data layout) | `layer_major` |

A borrowed stream must stay alive until the backend is destroyed. KVTC uses one stream per
backend instance.

`getBackendParams` reports `cuda_stream`, `decoded_block_bytes`, `compressed_block_bytes`,
`alignment_bytes`, `granularity_bytes` (one row group, see below), and
`supported_ops=compress_lossy,decompress_lossy`.

## Data layout

A KV buffer is a whole number of blocks. A block is
`[K plane: T rows x N features][V plane: T rows x N features]` in BF16, or only the V plane when
the key calibration is null. A row is one token: its features of every layer, so `N` is layers x
KV heads x head dimension. `N` and the number of sink tokens come from the calibration.

With `kv_layout=layer_major` each plane of a block is `[layers][T rows][N / layers]` instead:
all tokens of one layer, then the next layer. The layer count is read from `input_layout.json`
inside the calibration archives. Legacy archives without that member can only use
`token_major`; currently one full token per codec row is required. Descriptors, the base range,
and the packed format are unchanged: offsets index the token-major view of the buffer, and the
plugin gathers a segment's rows from every layer before encoding and scatters them back after
decoding. A chunk then reads and writes memory outside its own byte range, inside the blocks it
covers. Both GPU and CPU compression support this layout.

For split blocks, decoding must read the compressed bytes from outside the destination block.
The GDS/GDS_MT VRAM storage path uses one complete block per stored chunk automatically:
KVTC provides the write buffers. Each stored plane starts at codec position zero and uses
the calibration's configured sink count. The pool address and `batch_seq_offset` do not affect
stored blocks, so they can be read into different pages. On read, KVTC gathers compressed bytes
before borrowing a contiguous run of destination blocks as decoder scratch. It scatters decoded
planes back into the same blocks, delaying writes to the scratch span until decoding is done.
Gaps between ready blocks aren't used or waited on. A transfer between two peers lands each
chunk's compressed bytes in that chunk's range of the destination, so there `layer_major` is
only correct when every chunk is a whole number of blocks.

A row group is `g` rows, where `g` is the smallest divisor of `T` that is at least the number of
sink tokens (at least 1). `granularity_bytes` is one row group, `g x 2N` bytes.
Outside whole-block file I/O, only a segment whose sequence position is zero uses the
calibration's sink count. Every later segment uses a shared zero-sink view of the same
calibration. Since segments begin on row-group boundaries and `g` is at least the sink count,
a segment always contains either all sink rows or none of them.

## Transfer options

Use `customParam` at request preparation (`createXferReq` or `makeXferReq`). The blob consists of
`key=value` records separated by LF; one trailing LF is optional. Values are decimal, or
hexadecimal with a `0x` prefix. Unknown keys, repeated keys and malformed values give
`NIXL_ERR_INVALID_PARAM`.

| Key | Meaning | Default |
|---|---|---|
| `batch_seq_offset` | sequence position of the first row at `base_addr` | `0` |
| `base_addr` | start address of the KV buffer on the local (plain) side | absent |
| `base_len` | byte length of the full KV buffer beginning at `base_addr` | absent |

- Without `base_addr`, every descriptor must be exactly one block and its first row is at
  `batch_seq_offset`.
- `base_addr` and `base_len` must be supplied together. With them, a descriptor is any whole
  number of row groups of the buffer, at a
  row-group offset from `base_addr`. Its rows take their positions and planes from that offset,
  so a buffer can be transferred in chunks, as the operations runtime does.

The operations runtime cuts a descriptor that is larger than one of its slots (32 MiB) into
chunks. Such a descriptor, a single block of that size included, needs `base_addr`.

Local and remote descriptors have equal lengths. The packed descriptor holds the compressed
bytes at its start, never more than the plain length. To learn how many, create the request with
`trackFlags` including `NIXL_XFER_TRACK_SUCCESSES` and read the events from
`getXferStatus(request, events)`: each WRITE descriptor's event carries
`xferEntryEventDataCompression::compressedSize`. Descriptors of one request finish together, so
they share its status. Transfer telemetry counts plain bytes.

Compression leaves the source unchanged. Decompression must use the calibration, `block_size`,
`batch_seq_offset` and chunk boundaries that were used for compression, with the base range
taken on its own side, and data written with a base range must be read with one.

```cpp
nixl_opt_args_t opts{};
opts.backends = {kvtc};
opts.customParam = "base_addr=" + std::to_string(buffer_addr) +
    "\nbase_len=" + std::to_string(buffer_bytes) + "\nbatch_seq_offset=100\n";
```

## Packed format

The packed descriptor contains one kvtc blob per run of rows inside one plane of one block.
The blobs are stored back to back without additional KVTC metadata. The destination descriptor
and transfer options determine the same runs during decompression.

## Errors

| Situation | Status |
|---|---|
| Bad parameter, or a descriptor that is not valid for the layout | `NIXL_ERR_INVALID_PARAM` at request preparation |
| CUDA or kvtc_opt failure | `NIXL_ERR_BACKEND` |

Backend creation fails when a row group's compressed blobs cannot fit in the plain row group.
