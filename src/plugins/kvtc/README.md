<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# KVTC backend

KVTC performs lossy, model-calibrated compression and decompression of KV-cache data between
CUDA VRAM buffers on the same device. Use the local agent name as the transfer target and select
KVTC explicitly via `opts.backends`. WRITE compresses the local (plain) descriptors into the
remote (packed) descriptors; READ decompresses the remote descriptors into the local ones.

## Dependencies

- A CUDA toolkit.
- kvtc_opt with its C API (`kvtc_opt.h`, `libkvtc_gpu.so`).

## Build

Meson builds the shared plugin when `-Dkvtc_opt_path` names a kvtc_opt source root or
installation prefix. KVTC cannot be linked statically.

```bash
meson setup build -Dkvtc_opt_path=/path/to/kvtc_opt
meson compile -C build
```

## Backend parameters

Pass these to `createBackend`:

| Key | Meaning | Default |
|---|---|---|
| `kvtc_config_path` | rank-selection JSON that names the key and value calibrations | required |
| `rank_id` | rank to load from that JSON | required |
| `cuda_device` | CUDA device | `0` |
| `block_size` | token rows per block, `T` | `256` |
| `cuda_stream` | stream to borrow, as a decimal handle; `0` is the legacy default stream | owned stream |

A borrowed stream must stay alive until the backend is destroyed. KVTC uses one stream per
backend instance.

`getBackendParams` reports `cuda_stream`, `decoded_block_bytes`, `compressed_block_bytes`,
`alignment_bytes` (2), `granularity_bytes` (one row group, see below) and
`supported_ops=compress_lossy,decompress_lossy`.

## Data layout

A KV buffer is a whole number of blocks. A block is
`[K plane: T rows x N features][V plane: T rows x N features]` in BF16, or only the V plane when
the key calibration is null. `N` and the number of sink tokens come from the calibration.

A row group is `g` rows, where `g` is the smallest divisor of `T` that is at least the number of
sink tokens (at least 1). `granularity_bytes` is one row group, `g x 2N` bytes.

## Transfer options

Use `customParam` at request preparation (`createXferReq` or `makeXferReq`). The blob consists of
`key=value` records separated by LF; one trailing LF is optional. Values are decimal, or
hexadecimal with a `0x` prefix. Unknown keys, repeated keys and malformed values give
`NIXL_ERR_INVALID_PARAM`.

| Key | Meaning | Default |
|---|---|---|
| `batch_seq_offset` | sequence position of the first row at `base_addr` | `0` |
| `base_addr` | start address of the KV buffer on the local (plain) side | absent |

- Without `base_addr`, every descriptor must be exactly one block and its first row is at
  `batch_seq_offset`.
- With `base_addr`, a descriptor is any whole number of row groups of the buffer, at a
  row-group offset from `base_addr`. Its rows take their positions and planes from that offset,
  so a buffer can be transferred in chunks, as the operations runtime does.

The operations runtime cuts a descriptor that is larger than one of its slots (32 MiB) into
chunks. Such a descriptor, a single block of that size included, needs `base_addr`.

Local and remote descriptors have equal lengths. The packed descriptor holds the compressed
bytes at its start; `getXferTotalBytes` (or the transfer telemetry) reports how many. They never
exceed the plain length.

Compression leaves the source unchanged. Decompression must use the calibration, `block_size`,
`batch_seq_offset` and chunk boundaries that were used for compression, with `base_addr` taken
on its own side, and data written with `base_addr` must be read with it.

```cpp
nixl_opt_args_t opts{};
opts.backends = {kvtc};
opts.customParam = "base_addr=" + std::to_string(buffer_addr) + "\nbatch_seq_offset=100\n";
```

## Packed format

With `base_addr` the packed descriptor starts with a 32-byte little-endian header, followed by
one kvtc blob per run of rows inside one plane of one block. Without `base_addr` it holds the
blobs only.

| Offset | Field | Value |
|---|---|---|
| 0 | `magic` (u32) | `NXKV` |
| 4 | `version` (u16) | 1 |
| 6 | `planes` (u16) | 1 or 2 |
| 8 | `calibration` (u64) | fingerprint of `N`, sink tokens, `T`, planes and blob sizes |
| 16 | `seqOffset` (u32) | sequence position of the first row |
| 20 | `rowInBlock` (u32) | plane x `T` + row of the first row |
| 24 | `plainBytes` (u64) | plain length |

A decode with `base_addr` compares the header with the one it expects before it writes
anything. It reads the header when the request is posted, so the packed bytes must be complete
by then. The fingerprint covers the calibration's shape, not its weights.

## Errors

| Situation | Status |
|---|---|
| Bad parameter, or a descriptor that is not valid for the layout | `NIXL_ERR_INVALID_PARAM` at request preparation |
| The header differs from the expected one | `NIXL_ERR_MISMATCH` when the decode is posted |
| CUDA or kvtc_opt failure | `NIXL_ERR_BACKEND` |

Backend creation fails when a row group cannot hold the header and its compressed rows.
