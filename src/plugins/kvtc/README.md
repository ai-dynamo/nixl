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
| `cuda_stream` | stream to borrow, as a decimal handle; `0` is the legacy default stream | owned stream |

A borrowed stream must stay alive until the backend is destroyed. KVTC uses one stream per
backend instance.

`getBackendParams` reports `cuda_stream`, `decoded_block_bytes`, `compressed_block_bytes`,
`alignment_bytes`, `granularity_bytes` (one row group, see below), and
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

The packed descriptor contains one kvtc blob per run of rows inside one plane of one block.
The blobs are stored back to back without additional KVTC metadata. The destination descriptor
and transfer options determine the same runs during decompression.

## Errors

| Situation | Status |
|---|---|
| Bad parameter, or a descriptor that is not valid for the layout | `NIXL_ERR_INVALID_PARAM` at request preparation |
| CUDA or kvtc_opt failure | `NIXL_ERR_BACKEND` |

Backend creation fails when a row group's compressed blobs cannot fit in the plain row group.
