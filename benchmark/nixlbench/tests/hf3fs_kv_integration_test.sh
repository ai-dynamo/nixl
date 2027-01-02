#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -eu

# Opt in with a dedicated table. The backend leaves objects for eviction.
if [[ -z "${NIXLBENCH_HF3FS_KV_LAUNCHER:-}" && -z "${NIXLBENCH_HF3FS_KV_TABLE:-}" ]]; then
    exit 77
fi
threads=2
bench=("$@" --backend HF3FS_KV --check_consistency
       --hf3fs_kv_launcher_path "${NIXLBENCH_HF3FS_KV_LAUNCHER:?}"
       --hf3fs_kv_table "${NIXLBENCH_HF3FS_KV_TABLE:?}"
       --hf3fs_kv_batch_size 2 --hf3fs_kv_thread_count 2
       --start_block_size 32768 --max_block_size 65536 --total_buffer_size 2097152
       --start_batch_size 1 --max_batch_size 4 --num_threads "$threads" --pipeline_depth 1
       --warmup_iter 0 --randomize_location_mode blockaligned)

for registration in --prepared_xfer --reregister_mem; do
    "${bench[@]}" --op_type READ --num_iter 8 "$registration"
    # Avoid rounding up to multiple writes per thread. Each batch repeat gets fresh keys.
    "${bench[@]}" --op_type WRITE --num_iter "$threads" --large_blk_iter_ftr 1 \
        --batch_repeat 4 "$registration"
    "${bench[@]}" --op_type QUERY --num_iter 8 "$registration"
done
