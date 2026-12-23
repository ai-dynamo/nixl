# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark retrieval of KVTC-compressed KV blocks from file storage.

GPU compression uses GDS_MT and VRAM. CPU compression uses POSIX and pinned DRAM;
decompression still runs on the GPU.

Example:
  NIXL_GDS_TEST_DIR=/path/to/gds/filesystem \
  python runtime/ops/examples/service_kvtc_example.py \
      --kvtc-config /path/to/serving.json

Add ``--check`` to run one correctness round trip instead of the retrieval
benchmark.

  python runtime/ops/examples/service_kvtc_example.py \
    --kvtc-config /path/to/serving.json --compressor cpu --check
"""

import argparse
import os
import statistics
import tempfile
import time
from contextlib import ExitStack

import torch
from nixl import (
    backendSpecificCfg,
    nixl_agent,
    nixl_agent_config,
    nixl_operations_agent,
    nixl_operations_agent_config,
    nixl_thread_sync_t,
    opCompressLossless,
    opCompressLossy,
    opDecompressLossless,
    opDecompressLossy,
    opElement,
    opXfer,
)

# One storage header plus its payload-alignment padding.
STORAGE_OVERHEAD = 16 * 1024


def transfer(operations, direction, local, stored, peer, steps):
    request = operations.initialize_xfer(direction, local, stored, peer, ops=steps)
    try:
        start = time.perf_counter_ns()
        status = operations.transfer(request)
        while status == "PROC":
            time.sleep(0.001)
            status = operations.check_xfer_state(request)
        if status != "DONE":
            raise RuntimeError(f"KVTC {direction.lower()} failed: {status}")
        telemetry = operations.get_xfer_telemetry(request)
        elapsed_us = (time.perf_counter_ns() - start) / 1_000
        return (
            telemetry.totalBytes if telemetry is not None else None,
            elapsed_us,
        )
    finally:
        request.release()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kvtc-config", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rank-id", default="pp000_tp000")
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--batch-seq-offset", type=int, default=0)
    parser.add_argument("--compressor", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument(
        "--kv-layout",
        choices=("token_major", "layer_major"),
        default="layer_major",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="run one correctness round trip instead of the retrieval benchmark",
    )
    parser.add_argument(
        "--chunk-tokens",
        type=int,
        default=256,
        help="number of KV tokens in the --check round trip",
    )
    parser.add_argument(
        "--blocks",
        type=int,
        nargs="+",
        default=[20, 40, 80, 160],
        help="KV-cache block counts to benchmark",
    )
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--decode-batch-size", type=int, choices=range(1, 17), default=8)
    parser.add_argument("--gds-backend", choices=("GDS", "GDS_MT"), default="GDS_MT")
    parser.add_argument("--gds-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--compare",
        action="store_true",
        help=(
            "also benchmark retrieval without compression; GPU mode additionally "
            "benchmarks lossless NVCOMP and the FAKE identity codec, which isolates "
            "operations-agent overhead from codec cost"
        ),
    )
    parser.add_argument(
        "--single-desc",
        action="store_true",
        help="represent all blocks with one contiguous descriptor",
    )
    parser.add_argument(
        "--file-directory",
        help=(
            "storage directory; defaults to NIXL_GDS_TEST_DIR for GPU or the "
            "system temporary directory for CPU"
        ),
    )
    args = parser.parse_args()
    if args.device < 0:
        parser.error("--device must be non-negative")
    if args.block_size <= 0:
        parser.error("--block-size must be positive")
    if args.batch_seq_offset < 0:
        parser.error("--batch-seq-offset must be non-negative")
    if args.chunk_tokens <= 0:
        parser.error("--chunk-tokens must be positive")
    if args.check and args.chunk_tokens % args.block_size:
        parser.error("--chunk-tokens must be a multiple of --block-size")
    if any(blocks <= 0 for blocks in args.blocks):
        parser.error("--blocks values must be positive")
    if args.iterations <= 0 or args.warmups < 0:
        parser.error("--iterations must be positive and --warmups non-negative")
    if args.gds_threads <= 0:
        parser.error("--gds-threads must be positive")
    if not args.rank_id:
        parser.error("--rank-id must not be empty")
    return args


def make_runtime(args):
    torch.cuda.set_device(args.device)
    agent = nixl_agent(
        "KVTC-Storage",
        nixl_agent_config(
            backends=[],
            enable_prog_thread=True,
            capture_telemetry=True,
            sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_RW,
        ),
    )
    # The operations agent always owns a VRAM payload pool. GDS_MT registers that
    # pool in CPU mode; the actual file transfers below still use POSIX.
    gds = args.gds_backend if args.compressor == "gpu" else "GDS_MT"
    agent.create_backend(gds, {"thread_count": str(args.gds_threads)} if gds == "GDS_MT" else {})
    storage_backend = gds if args.compressor == "gpu" else "POSIX"
    if storage_backend != gds:
        agent.create_backend(storage_backend)
    codec_backends = ["KVTC"]
    if args.compare and args.compressor == "gpu":
        agent.create_backend("NVCOMP")
        codec_backends.append("NVCOMP")
        agent.create_backend("FAKE")
        codec_backends.append("FAKE")
    agent.create_backend(
        "KVTC",
        {
            "kvtc_config_path": args.kvtc_config,
            "cuda_device": str(args.device),
            "rank_id": args.rank_id,
            "block_size": str(args.block_size),
            "decode_batch_size": str(args.decode_batch_size),
            "compressor": args.compressor,
            "kv_layout": args.kv_layout,
        },
    )
    operations = nixl_operations_agent(
        nixl_operations_agent_config(
            agent=agent,
            enable_prog_thread=True,
            backends=codec_backends,
            capture_telemetry=True,
        )
    )
    return agent, operations, storage_backend


def run_check(args, file_directory):
    agent, operations, storage_backend = make_runtime(args)
    backend_params = agent.get_backend_params("KVTC")
    decoded_block_bytes = int(backend_params["decoded_block_bytes"])
    compressed_block_bytes = int(backend_params["compressed_block_bytes"])
    if decoded_block_bytes % torch.bfloat16.itemsize:
        raise RuntimeError(
            f"KVTC returned invalid decoded block size {decoded_block_bytes}"
        )
    blocks = args.chunk_tokens // args.block_size
    decoded_bytes = blocks * decoded_block_bytes
    elements = decoded_bytes // torch.bfloat16.itemsize
    if args.compressor == "gpu":
        tensor = torch.empty(
            elements,
            dtype=torch.bfloat16,
            device=f"cuda:{args.device}",
        )
    else:
        tensor = torch.empty(elements, dtype=torch.bfloat16, pin_memory=True)
    # base_addr locates the blocks within the descriptor.
    codec = backendSpecificCfg(
        agent.backends["KVTC"],
        params={
            "batch_seq_offset": str(args.batch_seq_offset),
            "base_addr": str(tensor.data_ptr()),
            "base_len": str(decoded_bytes),
        },
    )
    xfer = opXfer()
    write = [opElement(opCompressLossy(), codec), xfer]
    read = [xfer, opElement(opDecompressLossy(), codec)]

    with ExitStack() as cleanup:
        # Storage reads may target the plain buffer directly, so register it with
        # the storage backend as well as the codec.
        tensor_backends = ["KVTC", storage_backend]
        tensor_reg = agent.register_memory(tensor, backends=tensor_backends)
        cleanup.callback(agent.deregister_memory, tensor_reg, backends=tensor_backends)

        temporary_fd, stored_path = tempfile.mkstemp(dir=file_directory)
        os.close(temporary_fd)
        cleanup.callback(os.unlink, stored_path)
        flags = os.O_RDWR | (os.O_DIRECT if args.compressor == "gpu" else 0)
        stored_fd = os.open(stored_path, flags)
        cleanup.callback(os.close, stored_fd)
        stored_bytes = decoded_bytes + STORAGE_OVERHEAD
        os.ftruncate(stored_fd, stored_bytes)
        file_reg = agent.register_memory(
            [(0, stored_bytes, stored_fd, b"")],
            "FILE",
            backends=[storage_backend],
        )
        cleanup.callback(
            agent.deregister_memory,
            file_reg,
            backends=[storage_backend],
        )

        memory_type = "VRAM" if args.compressor == "gpu" else "DRAM"
        device_id = args.device if args.compressor == "gpu" else 0
        local = agent.get_xfer_descs(
            [(tensor.data_ptr(), decoded_bytes, device_id)], memory_type
        )
        stored = agent.get_xfer_descs([(0, stored_bytes, stored_fd)], "FILE")

        torch.manual_seed(7)
        tensor.normal_()
        expected = tensor.float().cpu()

        written_bytes, _ = transfer(
            operations,
            "WRITE",
            local,
            stored,
            agent.name,
            write,
        )
        tensor.zero_()
        if args.compressor == "gpu":
            torch.cuda.synchronize(args.device)
        read_bytes, _ = transfer(
            operations,
            "READ",
            local,
            stored,
            agent.name,
            read,
        )
        error = (tensor.float().cpu() - expected).abs()
        print(
            f"KVTC file round trip: decoded={decoded_bytes} bytes, "
            f"tokens={args.chunk_tokens}, blocks={blocks}, "
            f"compressed-per-block={compressed_block_bytes} bytes, "
            f"compressor={args.compressor}"
        )
        if written_bytes is not None and read_bytes is not None:
            print(
                f"Storage traffic: write={written_bytes} bytes, read={read_bytes} bytes"
            )
        print(
            f"Lossy error: mean={error.mean().item():.6g}, max={error.max().item():.6g}"
        )


def transfer_steps(agent, args, direction, codec_name, base_addr, base_len):
    if codec_name == "raw":
        return [opXfer()]
    if codec_name == "kvtc":
        codec = backendSpecificCfg(
            agent.backends["KVTC"],
            params={
                "batch_seq_offset": str(args.batch_seq_offset),
                "base_addr": str(base_addr),
                "base_len": str(base_len),
            },
        )
        xfer = opXfer()
        if direction == "WRITE":
            return [opElement(opCompressLossy(), codec), xfer]
        return [xfer, opElement(opDecompressLossy(), codec)]
    if codec_name == "nvcomp":
        codec = backendSpecificCfg(
            agent.backends["NVCOMP"],
            params={
                "data_type": "FLOAT16",
                "compression_algorithm": "ANS",
            },
        )
        if direction == "WRITE":
            return [opElement(opCompressLossless(), codec), opXfer()]
        return [opXfer(), opElement(opDecompressLossless(), codec)]
    if codec_name == "fake":
        codec = backendSpecificCfg(agent.backends["FAKE"])
        if direction == "WRITE":
            return [opElement(opCompressLossless(), codec), opXfer()]
        return [opXfer(), opElement(opDecompressLossless(), codec)]
    raise ValueError(f"Unknown codec {codec_name!r}")


def memory_descriptors(address, block_bytes, num_blocks, device_id, single_desc):
    if single_desc:
        return [(address, block_bytes * num_blocks, device_id)]
    return [
        (address + index * block_bytes, block_bytes, device_id)
        for index in range(num_blocks)
    ]


def file_descriptors(
    block_bytes,
    num_blocks,
    file_descriptor,
    single_desc,
    compressed,
):
    overhead = STORAGE_OVERHEAD if compressed else 0
    if single_desc:
        return [
            (
                0,
                block_bytes * num_blocks + overhead,
                file_descriptor,
            )
        ]
    slot_bytes = block_bytes + overhead
    return [
        (index * slot_bytes, slot_bytes, file_descriptor) for index in range(num_blocks)
    ]


def summarize(samples):
    ordered = sorted(samples)
    return {
        "mean": statistics.fmean(ordered),
        "p50": ordered[int(0.50 * (len(ordered) - 1))],
        "p90": ordered[int(0.90 * (len(ordered) - 1))],
        "min": ordered[0],
        "max": ordered[-1],
    }


def benchmark_case(
    agent,
    operations,
    args,
    storage_backend,
    file_directory,
    block_bytes,
    num_blocks,
    codec_name,
):
    compressed = codec_name != "raw"
    label = codec_name
    elements = block_bytes * num_blocks // torch.bfloat16.itemsize
    torch.manual_seed(args.seed)
    if args.compressor == "gpu":
        source = torch.empty(
            elements,
            dtype=torch.bfloat16,
            device=f"cuda:{args.device}",
        )
        destination = torch.empty_like(source)
        memory_type = "VRAM"
        device_id = args.device
    else:
        source = torch.empty(elements, dtype=torch.bfloat16)
        destination = torch.empty(
            elements,
            dtype=torch.bfloat16,
            pin_memory=compressed,
        )
        memory_type = "DRAM"
        device_id = 0
    source.normal_()
    if source.is_cuda:
        torch.cuda.synchronize(args.device)

    decoded_bytes = block_bytes * num_blocks
    with ExitStack() as cleanup:
        memory_backend = {"kvtc": "KVTC", "nvcomp": "NVCOMP", "fake": "FAKE"}.get(
            codec_name, storage_backend
        )
        # Storage reads may target the destination directly, so it must also be
        # registered with the storage backend.
        memory_backends = list(dict.fromkeys([memory_backend, storage_backend]))
        memory_reg = agent.register_memory(
            [source, destination],
            backends=memory_backends,
        )
        cleanup.callback(
            agent.deregister_memory,
            memory_reg,
            backends=memory_backends,
        )

        temporary_fd, stored_path = tempfile.mkstemp(
            prefix=f"nixl_{label}_retrieval_",
            dir=file_directory,
        )
        os.close(temporary_fd)
        cleanup.callback(os.unlink, stored_path)
        flags = os.O_RDWR | (os.O_DIRECT if storage_backend == "GDS_MT" else 0)
        stored_fd = os.open(stored_path, flags)
        cleanup.callback(os.close, stored_fd)
        overhead = STORAGE_OVERHEAD if compressed else 0
        stored_capacity = (
            decoded_bytes + overhead
            if args.single_desc
            else num_blocks * (block_bytes + overhead)
        )
        os.ftruncate(stored_fd, stored_capacity)
        file_reg = agent.register_memory(
            [(0, stored_capacity, stored_fd, b"")],
            "FILE",
            backends=[storage_backend],
        )
        cleanup.callback(
            agent.deregister_memory,
            file_reg,
            backends=[storage_backend],
        )

        source_descs = agent.get_xfer_descs(
            memory_descriptors(
                source.data_ptr(),
                block_bytes,
                num_blocks,
                device_id,
                args.single_desc,
            ),
            memory_type,
        )
        destination_descs = agent.get_xfer_descs(
            memory_descriptors(
                destination.data_ptr(),
                block_bytes,
                num_blocks,
                device_id,
                args.single_desc,
            ),
            memory_type,
        )
        stored_descs = agent.get_xfer_descs(
            file_descriptors(
                block_bytes,
                num_blocks,
                stored_fd,
                args.single_desc,
                compressed,
            ),
            "FILE",
        )

        stored_bytes, _ = transfer(
            operations,
            "WRITE",
            source_descs,
            stored_descs,
            agent.name,
            transfer_steps(
                agent,
                args,
                "WRITE",
                codec_name,
                source.data_ptr(),
                decoded_bytes,
            ),
        )
        samples = []
        for iteration in range(args.warmups + args.iterations):
            read_bytes, elapsed_us = transfer(
                operations,
                "READ",
                destination_descs,
                stored_descs,
                agent.name,
                transfer_steps(
                    agent,
                    args,
                    "READ",
                    codec_name,
                    destination.data_ptr(),
                    decoded_bytes,
                ),
            )
            if read_bytes != stored_bytes:
                raise RuntimeError(
                    f"{label} byte counts differ: write={stored_bytes}, "
                    f"read={read_bytes}"
                )
            if iteration >= args.warmups:
                samples.append(elapsed_us)

    return {
        **summarize(samples),
        "stored_bytes": stored_bytes,
        "decoded_bytes": decoded_bytes,
    }


def print_benchmark(results, raw_results, extra_results, block_size):
    print("\nRetrieval latency (microseconds, transfer start -> DONE)")
    if not raw_results:
        print(
            f"{'blocks':>8} {'tokens':>10} {'ratio':>8} "
            f"{'mean':>12} {'p50':>12} {'p90':>12} "
            f"{'min':>12} {'max':>12}"
        )
        for blocks, result in results.items():
            ratio = result["decoded_bytes"] / result["stored_bytes"]
            print(
                f"{blocks:>8} {blocks * block_size:>10} {ratio:>8.2f} "
                f"{result['mean']:>12.1f} {result['p50']:>12.1f} "
                f"{result['p90']:>12.1f} {result['min']:>12.1f} "
                f"{result['max']:>12.1f}"
            )
        return

    # extra_results maps a codec name (nvcomp, fake) to its per-block results.
    codecs = {"kvtc": results, **{k: v for k, v in extra_results.items() if v}}
    header = f"{'blocks':>8} {'tokens':>10}"
    for name in codecs:
        header += f" {name + '_ratio':>12}"
    for name in codecs:
        header += f" {name + '_mean':>12}"
    header += f" {'raw_mean':>12}"
    for name in codecs:
        header += f" {name + '/raw':>12}"
    print(header)
    for blocks in results:
        raw = raw_results[blocks]
        row = f"{blocks:>8} {blocks * block_size:>10}"
        for per_block in codecs.values():
            result = per_block[blocks]
            row += f" {result['decoded_bytes'] / result['stored_bytes']:>12.2f}"
        for per_block in codecs.values():
            row += f" {per_block[blocks]['mean']:>12.1f}"
        row += f" {raw['mean']:>12.1f}"
        for per_block in codecs.values():
            row += f" {per_block[blocks]['mean'] / raw['mean']:>12.2f}"
        print(row)


def run_benchmark(args, file_directory):
    agent, operations, storage_backend = make_runtime(args)
    backend_params = agent.get_backend_params("KVTC")
    block_bytes = int(backend_params["decoded_block_bytes"])
    results = {}
    raw_results = {}
    extra_results = {"nvcomp": {}, "fake": {}}
    for num_blocks in args.blocks:
        results[num_blocks] = benchmark_case(
            agent,
            operations,
            args,
            storage_backend,
            file_directory,
            block_bytes,
            num_blocks,
            codec_name="kvtc",
        )
        if args.compare:
            if args.compressor == "gpu":
                for codec_name in extra_results:
                    extra_results[codec_name][num_blocks] = benchmark_case(
                        agent,
                        operations,
                        args,
                        storage_backend,
                        file_directory,
                        block_bytes,
                        num_blocks,
                        codec_name=codec_name,
                    )
            raw_results[num_blocks] = benchmark_case(
                agent,
                operations,
                args,
                storage_backend,
                file_directory,
                block_bytes,
                num_blocks,
                codec_name="raw",
            )
    print_benchmark(results, raw_results, extra_results, args.block_size)


def main():
    args = parse_args()
    file_directory = args.file_directory
    if file_directory is None and args.compressor == "gpu":
        file_directory = os.environ.get("NIXL_GDS_TEST_DIR")
    if file_directory is None and args.compressor == "cpu":
        file_directory = tempfile.gettempdir()
    if not file_directory:
        raise RuntimeError("NIXL_GDS_TEST_DIR must name a GDS-capable filesystem")
    # Storage composition uses codec telemetry to determine the encoded length.
    with tempfile.TemporaryDirectory(prefix="nixl-kvtc-telemetry-") as telemetry_dir:
        os.environ["NIXL_TELEMETRY_ENABLE"] = "y"
        os.environ["NIXL_TELEMETRY_DIR"] = telemetry_dir
        if args.check:
            run_check(args, file_directory)
        else:
            run_benchmark(args, file_directory)


if __name__ == "__main__":
    main()
