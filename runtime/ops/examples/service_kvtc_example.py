# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Store one KVTC-compressed KV block in a file, then read and decompress it.

GPU compression uses GDS_MT and VRAM. CPU compression uses POSIX and pinned DRAM;
decompression still runs on the GPU.

Example:
  NIXL_GDS_TEST_DIR=/path/to/gds/filesystem \
  python runtime/ops/examples/service_kvtc_example.py \
      --kvtc-config /path/to/serving.json

  python runtime/ops/examples/service_kvtc_example.py \
    --kvtc-config /path/to/serving.json --compressor cpu --chunk-tokens 2560
"""

import argparse
import os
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
    opCompressLossy,
    opDecompressLossy,
    opElement,
    opXfer,
)

# One storage header plus its payload-alignment padding.
STORAGE_OVERHEAD = 16 * 1024


def transfer(operations, direction, local, stored, peer, steps):
    request = operations.initialize_xfer(direction, local, stored, peer, ops=steps)
    try:
        status = operations.transfer(request)
        while status == "PROC":
            time.sleep(0.001)
            status = operations.check_xfer_state(request)
        if status != "DONE":
            raise RuntimeError(f"KVTC {direction.lower()} failed: {status}")
        telemetry = operations.get_xfer_telemetry(request)
        return telemetry.totalBytes if telemetry is not None else None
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
        "--chunk-tokens",
        type=int,
        default=256,
        help="number of KV tokens in the logical chunk",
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
    if args.chunk_tokens % args.block_size:
        parser.error("--chunk-tokens must be a multiple of --block-size")
    if not args.rank_id:
        parser.error("--rank-id must not be empty")
    return args


def run(args, file_directory):
    torch.cuda.set_device(args.device)
    agent = nixl_agent(
        "KVTC-Storage",
        nixl_agent_config(backends=[], capture_telemetry=True),
    )
    # The operations agent always owns a VRAM payload pool. GDS_MT registers that
    # pool in CPU mode; the actual file transfers below still use POSIX.
    agent.create_backend("GDS_MT")
    storage_backend = "GDS_MT" if args.compressor == "gpu" else "POSIX"
    if storage_backend != "GDS_MT":
        agent.create_backend(storage_backend)
    agent.create_backend(
        "KVTC",
        {
            "kvtc_config_path": args.kvtc_config,
            "cuda_device": str(args.device),
            "rank_id": args.rank_id,
            "block_size": str(args.block_size),
            "compressor": args.compressor,
        },
    )
    operations = nixl_operations_agent(
        nixl_operations_agent_config(
            agent=agent,
            backends=["KVTC"],
            capture_telemetry=True,
        )
    )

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
    # base_addr locates each chunk, so a block larger than a runtime slot works.
    codec = backendSpecificCfg(
        params={
            "batch_seq_offset": str(args.batch_seq_offset),
            "base_addr": str(tensor.data_ptr()),
        }
    )
    write = [opElement(opCompressLossy(), codec), opXfer()]
    read = [opXfer(), opElement(opDecompressLossy(), codec)]

    with ExitStack() as cleanup:
        tensor_reg = agent.register_memory(tensor, backends=["KVTC"])
        cleanup.callback(agent.deregister_memory, tensor_reg, backends=["KVTC"])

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

        written_bytes = transfer(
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
        read_bytes = transfer(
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
        run(args, file_directory)


if __name__ == "__main__":
    main()
