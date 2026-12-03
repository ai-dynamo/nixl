# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Store one KVTC-compressed KV block in a file, then read and decompress it.

The file transfer uses GDS_MT because KVTC operates on VRAM.

Example:
  NIXL_GDS_TEST_DIR=/path/to/gds/filesystem \
  python runtime/ops/examples/service_kvtc_example.py \
      --kvtc-config /path/to/serving.json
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


def transfer(operations, direction, local, stored, peer, steps):
    request = operations.initialize_xfer(direction, local, stored, peer, ops=steps)
    try:
        status = operations.transfer(request)
        while status == "PROC":
            time.sleep(0.001)
            status = operations.check_xfer_state(request)
        if status != "DONE":
            raise RuntimeError(f"KVTC {direction.lower()} failed: {status}")
    finally:
        request.release()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kvtc-config", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rank-id", default="pp000_tp000")
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--batch-seq-offset", type=int, default=0)
    args = parser.parse_args()
    if args.device < 0:
        parser.error("--device must be non-negative")
    if args.block_size <= 0:
        parser.error("--block-size must be positive")
    if args.batch_seq_offset < 0:
        parser.error("--batch-seq-offset must be non-negative")
    if not args.rank_id:
        parser.error("--rank-id must not be empty")
    return args


def run(args, file_directory):
    torch.cuda.set_device(args.device)
    agent = nixl_agent(
        "KVTC-Storage",
        nixl_agent_config(backends=[], capture_telemetry=True),
    )
    agent.create_backend("GDS_MT")
    agent.create_backend(
        "KVTC",
        {
            "kvtc_config_path": args.kvtc_config,
            "cuda_device": str(args.device),
            "rank_id": args.rank_id,
            "block_size": str(args.block_size),
        },
    )
    operations = nixl_operations_agent(
        nixl_operations_agent_config(agent=agent, backends=["KVTC"])
    )

    backend_params = agent.get_backend_params("KVTC")
    decoded_bytes = int(backend_params["decoded_block_bytes"])
    compressed_bytes = int(backend_params["compressed_block_bytes"])
    if decoded_bytes % torch.bfloat16.itemsize:
        raise RuntimeError(f"KVTC returned invalid decoded block size {decoded_bytes}")

    tensor = torch.empty(
        decoded_bytes // torch.bfloat16.itemsize,
        dtype=torch.bfloat16,
        device=f"cuda:{args.device}",
    )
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
        tensor_reg = agent.register_memory(tensor)
        cleanup.callback(agent.deregister_memory, tensor_reg)

        temporary_fd, stored_path = tempfile.mkstemp(dir=file_directory)
        os.close(temporary_fd)
        cleanup.callback(os.unlink, stored_path)
        stored_fd = os.open(stored_path, os.O_RDWR | os.O_DIRECT)
        cleanup.callback(os.close, stored_fd)
        os.ftruncate(stored_fd, decoded_bytes)
        file_reg = agent.register_memory(
            [(0, decoded_bytes, stored_fd, b"")],
            "FILE",
            backends=["GDS_MT"],
        )
        cleanup.callback(
            agent.deregister_memory,
            file_reg,
            backends=["GDS_MT"],
        )

        local = tensor_reg.trim()
        stored = agent.get_xfer_descs(
            [(0, decoded_bytes, stored_fd)],
            "FILE",
        )

        torch.manual_seed(7)
        tensor.normal_()
        expected = tensor.float().cpu()

        transfer(
            operations,
            "WRITE",
            local,
            stored,
            agent.name,
            write,
        )
        tensor.zero_()
        torch.cuda.synchronize(args.device)
        transfer(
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
            f"compressed={compressed_bytes} bytes"
        )
        print(
            f"Lossy error: mean={error.mean().item():.6g}, max={error.max().item():.6g}"
        )


def main():
    args = parse_args()
    file_directory = os.environ.get("NIXL_GDS_TEST_DIR")
    if not file_directory:
        raise RuntimeError("NIXL_GDS_TEST_DIR must name a GDS-capable filesystem")
    # Storage composition uses codec telemetry to determine the encoded length.
    with tempfile.TemporaryDirectory(prefix="nixl-kvtc-telemetry-") as telemetry_dir:
        os.environ["NIXL_TELEMETRY_ENABLE"] = "y"
        os.environ["NIXL_TELEMETRY_DIR"] = telemetry_dir
        run(args, file_directory)


if __name__ == "__main__":
    main()
