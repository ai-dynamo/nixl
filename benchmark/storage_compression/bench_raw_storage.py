#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare batched and separate raw NIXL storage requests.

Example:
    python3 bench_raw_storage.py --directory /mnt/nvme --device 0 --with-fake
"""

import argparse
import os
import statistics
import tempfile
import time
from contextlib import ExitStack

import torch
from nixl import nixl_agent, nixl_agent_config, nixl_thread_sync_t


MIB = 1024**2
ALIGNMENT = 4096
OPS_FILE_HEADROOM = 16 * 1024  # aligned Operations storage header
FAKE_NOOP = "fake-noop"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, help="filesystem to benchmark")
    parser.add_argument(
        "--backend",
        nargs="+",
        choices=("GDS_MT", "GDS", "POSIX"),
        default=["GDS_MT", "POSIX"],
        help="backends to benchmark (default: GDS_MT POSIX)",
    )
    parser.add_argument("--device", type=int, default=0, help="CUDA device for GDS")
    parser.add_argument("--gds-threads", type=int, help="override GDS_MT worker count")
    parser.add_argument("--descs", type=int, default=40)
    parser.add_argument("--mib-per-desc", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument(
        "--with-ops", action="store_true", help="also run through Operations opXfer only"
    )
    parser.add_argument(
        "--with-fake",
        action="store_true",
        help="also compare opXfer and the FAKE no-op codec (timing only)",
    )
    args = parser.parse_args()
    if min(args.descs, args.mib_per_desc, args.iterations) <= 0:
        parser.error("--descs, --mib-per-desc and --iterations must be positive")
    if args.device < 0 or args.warmups < 0:
        parser.error("--device and --warmups must be nonnegative")
    if args.gds_threads is not None and args.gds_threads <= 0:
        parser.error("--gds-threads must be positive")
    return args


def post_and_wait(agent, requests):
    pending = []
    error = None
    start = time.perf_counter()
    try:
        for request in requests:
            status = agent.transfer(request)
            if status == "PROC":
                pending.append(request)
            elif status != "DONE":
                raise RuntimeError(f"post returned {status}")
    finally:
        # Even if a later post fails, keep the earlier requests' resources alive
        # until they complete.
        while pending:
            still_pending = []
            for request in pending:
                try:
                    status = agent.check_xfer_state(request)
                    if status == "PROC":
                        still_pending.append(request)
                    elif status != "DONE":
                        raise RuntimeError(f"poll returned {status}")
                except Exception as exc:
                    if error is None:
                        error = exc
            pending = still_pending
    if error is not None:
        raise error
    return time.perf_counter() - start


def benchmark_mode(agent, apis, backend, local, files, blocks, separate, args):
    name = "separate" if separate else "batched"
    # Use a different pattern in each mode so earlier writes cannot mask a failure.
    indices = torch.arange(len(local), device=blocks.device)
    patterns = {
        api_name: ((indices + 113 * separate + 57 * i) % 251 + 1).to(torch.uint8)
        for i, (api_name, _, _) in enumerate(apis)
    }
    groups = [slice(i, i + 1) for i in range(len(local))] if separate else [slice(None)]
    memory_kind = "VRAM" if blocks.is_cuda else "DRAM"
    local_lists = [agent.get_xfer_descs(local[group], memory_kind) for group in groups]
    raw_files = [(addr, blocks.shape[1], fd) for addr, _, fd in files]
    raw_lists = [agent.get_xfer_descs(raw_files[group], "FILE") for group in groups]
    framed_lists = (
        [agent.get_xfer_descs(files[group], "FILE") for group in groups] if args.with_fake else []
    )
    samples = {api_name: {"WRITE": [], "READ": []} for api_name, _, _ in apis}

    rounds = args.warmups + args.iterations
    for iteration in range(rounds):
        # Rotate which API runs first to reduce order bias.
        first = iteration % len(apis)
        for api_name, xfer_agent, xfer_options in apis[first:] + apis[:first]:
            pattern = patterns[api_name]
            file_lists = framed_lists if api_name == FAKE_NOOP else raw_lists
            for op, timings in samples[api_name].items():
                if op == "WRITE":
                    blocks.copy_(pattern[:, None])
                else:
                    blocks.zero_()
                if blocks.is_cuda:
                    torch.cuda.synchronize(blocks.device)
                with ExitStack() as cleanup:
                    # Operations handles are single-post. Prepare fresh requests
                    # for both APIs outside the timed interval.
                    handles = []
                    for mem_descs, file_descs in zip(local_lists, file_lists):
                        handle = xfer_agent.initialize_xfer(
                            op, mem_descs, file_descs, agent.name, **xfer_options[op]
                        )
                        cleanup.callback(handle.release)
                        handles.append(handle)
                    try:
                        elapsed = post_and_wait(xfer_agent, handles)
                    except Exception as exc:
                        raise RuntimeError(
                            f"{backend} {api_name} {name} {op} failed: {exc}"
                        ) from exc
                if iteration >= args.warmups:
                    timings.append(elapsed)

            # FAKE noop never populates the codec output; only validate real transfers.
            if iteration == rounds - 1 and api_name != FAKE_NOOP and not (
                torch.equal(blocks.amin(dim=1), pattern)
                and torch.equal(blocks.amax(dim=1), pattern)
            ):
                raise RuntimeError(
                    f"{backend} {api_name} {name} round trip returned incorrect data"
                )

    gib = blocks.numel() / 1024**3
    for api_name, timings_by_op in samples.items():
        for op, timings in timings_by_op.items():
            seconds = statistics.median(timings)
            print(
                f"{backend:<8} {api_name:<9} {name:<9} {len(groups):>8} {op:<5} "
                f"{seconds * 1000:>10.3f} {gib / seconds:>10.2f}"
            )


def benchmark_backend(backend, args):
    is_gpu = backend != "POSIX"
    device_id = args.device if is_gpu else 0
    if is_gpu:
        torch.cuda.set_device(device_id)
    bytes_per_desc = args.mib_per_desc * MIB
    total_bytes = args.descs * bytes_per_desc
    memory = torch.empty(
        total_bytes + ALIGNMENT - 1,
        dtype=torch.uint8,
        device=f"cuda:{device_id}" if is_gpu else "cpu",
    )
    start = -memory.data_ptr() % ALIGNMENT
    blocks = memory[start : start + total_bytes].view(args.descs, bytes_per_desc)

    params = {}
    if backend == "GDS_MT" and args.gds_threads is not None:
        params["thread_count"] = str(args.gds_threads)
    if backend == "GDS":
        # The cuFile batch backend needs a batch handle per in-flight request.
        params["batch_pool_size"] = str(max(16, args.descs))
    agent = nixl_agent(
        f"raw-storage-{backend}",
        nixl_agent_config(backends=[], sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_RW),
    )
    agent.create_backend(backend, params)
    apis = [("core", agent, dict.fromkeys(("WRITE", "READ"), {"backends": [backend]}))]
    if args.with_ops or args.with_fake:
        from nixl import (
            backendSpecificCfg,
            nixl_operations_agent,
            nixl_operations_agent_config,
            opCompressLossless,
            opDecompressLossless,
            opElement,
            opXfer,
        )

        codecs = []
        if args.with_fake:
            agent.create_backend("FAKE", {"mode": "noop"})
            codecs.append("FAKE")
        operations = nixl_operations_agent(
            nixl_operations_agent_config(agent=agent, backends=codecs, enable_prog_thread=True)
        )
        apis.append(("opXfer", operations, dict.fromkeys(("WRITE", "READ"), {"ops": [opXfer()]})))
        if args.with_fake:
            codec = backendSpecificCfg(agent.backends["FAKE"])
            apis.append(
                (
                    FAKE_NOOP,
                    operations,
                    {
                        "WRITE": {"ops": [opElement(opCompressLossless(), codec), opXfer()]},
                        "READ": {"ops": [opXfer(), opElement(opDecompressLossless(), codec)]},
                    },
                )
            )

    # One file per descriptor, as in LMCache's dynamic file backend.
    with tempfile.TemporaryDirectory(dir=args.directory, prefix="nixl-raw-") as directory:
        with ExitStack() as cleanup:
            local = [
                (blocks.data_ptr() + i * bytes_per_desc, bytes_per_desc, device_id)
                for i in range(args.descs)
            ]
            file_descs = []
            file_bytes = bytes_per_desc + (OPS_FILE_HEADROOM if args.with_fake else 0)
            for i in range(args.descs):
                fd = os.open(
                    os.path.join(directory, f"block-{i}"),
                    os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_DIRECT,
                    0o600,
                )
                cleanup.callback(os.close, fd)
                os.ftruncate(fd, file_bytes)
                file_descs.append((0, file_bytes, fd))

            memory_backends = [backend, "FAKE"] if args.with_fake else [backend]
            for descs, kind, backends in (
                (local, "VRAM" if is_gpu else "DRAM", memory_backends),
                (file_descs, "FILE", [backend]),
            ):
                reg = agent.register_memory(
                    [(*desc, b"") for desc in descs], kind, backends=backends
                )
                cleanup.callback(agent.deregister_memory, reg, backends=backends)

            for separate in (False, True):
                benchmark_mode(agent, apis, backend, local, file_descs, blocks, separate, args)


def main():
    args = parse_args()
    print(f"{args.descs} descriptors × {args.mib_per_desc} MiB (O_DIRECT, one file per descriptor)")
    print("Separate requests are posted back-to-back. Median first post to all DONE.")
    print("Request preparation and fsync are not timed.")
    if args.with_fake:
        print("FAKE noop leaves codec outputs untouched; its round trip is timing-only.")
    print(
        f"{'Backend':<8} {'API':<9} {'Mode':<9} {'Requests':>8} {'Op':<5} "
        f"{'Time (ms)':>10} {'GiB/s':>10}"
    )
    for backend in args.backend:
        benchmark_backend(backend, args)


if __name__ == "__main__":
    main()
