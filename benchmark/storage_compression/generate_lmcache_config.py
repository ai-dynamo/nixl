#!/usr/bin/env python3
"""Generate the mode-specific LMCache configuration for the benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

MODES = {
    "vanilla": ("direct", "GDS_MT", "cuda", None),
    "nvcomp": ("nvcomp", "GDS_MT", "cuda", None),
    "fake": ("fake", "GDS_MT", "cuda", None),
    "kvtc": ("kvtc", "GDS_MT", "cuda", "gpu"),
    "vanilla-posix": ("direct", "POSIX", "cpu", None),
    "kvtc-posix": ("kvtc", "POSIX", "cpu", "cpu"),
}


def build_config(
    mode: str,
    *,
    storage_path: str,
    pool_size: int,
    buffer_size: int,
    chunk_size: int,
    kvtc_config_path: str | None = None,
    kvtc_rank_id: str | None = None,
    kvtc_block_size: int | None = None,
    kvtc_layout: str = "layer_major",
    cpu_buffer_size_gb: float = 8.0,
) -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {sorted(MODES)}")
    if pool_size < 0:
        raise ValueError("pool_size must be non-negative")
    if buffer_size <= 0 or chunk_size <= 0:
        raise ValueError("buffer_size and chunk_size must be positive")
    if cpu_buffer_size_gb <= 0:
        raise ValueError("cpu_buffer_size_gb must be positive")

    marshal_mode, backend, buffer_device, compressor = MODES[mode]
    use_direct_io = backend != "POSIX"
    extra_config: dict[str, Any] = {
        "enable_nixl_storage": True,
        "nixl_backend": backend,
        "nixl_pool_size": pool_size,
        "nixl_path": storage_path,
        "nixl_marshal_mode": marshal_mode,
        "nixl_async_put": False,
        "nixl_presence_cache": True,
        "use_direct_io": use_direct_io,
    }
    if marshal_mode == "kvtc":
        if not kvtc_config_path:
            raise ValueError("kvtc_config_path is required for kvtc mode")
        extra_config["nixl_kvtc_config_path"] = kvtc_config_path
        extra_config["nixl_kvtc_compressor"] = compressor
        extra_config["nixl_kvtc_layout"] = kvtc_layout
        if kvtc_rank_id:
            extra_config["nixl_kvtc_rank_id"] = kvtc_rank_id
        if kvtc_block_size is not None:
            if kvtc_block_size <= 0:
                raise ValueError("kvtc_block_size must be positive")
            extra_config["nixl_kvtc_block_size"] = kvtc_block_size

    config: dict[str, Any] = {
        "local_cpu": False,
        "chunk_size": chunk_size,
        "save_unfull_chunk": False,
        "nixl_buffer_device": buffer_device,
        "extra_config": extra_config,
    }
    if buffer_device == "cpu":
        # The CPU NIXL buffer shares LMCache's pinned LocalCPUBackend pool.
        # Restrict reads and writes to NIXL so that pool acts only as the
        # allocator and does not bypass POSIX as an L1 cache.
        config["max_local_cpu_size"] = cpu_buffer_size_gb
        config["store_location"] = "NixlStorageBackend"
        config["retrieve_locations"] = ["NixlStorageBackend"]
    else:
        config["nixl_buffer_size"] = buffer_size
    return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--storage-path", required=True)
    parser.add_argument("--pool-size", type=int, required=True)
    parser.add_argument("--buffer-size", type=int, required=True)
    parser.add_argument("--chunk-size", type=int, required=True)
    parser.add_argument("--kvtc-config-path")
    parser.add_argument("--kvtc-rank-id")
    parser.add_argument("--kvtc-block-size", type=int)
    parser.add_argument(
        "--kvtc-layout",
        choices=("layer_major", "token_major"),
        default="layer_major",
    )
    parser.add_argument("--cpu-buffer-size-gb", type=float, default=8.0)
    parser.add_argument(
        "--skip-calibration-check",
        action="store_true",
        help="Allow a missing KVTC file for shell dry-runs only.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if (
        MODES[args.mode][0] == "kvtc"
        and not args.skip_calibration_check
        and (not args.kvtc_config_path or not Path(args.kvtc_config_path).is_file())
    ):
        raise SystemExit(
            "ERROR: KVTC calibration file not found: "
            f"{args.kvtc_config_path or '<unset>'}"
        )

    config = build_config(
        args.mode,
        storage_path=args.storage_path,
        pool_size=args.pool_size,
        buffer_size=args.buffer_size,
        chunk_size=args.chunk_size,
        kvtc_config_path=args.kvtc_config_path,
        kvtc_rank_id=args.kvtc_rank_id,
        kvtc_block_size=args.kvtc_block_size,
        kvtc_layout=args.kvtc_layout,
        cpu_buffer_size_gb=args.cpu_buffer_size_gb,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        # JSON is valid YAML and avoids adding a runtime YAML dependency.
        json.dump(config, stream, indent=2)
        stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
