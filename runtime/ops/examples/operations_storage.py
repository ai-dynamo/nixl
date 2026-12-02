# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Store several compressed objects and read them back with NVCOMP."""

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
    opCompressLossless,
    opDecompressLossless,
    opElement,
    opXfer,
)

DESCRIPTOR_COUNT = 3
DESCRIPTOR_BYTES = 1 << 20
# Leave room for the format header, alignment and any raw payloads.
STORED_EXTENT = 2 * DESCRIPTOR_BYTES


def transfer(operations, direction, local, stored, peer, steps):
    request = operations.initialize_xfer(direction, local, stored, peer, ops=steps)
    try:
        status = operations.transfer(request)
        while status == "PROC":
            time.sleep(0.001)
            status = operations.check_xfer_state(request)
        if status != "DONE":
            raise RuntimeError(f"{direction} finished with status {status}")
        telemetry = operations.get_xfer_telemetry(request)
        if telemetry is None:
            raise RuntimeError(f"{direction} completed without telemetry")
        return telemetry.totalBytes
    finally:
        request.release()


def run(memory_type, file_directory):
    config = nixl_agent_config(backends=["UCX"])
    initiator = nixl_agent("storage-initiator", config)
    initiator.create_backend("NVCOMP")
    if memory_type == "file":
        initiator.create_backend("GDS", {"mode": "mt"})

    operations = nixl_operations_agent(
        nixl_operations_agent_config(agent=initiator, capture_telemetry=True)
    )
    source = torch.empty(
        (DESCRIPTOR_COUNT, DESCRIPTOR_BYTES // 2), dtype=torch.float16, device="cuda"
    )
    pattern = torch.arange(4, dtype=source.dtype, device=source.device)
    objects = list(source.view(DESCRIPTOR_COUNT, -1, pattern.numel()).unbind())
    capacity = DESCRIPTOR_COUNT * STORED_EXTENT

    with ExitStack() as cleanup:
        source_reg = initiator.register_memory(source)
        cleanup.callback(initiator.deregister_memory, source_reg)
        if memory_type == "file":
            directory = cleanup.enter_context(
                tempfile.TemporaryDirectory(dir=file_directory)
            )
            fd = os.open(
                os.path.join(directory, "storage"),
                os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_DIRECT,
                0o600,
            )
            cleanup.callback(os.close, fd)
            os.ftruncate(fd, capacity)
            file_reg = initiator.register_memory(
                [(0, capacity, fd, b"")], "FILE", backends=["GDS"]
            )
            cleanup.callback(initiator.deregister_memory, file_reg, backends=["GDS"])
            target_name, stored_type = initiator.name, "FILE"
            target_address, target_device = 0, fd
        else:
            target = nixl_agent("storage-target", config)
            target_name = target.name
            target_device = source.get_device() if memory_type == "vram" else 0
            stored_type = memory_type.upper()
            device = source.device if memory_type == "vram" else "cpu"
            target_buffer = torch.empty(capacity, dtype=torch.uint8, device=device)
            target_address = target_buffer.data_ptr()
            target_reg = target.register_memory(target_buffer)
            cleanup.callback(target.deregister_memory, target_reg)
            initiator.add_remote_agent(target.get_agent_metadata())
            cleanup.callback(initiator.remove_remote_agent, target_name)
            target.add_remote_agent(initiator.get_agent_metadata())
            cleanup.callback(target.remove_remote_agent, initiator.name)

        codec = backendSpecificCfg(
            params={"data_type": "FLOAT16", "compression_algorithm": "ANS"}
        )
        write = [opElement(opCompressLossless(), codec), opXfer()]
        read = [opXfer(), opElement(opDecompressLossless(), codec)]
        plain = initiator.get_xfer_descs(objects)
        stored = initiator.get_xfer_descs(
            [
                (
                    target_address + index * STORED_EXTENT,
                    STORED_EXTENT,
                    target_device,
                )
                for index in range(DESCRIPTOR_COUNT)
            ],
            stored_type,
        )

        for index, obj in enumerate(objects):
            obj.copy_(pattern + index)
        torch.cuda.synchronize()
        written = transfer(operations, "WRITE", plain, stored, target_name, write)

        source.zero_()
        torch.cuda.synchronize()
        restored = transfer(operations, "READ", plain, stored, target_name, read)
        for index, obj in enumerate(objects):
            if not torch.equal(obj, (pattern + index).expand_as(obj)):
                raise RuntimeError(f"Readback differs for object {index}")

        if written != restored or not 0 < written < DESCRIPTOR_COUNT * DESCRIPTOR_BYTES:
            raise RuntimeError(
                f"Unexpected byte counts for WRITE {written} and READ {restored}"
            )
        print(
            f"Storage {memory_type} round trip verified. Moved {written} bytes each way."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--memory-type", choices=("dram", "vram", "file"), default="dram"
    )
    args = parser.parse_args()
    file_directory = os.environ.get("NIXL_GDS_TEST_DIR")
    if args.memory_type == "file" and not file_directory:
        parser.error("file mode requires NIXL_GDS_TEST_DIR on a GDS-capable filesystem")
    run(args.memory_type, file_directory)


if __name__ == "__main__":
    main()
