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

"""Run compressed GPU WRITE and READ transfers between two UCX peers using NVCOMP."""

import time

import torch

from nixl import (
    nixl_agent,
    nixl_agent_config,
    nixl_operations_agent,
    nixl_operations_agent_config,
    nixl_thread_sync_t,
    opCompressLossless,
    opDecompressLossless,
    opXfer,
)


def run():
    cfg = nixl_agent_config(
        backends=["UCX"],
        sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_RW,
    )
    initiator = nixl_agent("operations-initiator", cfg)
    peer = nixl_agent("operations-peer", cfg)
    for base in (initiator, peer):
        base.create_backend("NVCOMP")

    local_ops = nixl_operations_agent(
        nixl_operations_agent_config(agent=initiator, capture_telemetry=True)
    )
    peer_ops = nixl_operations_agent(nixl_operations_agent_config(agent=peer))
    local = torch.full((1 << 20,), 3, dtype=torch.float16, device="cuda")
    remote = torch.full_like(local, -1)
    local_reg = initiator.register_memory(local)
    remote_reg = peer.register_memory(remote)
    initiator.add_remote_agent(peer.get_agent_metadata())
    peer.add_remote_agent(initiator.get_agent_metadata())
    remote_desc = initiator.deserialize_descs(
        peer.get_serialized_descs(remote_reg.trim())
    )
    ops = [opCompressLossless(), opXfer(), opDecompressLossless()]

    for direction, source, destination, value in (
        ("WRITE", local, remote, 3),
        ("READ", remote, local, 7),
    ):
        source.fill_(value)
        destination.fill_(-1)
        torch.cuda.synchronize()
        done = f"{direction} complete".encode()
        handle = local_ops.initialize_xfer(
            direction,
            local_reg.trim(),
            remote_desc,
            peer.name,
            done,
            ops=ops,
        )
        status = local_ops.transfer(handle)
        if status != "PROC":
            raise RuntimeError(f"{direction} post returned {status}")
        deadline = time.monotonic() + 30
        messages = []
        while True:
            messages.extend(peer_ops.get_new_notifs().get(initiator.name, []))
            status = local_ops.check_xfer_state(handle)
            if status == "DONE" and messages:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"{direction} status {status}, received {len(messages)} notifications"
                )
            time.sleep(0.001)
        if messages != [done]:
            raise RuntimeError(f"Unexpected {direction} notifications: {messages}")
        minimum, maximum = torch.aminmax(source)
        if minimum.item() != value or maximum.item() != value:
            raise RuntimeError(f"{direction} source no longer contains {value}")
        if not torch.equal(source, destination):
            raise RuntimeError(f"{direction} readback differs from the source")
        telemetry = local_ops.get_xfer_telemetry(handle)
        if telemetry is None:
            raise RuntimeError(f"{direction} completed without telemetry")
        wire_bytes = telemetry.totalBytes
        if not 0 < wire_bytes < source.numel() * source.element_size():
            raise RuntimeError(f"{direction} moved an unexpected {wire_bytes} bytes")
        local_ops.release_xfer_handle(handle)
        print(f"{direction}: verified {wire_bytes} compressed bytes")

    del local_ops, peer_ops, handle
    initiator.remove_remote_agent(peer.name)
    peer.remove_remote_agent(initiator.name)
    initiator.deregister_memory(local_reg)
    peer.deregister_memory(remote_reg)


if __name__ == "__main__":
    run()
