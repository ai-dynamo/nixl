# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public Agent API tests with remote Agents running in separate processes."""

from __future__ import annotations

import time

from peer_fixture import PeerProcessTestCase

from nixl.ssd_pooling import Agent, Endpoint


class PeerPoolTest(PeerProcessTestCase):
    def ask(self, local: Agent, owner: str) -> str:
        """Run an EXISTS against `owner`; a dead peer ends it with ERROR."""
        handle = local.batch_exists(
            [{"namespace": "kv", "key": b"probe", "location_hints": [owner]}]
        )
        deadline = time.monotonic() + 10
        while local.poll(handle) == "IN_PROG":
            self.assertLess(time.monotonic(), deadline, "exists did not finish")
            time.sleep(0.005)
        status = local.get_results(handle)["objects"][0][1]["status"]
        local.release(handle)
        return status

    def test_peer_process_restart(self) -> None:
        local = self.agent("local")
        local_endpoint: Endpoint = {"transfer": local.info()["transfer"]}
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                process, endpoint = self.remote(
                    backend, "remote", peers={"local": local_endpoint}
                )
                local.add_peer("remote", endpoint)
                self.wait_state(local, "remote", "connected")
                self.wait_remote_state(process, "local", "connected")
                self.assertEqual(self.ask(local, "remote"), "NOT_FOUND")
                process.kill()
                process.wait(timeout=5)
                # Nothing is probed while idle: a request finds out that the peer is gone.
                self.assertEqual(self.ask(local, "remote"), "ERROR")
                self.wait_state(local, "remote", "failed")
                replacement, replacement_endpoint = self.remote(
                    backend, "remote", peers={"local": local_endpoint}
                )
                local.update_peer("remote", replacement_endpoint)
                self.wait_state(local, "remote", "connected")
                self.wait_remote_state(replacement, "local", "connected")
                self.assertEqual(self.ask(local, "remote"), "NOT_FOUND")
                local.remove_peer("remote")
                self.stop_remote(replacement)

    def test_peer_endpoint_update_and_remove(self) -> None:
        local = self.agent("local")
        local_endpoint: Endpoint = {"transfer": local.info()["transfer"]}
        for backend in ("python", "native"):
            with self.subTest(backend=backend):
                old_process, old_endpoint = self.remote(
                    backend, "remote", peers={"local": local_endpoint}
                )
                local.add_peer("remote", old_endpoint)
                self.wait_state(local, "remote", "connected")
                old_process.kill()
                old_process.wait(timeout=5)

                new_process, new_endpoint = self.remote(
                    backend, "remote", peers={"local": local_endpoint}
                )
                local.update_peer("remote", new_endpoint)
                self.wait_state(local, "remote", "connected")
                self.assertEqual(local.get_peers()["remote"]["endpoint"], new_endpoint)

                local.remove_peer("remote")
                local.remove_peer("remote")
                self.assertEqual(local.get_peers(), {})
                self.stop_remote(new_process)
