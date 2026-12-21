# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OTLP/HTTP export of the Rust module (built with the cargo feature `otel`).

Starts a fake collector on a loopback port, points an Agent at it with the standard
OTEL_* variables, runs a store and a load with an explicit traceparent and checks that the
collector received protobuf traces (with the batch spans in the caller's trace) and metrics.
Run through tools/run_otel_check.sh.
"""

import ctypes
import http.server
import os
import sys
import tempfile
import threading
import time

TRACE_ID = "0af7651916cd43dd8448eb211c80319c"
TRACEPARENT = f"00-{TRACE_ID}-b7ad6b7169203331-01"
BLOCK = 4096


class Collector(http.server.BaseHTTPRequestHandler):
    posts: list[tuple[str, str, bytes]] = []

    def do_POST(self) -> None:  # noqa: N802
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        Collector.posts.append((self.path, self.headers.get("Content-Type", ""), body))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-protobuf")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args: object) -> None:
        pass


def run_agent() -> None:
    from nixl.ssd_pooling import Agent

    with tempfile.TemporaryDirectory() as directory:
        agent = Agent(
            {
                "name": "otel-check",
                "staging_slot_bytes": 2 * BLOCK,
                "disks": [
                    {
                        "path": os.path.join(directory, "disk.bin"),
                        "create": True,
                        "capacity_bytes": 1 << 20,
                        "unit_bytes": BLOCK,
                    }
                ],
            }
        )
        buffer = ctypes.create_string_buffer(2 * BLOCK)
        address = ctypes.addressof(buffer)
        agent.register_memory([(address, len(buffer), 0)])
        ctypes.memmove(address, b"x" * 100, 100)
        for op, objects in (
            (agent.batch_store, [{"key": b"k", "buffer": (address, 100, 0)}]),
            (agent.batch_load, [{"key": b"k", "buffer": (address + BLOCK, 100, 0)}]),
        ):
            handle = op(objects, traceparent=TRACEPARENT)  # type: ignore[operator]
            deadline = time.monotonic() + 10
            while agent.poll(handle) == "IN_PROG" and time.monotonic() < deadline:
                time.sleep(0.001)
            assert agent.poll(handle) == "SUCCESS", agent.poll(handle)
            agent.release(handle)
        time.sleep(
            0.5
        )  # A few metric export intervals: the gauges are sampled while it lives.
        agent.close()  # Flushes and shuts the SDK down.


def main() -> int:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Collector)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = f"http://127.0.0.1:{server.server_port}"
    os.environ["OTEL_SERVICE_NAME"] = "nixl_ssd_pooling-check"
    os.environ["OTEL_METRIC_EXPORT_INTERVAL"] = "200"
    run_agent()
    time.sleep(0.5)
    posts = Collector.posts
    paths = {path for path, _, _ in posts}
    print(f"collector received {len(posts)} requests: {sorted(paths)}")
    failures = []
    if "/v1/traces" not in paths:
        failures.append("no /v1/traces request")
    if "/v1/metrics" not in paths:
        failures.append("no /v1/metrics request")
    if any(ctype != "application/x-protobuf" for _, ctype, _ in posts):
        failures.append("not application/x-protobuf")
    traces = b"".join(body for path, _, body in posts if path == "/v1/traces")
    metrics = b"".join(body for path, _, body in posts if path == "/v1/metrics")
    for text in (
        b"nixl.ssd_pooling.batch_store",
        b"nixl.ssd_pooling.batch_load",
        b"nixl_ssd_pooling-check",
    ):
        if text not in traces:
            failures.append(f"{text!r} missing in the traces")
    if bytes.fromhex(TRACE_ID) not in traces:
        failures.append("the caller's trace id is missing in the traces")
    for text in (
        b"nixl.ssd_pooling.batch.duration",
        b"nixl.ssd_pooling.store.local.bytes",
        b"nixl.ssd_pooling.staging.slots",
    ):
        if text not in metrics:
            failures.append(f"{text!r} missing in the metrics")
    for failure in failures:
        print("FAIL", failure, file=sys.stderr)
    server.shutdown()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
