# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The optional traceparent of batch_store/batch_load/batch_exists and its OpenTelemetry default."""

import ctypes
import importlib.util
import mmap
import unittest
from time import monotonic, sleep
from unittest.mock import Mock, patch

from nixl.ssd_pooling import Agent, ObjectDescriptor, TransferHandle

TRACE_ID = "0af7651916cd43dd8448eb211c80319c"
TRACEPARENT = f"00-{TRACE_ID}-b7ad6b7169203331-01"
POOL = mmap.mmap(-1, 1 << 20)
BASE = ctypes.addressof(ctypes.c_char.from_buffer(POOL))
HAVE_OTEL = importlib.util.find_spec("opentelemetry") is not None


class TraceparentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.agent = Agent({"name": "py-trace"})
        self.addCleanup(self.agent.close)
        self.agent.register_memory([(BASE, 4096, 0)])
        self.objects: list[ObjectDescriptor] = [
            {"key": b"key", "buffer": (BASE, 4096, 0)}
        ]

    def finish(self, handle: TransferHandle) -> str:
        deadline = monotonic() + 10
        status = self.agent.poll(handle)
        while status == "IN_PROG" and monotonic() < deadline:
            sleep(0.001)
            status = self.agent.poll(handle)
        self.agent.release(handle)
        return status

    def test_batches_accept_any_traceparent(self) -> None:
        # A diskless Agent: stores are ERROR, loads and exists NOT_FOUND. Telemetry is off in
        # the tests, so the string is only passed through; invalid ones are not errors.
        for traceparent in (TRACEPARENT, "", "not a traceparent", None):
            with self.subTest(traceparent=traceparent):
                expected = {
                    self.agent.batch_store: "ERROR",
                    self.agent.batch_load: "NOT_FOUND",
                    self.agent.batch_exists: "NOT_FOUND",
                }
                for submit, status in expected.items():
                    handle = submit(self.objects, traceparent=traceparent)
                    self.assertEqual(self.finish(handle), status)
        self.assertEqual(
            self.finish(self.agent.batch_exists([], TRACEPARENT)), "SUCCESS"
        )

    @unittest.skipUnless(HAVE_OTEL, "opentelemetry is not installed")
    def test_current_span_is_the_default_parent(self) -> None:
        from opentelemetry import trace

        context = trace.SpanContext(
            trace_id=int(TRACE_ID, 16),
            span_id=0xB7AD6B7169203331,
            is_remote=False,
            trace_flags=trace.TraceFlags(trace.TraceFlags.SAMPLED),
        )
        native = Mock()
        native.batch_load.return_value = 7
        native.batch_store.return_value = 7
        native.batch_exists.return_value = 7
        with patch.object(self.agent, "_agent", native):
            with trace.use_span(trace.NonRecordingSpan(context)):
                self.agent.batch_load(self.objects)
                self.agent.batch_exists(self.objects, "")  # Explicit values win.
            self.agent.batch_load(self.objects)  # No current span: a new trace.
            self.agent.batch_store(self.objects, "explicit")
        passed = [call.args[1] for call in native.mock_calls]
        self.assertEqual(passed, [TRACEPARENT, "", "", "explicit"])


if __name__ == "__main__":
    unittest.main()
