# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared observation checks for explicit peer and real-service tests."""

import asyncio

import nixl_store as ns
import pytest


@pytest.fixture
def cancel_observer():
    async def cancel(future):
        async def observe():
            return await future

        task = asyncio.create_task(observe())
        await asyncio.sleep(0)
        if task.cancel():
            with pytest.raises(asyncio.CancelledError):
                await task
            return True
        assert await task == ns.Status.COMPLETED
        return False

    return cancel


@pytest.fixture
def cpu_copy():
    import ctypes

    import nixl_store as ns

    def copy(dst, src, size):
        ctypes.memmove(dst.ptr, src.ptr, size)
        return ns.Status.COMPLETED

    return copy


@pytest.fixture
def disposable_callback_case(request):
    import os
    import subprocess
    import sys

    selector = f"{request.path}::{request.node.name}"

    def run():
        if os.environ.get("NIXL_STORE_CALLBACK_CASE") == selector:
            return False
        env = dict(os.environ, NIXL_STORE_CALLBACK_CASE=selector)
        result = subprocess.run(
            [sys.executable, "-m", "pytest", selector, "-q", "--import-mode=importlib"],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return True

    return run
