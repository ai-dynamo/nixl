# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Readiness observation only; the Rust Connector independently executes clear."""

import asyncio


def await_future(future):
    return observe(future).__await__()


async def observe(future):
    while not future.done():
        await asyncio.sleep(0.005)
    return future.wait(0)
