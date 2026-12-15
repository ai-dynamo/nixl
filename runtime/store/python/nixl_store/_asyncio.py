# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Readiness observation only; the Rust Connector independently executes clear."""

import asyncio


def await_future(future):
    future._check_process()
    observer = iterator = None
    try:
        observer = future._check_process(observe(future))
        iterator = future._check_process(observer.__await__())
        # Observer cleanup can execute Python, so guard the retained iterator next.
        observer = None
        return future._check_process(iterator)
    except BaseException as error:
        future._check_process((observer, iterator, error))
        raise


async def observe(future):
    while not future.done():
        await asyncio.sleep(0.005)
    return future.wait(0)
