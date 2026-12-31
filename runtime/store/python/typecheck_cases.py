# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Static regression cases checked against the installed wheel by mypy."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any, SupportsFloat

import nixl_store as ns
from typing_extensions import assert_type


class FloatTimeout:
    def __float__(self) -> float:
        return 0.1


def check_results(
    store: ns.Connector, keys: list[bytes], timeout: SupportsFloat | None
) -> None:
    scalar = store.clear(b"key")
    batch = store.clear_many(keys)
    assert_type(scalar, ns.Future[ns.Status])
    assert_type(batch, ns.Future[list[ns.Status]])
    assert_type(scalar.wait(), ns.Status)
    assert_type(scalar.wait(None), ns.Status)
    assert_type(scalar.wait(0), ns.Status)
    assert_type(batch.wait(), list[ns.Status])
    assert_type(batch.wait(timeout=None), list[ns.Status])
    assert_type(batch.wait(0), list[ns.Status] | ns.Status)
    assert_type(batch.wait(timeout=FloatTimeout()), list[ns.Status] | ns.Status)
    assert_type(batch.wait(timeout), list[ns.Status] | ns.Status)
    assert_type(scalar.__await__(), Generator[Any, None, ns.Status])
    assert_type(batch.__await__(), Generator[Any, None, list[ns.Status]])
    for status in batch.wait():
        assert_type(status, ns.Status)
    scalar.wait()[0]  # type: ignore[index]
    for _ in scalar.wait():  # type: ignore[attr-defined]
        pass
    for _ in batch.wait(timeout=0):  # type: ignore[union-attr]
        pass


async def check_await(store: ns.Connector, keys: list[bytes]) -> None:
    assert_type(await store.clear(b"key"), ns.Status)
    assert_type(await store.clear_many(keys), list[ns.Status])


def check_data(
    store: ns.Connector, key: bytes, target: bytearray, ptr: int, copy: ns.CopyFunction
) -> None:
    reference = ns.BufferRef.from_address(ptr, nbytes=4)
    assert_type(reference.nbytes, int)
    assert_type(store.put(key, memoryview(target)), ns.PutResult)
    assert_type(store.upsert(key, reference, copy=copy), ns.PutResult)
    assert_type(store.get(key, target, copy=copy), ns.GetResult)
    assert_type(store.get(key, reference, copy=None), ns.GetResult)
    assert_type(
        store.put_many([ns.PutItem(key, reference)], copy=copy), list[ns.PutResult]
    )
    assert_type(
        store.get_many([ns.GetItem(key, target)], copy=copy), list[ns.GetResult]
    )
    ns.BufferRef.from_address(ptr)  # type: ignore[call-arg]
    store.put(key, target, size=4)  # type: ignore[call-arg]
    store.get(key, target, mem_copy_f=copy)  # type: ignore[call-arg]
    store.put(key, value=target)  # type: ignore[call-arg]
    store.upsert(key, value=target)  # type: ignore[call-arg]
    store.get(key, dest=target)  # type: ignore[call-arg]
    ns.PutItem(key, value=target)  # type: ignore[call-arg]
    ns.GetItem(key, dest=target)  # type: ignore[call-arg]


def check_buffer_arguments(store: ns.Connector) -> None:
    assert_type(store.put(b"key", b"value"), ns.PutResult)
    assert_type(store.upsert(b"key", memoryview(b"value")), ns.PutResult)
    assert_type(ns.PutItem(b"key", bytearray(b"value")), ns.PutItem)
    store.put(b"key", object())  # type: ignore[arg-type]
    store.upsert(b"key", object())  # type: ignore[arg-type]
    ns.PutItem(b"key", object())  # type: ignore[arg-type]
