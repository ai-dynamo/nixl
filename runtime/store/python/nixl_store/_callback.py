# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Passive admission checks; Rust owns callback selection and execution."""

from functools import partial
from inspect import iscoroutinefunction
from types import FunctionType, MethodType

# Use built-in descriptors directly: class attribute reads can run metaclass hooks.
_mro_get = vars(type)["__mro__"].__get__
_dict_get = vars(type)["__dict__"].__get__
_missing = object()


def is_async_copy(callback):
    """Recognize known coroutine callables without invoking user attribute hooks."""
    seen = set()
    while id(callback) not in seen:
        seen.add(id(callback))
        kind = type(callback)
        if kind is FunctionType:
            namespace = callback.__dict__
            if type(namespace) is not dict or any(
                type(name) is not str for name in namespace
            ):
                return False
            return iscoroutinefunction(callback)
        if kind is classmethod:
            callback = callback.__func__
            # classmethod can delegate binding to an arbitrary wrapped descriptor.
            if type(callback) is not FunctionType:
                return False
            continue
        if kind is MethodType or kind is staticmethod:
            callback = callback.__func__
            continue
        if kind is partial:
            callback = callback.func
            continue

        for base in _mro_get(kind):
            namespace = _dict_get(base)
            # Unusual keys can execute equality hooks during dictionary lookup.
            if any(type(name) is not str for name in namespace):
                return False
            raw = namespace.get("__call__", _missing)
            if raw is not _missing:
                break
        else:
            return False

        raw_kind = type(raw)
        if not (
            raw_kind is FunctionType
            or raw_kind is MethodType
            or raw_kind is partial
            or raw_kind is staticmethod
            or raw_kind is classmethod
        ):
            # Binding an unknown descriptor could return a different callable.
            return False
        callback = raw
    return False
