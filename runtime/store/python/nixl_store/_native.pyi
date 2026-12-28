# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable, Generator
from typing import (
    Any,
    ClassVar,
    Generic,
    Protocol,
    SupportsFloat,
    SupportsIndex,
    TypeVar,
    overload,
)

from typing_extensions import Buffer, final

_T = TypeVar("_T", covariant=True)
_R = TypeVar("_R", covariant=True)

class _Indexed(Protocol[_T]):
    def __len__(self) -> int: ...
    def __getitem__(self, index: int, /) -> _T: ...

@final
class Status:
    COMPLETED: ClassVar[Status]
    MISSING_KEY: ClassVar[Status]
    PUT_REJECT: ClassVar[Status]
    INSUFFICIENT_CAPACITY: ClassVar[Status]
    VALUE_TOO_LARGE: ClassVar[Status]
    NO_COPY_FN_REGISTERED: ClassVar[Status]
    BUFFER_TOO_SMALL: ClassVar[Status]
    UNSUPPORTED_DEVICE: ClassVar[Status]
    STALE_PLACEMENT_FALLBACK: ClassVar[Status]
    UNEXPECTED_COPY_SPEC: ClassVar[Status]
    NOT_READY: ClassVar[Status]
    TRANSFER_FAILED: ClassVar[Status]
    MUTATION_CONTENTION: ClassVar[Status]
    COPY_FAILED: ClassVar[Status]
    NOT_STARTED: ClassVar[Status]
    COMMIT_REJECTED: ClassVar[Status]
    CANCELLED: ClassVar[Status]
    STALE_PLACEMENT: ClassVar[Status]
    PEER_METADATA_UNAVAILABLE: ClassVar[Status]
    BUSY: ClassVar[Status]
    BACKEND_FAILURE: ClassVar[Status]
    SESSION_EXPIRED: ClassVar[Status]
    INVALID_KEY: ClassVar[Status]
    NAMESPACE_MISMATCH: ClassVar[Status]
    UNSUPPORTED: ClassVar[Status]
    OUTCOME_UNKNOWN: ClassVar[Status]
    INVALID_INPUT: ClassVar[Status]
    DUPLICATE_KEY: ClassVar[Status]
    REENTRY: ClassVar[Status]
    CALLBACK_TIMEOUT: ClassVar[Status]
    INVALID_VALUE_SIZE: ClassVar[Status]
    INVALID_GRANT: ClassVar[Status]
    CLOSED: ClassVar[Status]
    POST_FORK: ClassVar[Status]
    REENTRANT: ClassVar[Status]
    PROTOCOL_FAULT: ClassVar[Status]
    DEADLINE: ClassVar[Status]
    WORKER_FAILED: ClassVar[Status]

@final
class MemoryType:
    CPU_DRAM: ClassVar[MemoryType]

@final
class DestinationState:
    UNTOUCHED: ClassVar[DestinationState]
    MAY_BE_PARTIAL: ClassVar[DestinationState]
    COMPLETE: ClassVar[DestinationState]

@final
class BufferRef:
    @staticmethod
    def from_buffer(obj: object) -> BufferRef: ...
    @staticmethod
    def from_address(
        ptr: SupportsIndex, nbytes: SupportsIndex, device: MemoryType = ...
    ) -> BufferRef: ...
    @property
    def ptr(self) -> int: ...
    @property
    def nbytes(self) -> int: ...
    @property
    def device(self) -> MemoryType: ...

_CopyFunction = Callable[[BufferRef, BufferRef, int], Status]

@final
class PlacementDescriptor:
    @property
    def length(self) -> int: ...
    @property
    def segment_id(self) -> int: ...

@final
class PutResult:
    @property
    def status(self) -> Status: ...
    @property
    def placement_descriptor(self) -> PlacementDescriptor | None: ...

@final
class GetResult:
    @property
    def status(self) -> Status: ...
    @property
    def destination_state(self) -> DestinationState: ...
    @property
    def bytes_copied(self) -> int | None: ...
    @property
    def value(self) -> None: ...
    @property
    def corrected_placement_descriptor(self) -> None: ...

@final
class SizeResult:
    @property
    def status(self) -> Status: ...
    @property
    def size(self) -> int | None: ...

class StoreError(Exception):
    status: Status

@final
class PutItem:
    def __init__(self, key: bytes, value: Buffer | BufferRef, /) -> None: ...

@final
class GetItem:
    def __init__(self, key: bytes, dest: Buffer | BufferRef, /) -> None: ...

@final
class Future(Generic[_R]):
    def done(self) -> bool: ...
    @overload
    def wait(self, timeout: None = ...) -> _R: ...
    @overload
    def wait(self, timeout: SupportsFloat | SupportsIndex) -> _R | Status: ...
    def __await__(self) -> Generator[Any, None, _R]: ...

@final
class Connector:
    def __init__(self, socket: str, namespace: bytes) -> None: ...
    @staticmethod
    def connect(socket: str, namespace: bytes) -> Connector: ...
    def register_copy_fn(
        self, src_device: MemoryType, dst_device: MemoryType, fn: _CopyFunction | None
    ) -> None: ...
    def put(
        self,
        key: bytes,
        value: Buffer | BufferRef,
        /,
        *,
        copy: _CopyFunction | None = ...,
    ) -> PutResult: ...
    def upsert(
        self,
        key: bytes,
        value: Buffer | BufferRef,
        /,
        *,
        copy: _CopyFunction | None = ...,
    ) -> PutResult: ...
    def get(
        self,
        key: bytes,
        dest: Buffer | BufferRef,
        /,
        *,
        copy: _CopyFunction | None = ...,
    ) -> GetResult: ...
    def size_query(self, key: bytes) -> int: ...
    def clear(self, key: bytes) -> Future[Status]: ...
    def put_many(
        self, items: _Indexed[PutItem], *, copy: _CopyFunction | None = ...
    ) -> list[PutResult]: ...
    def upsert_many(
        self, items: _Indexed[PutItem], *, copy: _CopyFunction | None = ...
    ) -> list[PutResult]: ...
    def get_many(
        self, items: _Indexed[GetItem], *, copy: _CopyFunction | None = ...
    ) -> list[GetResult]: ...
    def size_query_many(self, keys: _Indexed[bytes]) -> list[SizeResult]: ...
    def clear_many(self, keys: _Indexed[bytes]) -> Future[list[Status]]: ...
    def close(self) -> None: ...
