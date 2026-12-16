# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import array
import ctypes
import gc
import os
import signal
import sys
import threading
import weakref

import nixl_store as ns
import pytest


def test_cpu_get_writes_exact_value_and_preserves_tail(peer_factory):
    assert hasattr(ns, "BufferRef"), "native buffer binding is missing"
    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")
    target = bytearray(b"????????")
    result = store.get(b"seed", target)
    assert result.status == ns.Status.COMPLETED
    assert result.destination_state == ns.DestinationState.COMPLETE
    assert result.bytes_copied == 4
    assert result.value is None
    assert target == b"\x00\xff\x02\x03????"
    peer.done(1)
    store.close()


def test_typed_export_raw_address_and_native_undersize(peer_factory):
    assert hasattr(ns, "BufferRef"), "native buffer binding is missing"
    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")
    target = array.array("I", [0, 0])
    result = store.get(b"seed", target)
    assert result.status == ns.Status.COMPLETED
    assert memoryview(target).cast("B").tobytes() == b"\x00\xff\x02\x03\x00\x00\x00\x00"
    peer.done(1)
    raw = (ctypes.c_ubyte * 8)(*[63] * 8)
    view = ns.BufferRef.from_address(ctypes.addressof(raw), ctypes.sizeof(raw))
    assert view.nbytes == ctypes.sizeof(raw)
    assert store.get(b"seed", view).status == ns.Status.COMPLETED
    assert bytes(raw) == b"\x00\xff\x02\x03????"
    peer.done(2)
    ctypes.memset(ctypes.addressof(raw), ord("?"), ctypes.sizeof(raw))
    small = ns.BufferRef.from_address(ctypes.addressof(raw), 2)
    result = store.get(b"seed", small)
    assert result.status == ns.Status.BUFFER_TOO_SMALL
    assert result.destination_state == ns.DestinationState.UNTOUCHED
    assert bytes(raw) == b"????????"
    assert peer.event().startswith("REQUEST 3 ")
    assert peer.event() == "DONE 3"
    store.close()


@pytest.mark.parametrize("representation", ["direct", "reference"])
@pytest.mark.parametrize("invalid", ["readonly", "strided"])
def test_buffer_representation_checks(peer_factory, invalid, representation):
    peer = peer_factory()
    store = ns.Connector.connect(peer.socket, b"tenant")
    value = b"readonly" if invalid == "readonly" else memoryview(bytearray(8))[::2]
    with pytest.raises(BufferError):
        target = (
            ns.BufferRef.from_buffer(value) if representation == "reference" else value
        )
        store.get(b"seed", target)
    assert store.size_query(b"seed") == 4
    assert peer.event().startswith("REQUEST 1 ")
    assert peer.event() == "DONE 1"
    store.close()


@pytest.mark.parametrize(
    "pointer, nbytes",
    [
        (0, 8),
        (sys.maxsize - 2, 8),
        (1, sys.maxsize + 1),
        pytest.param(2 * sys.maxsize + 1, 1, id="address-plus-length-overflow"),
    ],
)
def test_raw_buffer_range_is_validated_at_construction(pointer, nbytes):
    with pytest.raises(ValueError):
        ns.BufferRef.from_address(pointer, nbytes)


@pytest.mark.usefixtures("python_buffer_flags")
def test_export_lifetime_and_gc_cycle():
    assert hasattr(ns, "BufferRef"), "native buffer binding is missing"
    released = []

    class Exporter:
        def __buffer__(self, flags):
            return memoryview(bytearray(8))

        def __release_buffer__(self, view):
            released.append(True)

    exporter = Exporter()
    observed = weakref.ref(exporter)
    buffer = ns.BufferRef.from_buffer(exporter)
    del exporter
    gc.collect()
    assert observed() is not None and released == []
    observed().buffer = buffer
    del buffer
    gc.collect()
    assert observed() is None and released == [True]


@pytest.mark.usefixtures("python_buffer_flags")
def test_inherited_buffer_rejects_and_child_drop_skips_release(peer_factory):
    released = []

    class Exporter:
        def __init__(self, label):
            self.label, self.target = label, bytearray(8)

        def __buffer__(self, flags):
            return memoryview(self.target)

        def __release_buffer__(self, view):
            released.append(self.label)

    buffer = ns.BufferRef.from_buffer(Exporter("used"))
    dropped = {"buffer": ns.BufferRef.from_buffer(Exporter("dropped"))}
    storage = (ctypes.c_char * 8)()
    raw = ns.BufferRef.from_address(ctypes.addressof(storage), ctypes.sizeof(storage))
    peer = peer_factory()
    child = os.fork()
    if child == 0:
        signal.alarm(3)
        try:
            store = ns.Connector.connect(peer.socket, b"tenant")
            operations = (
                lambda: buffer.ptr,
                lambda: buffer.device,
                lambda: raw.ptr,
                lambda: buffer.nbytes,
                lambda: store.put(b"new", buffer),
                lambda: store.get(b"seed", buffer),
                lambda: store.get(b"seed", raw),
                lambda: store.get_many([ns.GetItem(b"seed", buffer)]),
            )
            for operation in operations:
                try:
                    operation()
                except RuntimeError:
                    continue
                os._exit(2)
            store.close()
            # Dropping an inherited export must not run the exporter's release.
            dropped.clear()
            gc.collect()
        except BaseException:
            os._exit(3)
        os._exit(4 if released else 0)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    assert buffer.ptr != 0 and released == []
    dropped.clear()
    gc.collect()
    assert released == ["dropped"]


@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
def test_signal_wait_retains_direct_export_until_native_readiness(peer_factory, batch):
    assert hasattr(ns, "BufferRef"), "native buffer binding is missing"
    peer = peer_factory("pin-read")
    store = ns.Connector.connect(peer.socket, b"tenant")
    target = bytearray(8)
    caught = threading.Event()
    errors = []

    def interrupt(signum, frame):
        caught.set()
        raise KeyboardInterrupt

    def release():
        try:
            assert peer.event().startswith("REQUEST 1 ")
            assert peer.event() == "PIN 1"
            os.kill(os.getpid(), signal.SIGUSR1)
            assert caught.wait(3)
            try:
                target.extend(b"x")
            except BufferError:
                pass
            else:
                errors.append("destination export released before ended access")
        except BaseException as exc:
            errors.append(f"helper failed: {exc!r}")
        finally:
            peer.command("release")

    if batch:
        item = ns.GetItem(b"seed", target)
    target.extend(b"?")  # Constructing a batch item does not pin its exporter.
    previous = signal.signal(signal.SIGUSR1, interrupt)
    helper = threading.Thread(target=release)
    helper.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            if batch:
                store.get_many([item])
            else:
                store.get(b"seed", target)
    finally:
        signal.signal(signal.SIGUSR1, previous)
        helper.join(timeout=8)
    assert not helper.is_alive() and not errors, errors
    assert target[:4] == b"\x00\xff\x02\x03"
    target.extend(b"x")
    assert peer.event().startswith("GRANT 1 ")
    assert peer.event() == "COPY 1 Success"
    assert peer.event() == "DONE 1"
    store.close()


def test_failed_buffer_acquisition_frees_native_metadata():
    # Isolated glibc accounting distinguishes a native Box leak from Python caches.
    import subprocess
    import sys

    script = r"""
import ctypes
import nixl_store as ns
libc = ctypes.CDLL("libc.so.6")
try:
    heap_info = libc.mallinfo2
    field_type = ctypes.c_size_t
except AttributeError:
    # glibc 2.28 only has mallinfo. The isolated test process is far below 2 GiB.
    heap_info = libc.mallinfo
    field_type = ctypes.c_int
class Info(ctypes.Structure):
    _fields_ = [(name, field_type) for name in
        "arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost".split()]
heap_info.restype = Info
def refused(count):
    for _ in range(count):
        try:
            ns.BufferRef.from_buffer(object())
        except TypeError:
            pass
refused(10000)
before = heap_info().uordblks
refused(50000)
after = heap_info().uordblks
assert before >= 0 and after >= 0, (before, after)
growth = after - before
assert growth < 262144, growth
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=10)
