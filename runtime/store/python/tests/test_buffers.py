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


@pytest.mark.parametrize("hook", ["buffer", "release", "error"])
@pytest.mark.usefixtures("python_buffer_flags")
def test_export_hooks_fork_reject_without_inherited_cleanup(hook):
    assert hasattr(ns, "BufferRef"), "native buffer binding is missing"
    parent = os.getpid()
    children = []

    def fork_here():
        child = os.fork()
        if child == 0:
            signal.alarm(3)
        else:
            children.append(child)

    class Exporter:
        def __buffer__(self, flags):
            if hook in ("buffer", "error"):
                fork_here()
                if hook == "error":
                    raise ValueError("export failed")
                return memoryview(bytearray(8))
            return memoryview(bytearray(8))[::2]

        def __release_buffer__(self, view):
            if hook == "release":
                fork_here()

    failure = None
    try:
        ns.BufferRef.from_buffer(Exporter())
    except RuntimeError:
        if os.getpid() != parent:
            os._exit(0)
        raise
    except (BufferError, ValueError) as error:
        if os.getpid() != parent:
            os._exit(2)
        failure = error
    else:
        if os.getpid() != parent:
            os._exit(3)
    assert len(children) == 1
    assert os.waitstatus_to_exitcode(os.waitpid(children[0], 0)[1]) == 0
    assert (
        type(failure)
        is {"buffer": type(None), "release": BufferError, "error": ValueError}[hook]
    )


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


@pytest.mark.usefixtures("python_buffer_flags")
def test_release_hook_fork_abandons_remaining_export_owners():
    parent = os.getpid()
    children = []
    read, write = os.pipe()

    class Exporter:
        def __buffer__(self, flags):
            return memoryview(bytearray(8))

        def __release_buffer__(self, view):
            child = os.fork()
            if child == 0:
                os.close(read)
                signal.alarm(3)
            else:
                children.append(child)

        def __del__(self):
            if os.getpid() != parent:
                os.write(write, b"INHERITED DESTRUCTOR")

    buffer = ns.BufferRef.from_buffer(Exporter())
    del buffer
    if os.getpid() != parent:
        os.write(write, b"OK")
        os._exit(0)
    os.close(write)
    assert len(children) == 1
    assert os.waitstatus_to_exitcode(os.waitpid(children[0], 0)[1]) == 0
    assert os.read(read, 256) == b"OK"
    os.close(read)


@pytest.mark.parametrize("arg", ["ptr", "nbytes"])
@pytest.mark.parametrize("raises", [False, True])
def test_integer_hooks_preserve_origin_pid_on_success_and_error(arg, raises):
    raw = (ctypes.c_ubyte * 8)()
    ptr = ctypes.addressof(raw)
    nbytes = ctypes.sizeof(raw)
    parent = os.getpid()
    children = []

    class Integer:
        def __index__(self):
            child = os.fork()
            if child == 0:
                signal.alarm(3)
            else:
                children.append(child)
            if raises:
                raise ValueError("conversion failed")
            return ptr if arg == "ptr" else nbytes

    buffer = None
    failure = None
    try:
        buffer = ns.BufferRef.from_address(
            Integer() if arg == "ptr" else ptr,
            Integer() if arg == "nbytes" else nbytes,
        )
    except RuntimeError as error:
        if os.getpid() != parent:
            os._exit(0)
        failure = error
    except ValueError as error:
        if os.getpid() != parent:
            os._exit(2)
        failure = error
    else:
        if os.getpid() != parent:
            os._exit(3)

    assert len(children) == 1
    assert os.waitstatus_to_exitcode(os.waitpid(children[0], 0)[1]) == 0
    if raises:
        assert isinstance(failure, ValueError) and str(failure) == "conversion failed"
    else:
        assert failure is None
        assert (buffer.ptr, buffer.nbytes) == (ptr, nbytes)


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
