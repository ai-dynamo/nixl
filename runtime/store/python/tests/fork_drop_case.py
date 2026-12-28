# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Disposable interpreter for the fork/drop test, independent of pytest teardown."""

import gc
import os
import signal
import sys

import nixl_store as ns


def main():
    signal.alarm(15)
    store = ns.Connector.connect(sys.argv[1], b"tenant")
    completed = store.clear(b"missing")
    assert completed.wait() == ns.Status.MISSING_KEY
    pending = store.clear(b"seed")
    assert input() == "fork"
    assert not pending.done()
    child = os.fork()
    if child == 0:
        signal.alarm(5)
        del store, pending, completed
        gc.collect()
        sys.exit(0)

    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    print("child exited", flush=True)
    assert pending.wait() == ns.Status.COMPLETED
    assert store.put(b"after", b"live").status == ns.Status.COMPLETED
    dest = bytearray(4)
    assert store.get(b"after", dest).status == ns.Status.COMPLETED
    assert dest == b"live"
    store.close()


if __name__ == "__main__":
    main()
