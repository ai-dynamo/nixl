# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Named cases executed in disposable interpreters with real native connectors."""

import sys
import threading
from concurrent.futures import Future
from pathlib import Path

import nixl_store as ns


def check_grant_refusal(peer, scenario):
    store = ns.Connector.connect(peer.socket, b"tenant")
    try:
        target = bytearray(b"??" if scenario == "oversized-get" else b"????????")
        before = bytes(target)
        result = store.get(b"seed", target)
        expected = (
            ns.Status.BUFFER_TOO_SMALL
            if scenario == "oversized-get"
            else ns.Status.PROTOCOL_FAULT
        )
        assert result.status == expected
        assert result.destination_state == ns.DestinationState.UNTOUCHED
        assert result.bytes_copied is None and target == before
    finally:
        store.close()


def check_eof_copy_disposition(peer, scenario):
    store = ns.Connector.connect(peer.socket, b"tenant")
    try:
        target = bytearray(b"????????")
        values = []
        helper = threading.Thread(
            target=lambda: values.append(store.get(b"seed", target))
        )
        helper.start()
        assert peer.event().startswith("REQUEST 1 ")
        assert peer.event().startswith("GRANT 1 ")
        assert peer.event() == "COPY 1 Success"
        if scenario == "unhinted-get":
            peer.command("unhinted")
            assert peer.event() == "UNHINTED"
        peer.command("break")
        assert peer.event() == "BROKEN"
        helper.join(timeout=8)
        assert not helper.is_alive()
        (result,) = values
        expected = (
            ns.Status.COMPLETED
            if scenario == "unhinted-get"
            else ns.Status.OUTCOME_UNKNOWN
        )
        assert result.status == expected
        assert result.destination_state == ns.DestinationState.COMPLETE
        assert result.bytes_copied == 4
        assert target == b"\x00\xff\x02\x03????"
    finally:
        store.close()


def check_batch_eof_preserves_item_outcomes(peer, _scenario):
    targets = [bytearray(b"????????"), bytearray(b"????????")]
    items = [
        ns.GetItem(key, target)
        for key, target in zip((b"missing", b"seed"), targets, strict=True)
    ]
    store = ns.Connector.connect(peer.socket, b"tenant")
    call = Future()

    def read():
        try:
            results = store.get_many(items)
        except BaseException as error:
            call.set_exception(error)
        else:
            call.set_result(results)

    reader = threading.Thread(target=read, daemon=True)
    try:
        reader.start()
        assert peer.event() == "FRAME 2"
        # The peer withholds the second terminal result after the copy.
        pending_events = {"DONE 1", "COPY 2 Success"}
        while pending_events:
            pending_events.discard(peer.event())
        assert not call.done()
        peer.command("break")
        assert peer.event() == "BROKEN"
        results = call.result(timeout=8)

        assert [(r.status, r.destination_state, r.bytes_copied) for r in results] == [
            (ns.Status.MISSING_KEY, ns.DestinationState.UNTOUCHED, None),
            (ns.Status.OUTCOME_UNKNOWN, ns.DestinationState.COMPLETE, 4),
        ]
        assert targets == [b"????????", b"\x00\xff\x02\x03????"]
    finally:
        # The outer harness stops the peer if a failed check leaves the read blocked.
        if call.done() or not reader.is_alive():
            store.close()


def check_missing_service(socket):
    try:
        ns.Connector.connect(socket, b"tenant")
    except OSError:
        pass
    else:
        raise AssertionError("missing service must fail")


def main():
    if sys.argv[1] == check_missing_service.__name__:
        check_missing_service(sys.argv[2])
        return

    from conftest import Peer

    cases = {
        check_grant_refusal.__name__: check_grant_refusal,
        check_eof_copy_disposition.__name__: check_eof_copy_disposition,
        check_batch_eof_preserves_item_outcomes.__name__: check_batch_eof_preserves_item_outcomes,
    }
    case = cases[sys.argv[1]]
    directory, scenario = Path(sys.argv[2]), sys.argv[3]
    peer = Peer(directory, scenario, 64)
    try:
        case(peer, scenario)
    finally:
        peer.stop()


if __name__ == "__main__":
    main()
