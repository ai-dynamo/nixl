# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import socket

MAX_FRAME = 1024 * 1024


class Channel:
    """Bounded JSON lines for rendezvous and test control."""

    def __init__(self, peer, messages, run):
        self.peer = peer
        self.messages = messages
        self.run = run
        self.broken = False

    def _abort(self):
        # The buffered reader still holds the socket open. Shutdown notifies the other host.
        self.broken = True
        try:
            self.peer.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def _check_open(self):
        if self.broken:
            raise RuntimeError("Rendezvous channel is closed")

    def send(self, step, **fields):
        self._check_open()
        frame = json.dumps(dict(run=self.run, step=step, **fields)).encode() + b"\n"
        try:
            if len(frame) > MAX_FRAME:
                raise RuntimeError(f"Rendezvous frame too large for {step}")
            self.peer.sendall(frame)
        except (OSError, RuntimeError):
            self._abort()
            raise

    def receive(self, step=None):
        self._check_open()
        try:
            line = self.messages.readline(MAX_FRAME)
            if not line.endswith(b"\n"):
                raise RuntimeError(
                    f"Incomplete or oversized rendezvous frame for {step}",
                )
            message = json.loads(line)
            if (
                not isinstance(message, dict)
                or message.get("run") != self.run
                or not isinstance(message.get("step"), str)
                or (step is not None and message["step"] != step)
            ):
                raise RuntimeError(f"Unexpected rendezvous message for {step}")
        except (OSError, ValueError, RuntimeError):
            self._abort()
            raise
        return message
