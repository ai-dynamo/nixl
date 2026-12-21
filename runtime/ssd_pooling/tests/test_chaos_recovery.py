# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the chaos test accepts of a restarted node's recovered keys (no Agent needed)."""

from __future__ import annotations

import unittest

import chaos_common as cc

KEYS = 100


def keys(*ids: int) -> set[bytes]:
    return {cc.key_bytes(i) for i in ids}


class ValidKeyTest(unittest.TestCase):
    def test_key_space(self) -> None:
        self.assertTrue(cc.valid_key(cc.key_bytes(0), KEYS))
        self.assertTrue(cc.valid_key(cc.key_bytes(KEYS - 1), KEYS))
        self.assertFalse(cc.valid_key(cc.key_bytes(KEYS), KEYS))
        self.assertFalse(cc.valid_key(b"chaos-key-12", KEYS))
        self.assertFalse(cc.valid_key(b"other-0000001", KEYS))
        self.assertFalse(cc.valid_key(b"chaos-key-000000x", KEYS))
        self.assertTrue(cc.valid_key(b"cd-00-0000-00003", KEYS))  # dead-owner probe
        self.assertFalse(cc.valid_key(b"cd-00-0000", KEYS))
        self.assertTrue(
            all(cc.valid_key(cc.key_bytes(i), 10**7) for i in (0, 9, 99999))
        )


class CheckRecoveryTest(unittest.TestCase):
    def check(
        self,
        mode: str,
        replayed: set[bytes],
        got: set[bytes] | None = None,
        expected: set[bytes] | None = None,
        floor: set[bytes] | None = None,
    ) -> str | None:
        return cc.check_recovery(
            mode,
            replayed,
            replayed if got is None else got,
            expected or set(),
            floor or set(),
            KEYS,
        )

    def test_fresh_disk_recovers_nothing(self) -> None:
        self.assertIsNone(self.check("fresh", set()))
        self.assertIsNone(self.check("fresh", set(), got=keys(1)))  # stored by peers
        self.assertIsNotNone(self.check("fresh", keys(1)))

    def test_clean_close_recovers_exactly_its_keys(self) -> None:
        self.assertIsNone(self.check("clean", keys(1, 2), expected=keys(1, 2)))
        self.assertIsNone(
            self.check("clean", keys(1), got=keys(1, 2), expected=keys(1, 2))
        )
        self.assertIsNotNone(self.check("clean", keys(1), expected=keys(1, 2)))
        self.assertIsNotNone(self.check("clean", keys(1, 3), expected=keys(1, 2)))

    def test_unclean_exit_recovers_a_snapshot(self) -> None:
        # Nothing known: whatever the snapshot holds, also nothing, is acceptable.
        self.assertIsNone(self.check("unclean", set()))
        self.assertIsNone(self.check("unclean", keys(1, 2, 3)))
        # The keys of the last clean close or recovery must still be there.
        self.assertIsNone(self.check("unclean", keys(1, 2, 3), floor=keys(1, 2)))
        self.assertIsNone(
            self.check("unclean", keys(1), got=keys(1, 2), floor=keys(1, 2))
        )
        message = self.check("unclean", keys(1), floor=keys(1, 2))
        assert message is not None
        self.assertIn(repr(cc.key_bytes(2)), message)

    def test_unclean_exit_never_invents_keys(self) -> None:
        message = self.check("unclean", keys(1, KEYS))
        assert message is not None
        self.assertIn(repr(cc.key_bytes(KEYS)), message)


if __name__ == "__main__":
    unittest.main()
