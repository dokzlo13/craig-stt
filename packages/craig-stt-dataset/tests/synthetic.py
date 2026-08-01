"""Invented values shared by the dataset suite.

A separate module rather than ``conftest`` so tests can import the constants
directly; this package's suite is not a Python package, so a plain top-level
import is what pytest's rootdir handling supports.

Everything here is made up. No recording IDs, keys, hostnames, guild or channel
names, Discord IDs or nicknames from a real instance appear in this suite.
"""

from __future__ import annotations

from typing import Any

RECORDING_ID = "EXAMPLEREC01"
JOB_ID = "job00000000000000000000000001"

# (track, nickname, discord id)
SPEAKERS = [
    (1, "alice", "200000000000000001"),
    (2, "bob", "200000000000000002"),
]


def make_segment(i: int, t0: float, t1: float, track: int, text: str, **extra: Any) -> dict[str, Any]:
    """One segment record in the shape the writer emits (null fields omitted)."""
    nickname = next((name for number, name, _ in SPEAKERS if number == track), "alice")
    user_id = next((uid for number, _, uid in SPEAKERS if number == track), "200000000000000001")
    record: dict[str, Any] = {
        "i": i,
        "t0": t0,
        "t1": t1,
        "track": track,
        "user_id": user_id,
        "username": nickname,
        "text": text,
    }
    record.update(extra)
    return record
