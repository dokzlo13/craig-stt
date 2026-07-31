"""Acquisition identity, and why the work directory needs one.

Every stage below `acquire` is skip-if-done, which is exactly right for a finished
recording: re-running after a parameter change should not re-download or re-decode 18
track-hours. It is *wrong* for a recording that was still in progress, because the
audio itself changes underneath the cache:

* ferret mints a new job and a new `/dl` file, so the download is fresh, but
* extraction skips when `info.txt` is already there, keeping the shorter tracks,
* decoding skips when the PCM file exists, keeping the shorter PCM, and
* the transcription fingerprint is keyed on PCM length, which therefore never changes.

The net effect is a silent stale transcript. So each acquisition records what it
actually fetched, and the next one compares: a different job, a different size, or a
previous capture that was live invalidates everything downstream.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from .logging import get_logger

log = get_logger(__name__)


@dataclass(slots=True)
class Acquisition:
    """What one acquisition fetched. Persisted beside the archive."""

    job_id: str | None = None
    output_file_name: str | None = None
    output_size: int | None = None
    duration_s: float | None = None
    live: bool = False
    captured_at: str | None = None

    @property
    def identity(self) -> tuple[str | None, str | None, int | None]:
        return (self.job_id, self.output_file_name, self.output_size)

    def stamp(self) -> Acquisition:
        self.captured_at = datetime.now(UTC).isoformat()
        return self


def read(path: Path) -> Acquisition | None:
    if not path.is_file():
        return None
    try:
        return Acquisition(**json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError) as exc:
        log.warning("ignoring unreadable acquisition record", path=str(path), error=str(exc))
        return None


def write(path: Path, acquisition: Acquisition) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(acquisition.stamp()), indent=2) + "\n", encoding="utf-8")


def is_stale(previous: Acquisition | None, current: Acquisition) -> tuple[bool, str | None]:
    """Decide whether cached intermediates from ``previous`` can still be trusted."""
    if previous is None:
        return False, None
    if previous.live:
        return True, "the previous run captured a recording that was still in progress"
    if previous.identity != current.identity:
        return True, f"the export changed (was {previous.output_file_name}, now {current.output_file_name})"
    if previous.duration_s and current.duration_s and current.duration_s > previous.duration_s + 1.0:
        return True, f"the recording grew from {previous.duration_s:.0f}s to {current.duration_s:.0f}s"
    return False, None
