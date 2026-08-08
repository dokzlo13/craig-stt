"""``--json``: one object on stdout, and nothing else.

The CLI is normally driven by a person reading tables. It is also driven by other
programs, and those need a contract stronger than "parse the table": exactly one
JSON object on stdout, whatever happens, including on failure.

Two rules make that true, and both are easy to break by accident:

**Nothing else may reach stdout.** Logs and the live progress bar already go to
stderr through :mod:`craig_stt.console`, so the only stdout writer left is the
human summary each command prints — which is what ``--json`` replaces rather than
accompanies. Tests assert the whole of stdout parses as one object, because a
single stray ``print`` is enough to break every consumer.

**Rich is deliberately not used here.** A ``Console`` soft-wraps at the terminal
width and interprets markup, so a long JSON line comes back with newlines in it
and a username in square brackets is read as a style. This module writes to
``sys.stdout`` directly.

Facts come from the dataset that was written, read back through
``craig_stt_dataset`` like any other consumer. Reporting the in-memory result
instead would let the JSON and the bytes on disk disagree, and would make the
already-cached path — where nothing was recomputed — a second code path with its
own bugs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from craig_stt_dataset import open_dataset

from .craig import Job, RecordingResponse
from .roster import IgnoreDecision, Participant

#: Whether the command in flight speaks JSON. Global because the failure handler in
#: ``cli.run()`` sits outside the command that knows about the flag, and a traceback
#: on stdout is exactly what a machine consumer cannot deal with.
_json = False


def use_json(enabled: bool = True) -> None:
    """Route this command's output through :func:`emit`. Reset per invocation."""
    global _json
    _json = enabled


def json_enabled() -> bool:
    return _json


def emit(payload: dict[str, Any]) -> None:
    """Write the one object. ASCII-escaped: stdout's encoding is the caller's locale."""
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def emit_error(exc: BaseException, message: str | None = None) -> None:
    """The failure shape: the same object slot, an ``error`` instead of a result."""
    emit({"error": {"type": type(exc).__name__, "message": message if message is not None else str(exc)}})


# ------------------------------------------------------------------- transcribe


def describe_dataset(dataset_dir: Path) -> dict[str, Any]:
    """What was persisted for one recording, as a consumer will read it back.

    Deliberately a re-read rather than a summary of the run: the digest a consumer
    keys its cache on then comes from the manifest that is actually on disk, and a
    run that skipped every stage because everything was cached reports exactly what
    a fresh one does.
    """
    dataset = open_dataset(dataset_dir)
    meta = dataset.meta
    provenance = meta.provenance
    return {
        "recording_id": dataset.recording_id,
        "dataset_dir": str(Path(dataset.path).resolve()),
        "status": dataset.status,
        "segments_digest": dataset.digest,
        "schema_version": dataset.schema_version,
        "counts": meta.counts.model_dump(mode="json"),
        "tracks": [
            {
                "track": track.track,
                "username": track.username,
                "user_id": track.user_id,
                "transcribed": not track.skipped,
                "skipped": track.skipped,
                "skip_category": track.skip_category,
                "skip_reason": track.skip_reason,
            }
            for track in meta.tracks
        ],
        "provenance_summary": {
            "model": provenance.model,
            "language": provenance.language,
            "task": provenance.task,
            "compute_type": provenance.compute_type,
            "wall_s": provenance.wall_s,
            "rtf_speech": provenance.rtf_speech,
        },
    }


# ------------------------------------------------------------------------- info


def describe_recording(
    recording_id: str,
    recording: RecordingResponse,
    roster: list[Participant],
    decision: IgnoreDecision,
    job: Job | None = None,
) -> dict[str, Any]:
    """What ``info`` shows, for a caller that is not reading it.

    Including the exclusion decision: resolving an ignore list is the whole reason
    to run ``info`` before a multi-hour cook, and a caller that had to re-derive it
    would be reimplementing the matching rules this tool already applied.
    """
    info = recording.recording
    return {
        "recording_id": recording_id,
        "guild": info.guild_name,
        "guild_id": info.guild_id,
        "channel": info.channel_name,
        "channel_id": info.channel_id,
        "requester": info.requester_name,
        "requester_id": info.requester_user_id,
        "start_time": info.start_time,
        "duration_s": recording.duration,
        "live": recording.live,
        "features": info.feature_names,
        "job": None
        if job is None
        else {
            "id": job.id,
            "status": job.status,
            "format": job.options.format,
            "output_file_name": job.output_file_name,
        },
        "tracks": [
            {
                "track": participant.track,
                "user_id": participant.user_id,
                "username": participant.username,
                "display": participant.display,
                "bot": participant.bot,
                "excluded": participant.track in decision.tracks,
                "exclude_reason": decision.tracks.get(participant.track),
            }
            for participant in roster
        ],
        "unmatched_ignore_patterns": list(decision.unmatched),
        "cost_estimate": _cost_estimate(recording.duration, len(recording.users) - len(decision.tracks)),
    }


def _cost_estimate(duration_s: float | None, tracks: int) -> dict[str, float | int] | None:
    """The same arithmetic the human output prints. ``None`` when duration is unknown."""
    if not duration_s:
        return None
    return {
        "duration_h": round(duration_s / 3600, 4),
        "tracks": tracks,
        "track_hours": round(duration_s * tracks / 3600, 4),
    }
