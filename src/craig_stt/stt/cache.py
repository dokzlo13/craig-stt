"""Per-track transcription cache.

Transcription is by far the most expensive stage, and it is the only one that was not
already skip-if-done: a crash five tracks into a six-track session repeated everything.
Each track's result is therefore written next to the dataset, keyed by a fingerprint of
everything that could change the output.

The fingerprint covers a content digest of the decoded audio, the filter expression
that produced it, and every engine and VAD parameter. Change the model, the prompt, a
threshold, a filter — or re-cook the export in another format, which keeps the duration
but changes the samples — and the cache misses, as it should. ``--force`` bypasses it
entirely.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..logging import get_logger
from .base import EngineInfo, EngineSegment, EngineWord

if TYPE_CHECKING:
    from ..config import SttSettings

log = get_logger(__name__)

CACHE_VERSION = 1


def fingerprint(
    settings: SttSettings,
    *,
    audio_digest: str,
    sample_rate: int,
    filter_expression: str | None,
    read_transforms: list[str],
    gain_db: float,
    vad_options: dict[str, Any] | None,
) -> str:
    prompt = settings.resolved_initial_prompt()
    payload = {
        "version": CACHE_VERSION,
        "audio": {
            "digest": audio_digest,
            "sample_rate": sample_rate,
            "decode_filters": filter_expression,
            "read_transforms": read_transforms,
            # Gain is applied at read time, so it changes what the engine sees.
            "gain_db": round(gain_db, 3),
        },
        "engine": {
            "engine": settings.engine,
            "model": settings.model,
            "compute_type": settings.compute_type,
            "language": settings.language,
            "task": settings.task,
            "beam_size": settings.beam_size,
            "batch_size": settings.batch_size,
            "temperature": list(settings.temperature),
            "condition_on_previous_text": settings.condition_on_previous_text,
            "word_timestamps": settings.word_timestamps,
            "log_prob_threshold": settings.log_prob_threshold,
            "no_speech_threshold": settings.no_speech_threshold,
            "compression_ratio_threshold": settings.compression_ratio_threshold,
            "initial_prompt": hashlib.sha256(prompt.encode()).hexdigest() if prompt else None,
            "hotwords": settings.resolved_hotwords(),
        },
        "vad": vad_options,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()[:32]


def load(path: Path, expected: str) -> tuple[list[EngineSegment], EngineInfo] | None:
    """Return the cached result for this track, or ``None`` on any miss."""
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("ignoring unreadable transcription cache", path=str(path), error=str(exc))
        return None

    # A truncated write can leave valid JSON of the wrong shape entirely.
    if not isinstance(payload, dict) or payload.get("fingerprint") != expected:
        return None

    try:
        segments = [_segment_from_dict(item) for item in payload["segments"]]
        info = EngineInfo(**payload.get("info", {}))
    except (KeyError, TypeError, ValueError) as exc:
        log.warning("ignoring malformed transcription cache", path=str(path), error=str(exc))
        return None
    return segments, info


def store(
    path: Path,
    expected: str,
    segments: list[EngineSegment],
    info: EngineInfo,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fingerprint": expected,
        "info": asdict(info),
        "segments": [_segment_to_dict(segment) for segment in segments],
    }
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _segment_to_dict(segment: EngineSegment) -> dict[str, Any]:
    return asdict(segment)


def _segment_from_dict(data: dict[str, Any]) -> EngineSegment:
    words = data.get("words")
    return EngineSegment(
        t0=data["t0"],
        t1=data["t1"],
        text=data["text"],
        avg_logprob=data.get("avg_logprob"),
        no_speech_prob=data.get("no_speech_prob"),
        compression_ratio=data.get("compression_ratio"),
        temperature=data.get("temperature"),
        words=[EngineWord(**word) for word in words] if words else None,
    )
