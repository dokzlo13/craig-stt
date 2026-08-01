"""Writers for the canonical dataset.

Two required artifacts:

``segments.jsonl``
    One JSON object per line, ordered by time. The transcript itself.

``meta.json``
    Recording metadata, per-track statistics and full provenance.

``speech.jsonl`` is optional and holds raw VAD regions — long silences are the
cheapest available scene-boundary signal for whatever renders this later.

Records omit null fields to keep a 3 h session's file manageable; a missing key means
null, never "unknown".
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from craig_stt_dataset.models import Segment, SpeechRegion, TranscriptMeta
from pydantic import BaseModel

from .logging import get_logger

log = get_logger(__name__)


def _write_jsonl(path: Path, records: Iterable[BaseModel]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    count = 0
    with tmp.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(record.model_dump_json(exclude_none=True))
            fh.write("\n")
            count += 1
    tmp.replace(path)
    return count


def write_segments(path: Path, segments: Iterable[Segment]) -> int:
    count = _write_jsonl(path, segments)
    log.info("wrote segments", path=str(path), count=count)
    return count


def write_speech_regions(path: Path, regions: Iterable[SpeechRegion]) -> int:
    count = _write_jsonl(path, regions)
    log.info("wrote speech regions", path=str(path), count=count)
    return count


def write_meta(path: Path, meta: TranscriptMeta) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(meta.model_dump_json(indent=2, exclude_none=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    log.info("wrote metadata", path=str(path))
