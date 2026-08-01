"""``open_dataset`` — the only supported way in.

A consumer that parses ``segments.jsonl`` itself takes on every future format
change as its own problem. Going through here means the format can move — fields
added, renamed, restructured — and the consumer keeps working, because migrations
run on the way out of this module rather than being everybody's homework.

Three properties worth knowing:

**Reading is streaming.** A three-hour session is thousands of segments; nothing
here builds a list you did not ask for.

**Old datasets stay readable, and stay untouched.** Migration happens in memory.
The bytes on disk are the archival record of what was produced on the night, and
rewriting them would destroy both the provenance and the ability to re-verify
against the manifest's own digests.

**Failures name the fix.** A dataset from a newer producer, a missing manifest, a
digest mismatch — each says what to run, because the caller is usually a pinned
consumer in another repository with no view into this one.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from .errors import DatasetError, DatasetIntegrityError, DatasetVersionError
from .manifest import (
    MANIFEST_FILENAME,
    DatasetManifest,
    manifest_path,
    read_manifest,
    verify_files,
)
from .migrations import CURRENT_VERSION, migrate_meta, migrate_segment, migrate_speech, supported_versions
from .models import DatasetModel, Segment, SpeechRegion, TranscriptMeta
from .turns import Turn, assemble_turns

_UPGRADE_HINT = (
    'uv add "craig-stt-dataset @ '
    'git+https://github.com/dokzlo13/craig-stt@dataset-v{version}.0.0#subdirectory=packages/craig-stt-dataset"'
)


def _validate[M: DatasetModel](model: type[M], record: dict[str, Any], target: Path, line: int | None = None) -> M:
    """Validate one record, reporting where it came from.

    A pydantic ``ValidationError`` names the fields but not the file, and a consumer
    reading a three-hour transcript needs the line to find the problem. Callers get
    a ``DatasetError`` with the location, never a raw validation traceback.
    """
    try:
        return model.model_validate(record)
    except ValidationError as exc:
        where = f"{target}:{line}" if line is not None else str(target)
        problems = "; ".join(f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}" for err in exc.errors())
        raise DatasetError(f"{where} is not a valid {model.__name__}: {problems}") from exc


@dataclass(frozen=True, slots=True)
class SpeakerInfo:
    """One participant, as the recording saw them.

    ``username`` is a Discord handle and nothing more. Mapping it to a person or a
    character is the consumer's business; this package refuses to guess.
    """

    track: int
    user_id: str | None
    username: str | None
    speech_s: float
    segments: int
    skipped: bool


class Dataset:
    """One recording's dataset, opened and version-normalised."""

    def __init__(self, path: Path, manifest: DatasetManifest) -> None:
        self.path = path
        self.manifest = manifest
        self.schema_version = manifest.schema_version
        self.upgraded_from = self.schema_version if self.schema_version != CURRENT_VERSION else None
        self._meta: TranscriptMeta | None = None

    # ------------------------------------------------------------- identity

    @property
    def digest(self) -> str:
        """The dataset's identity: the segments digest.

        Cache on this, never on mtime or existence. A recording that was still
        growing produces a different digest; a file that merely exists does not.
        """
        return self.manifest.segments_digest

    @property
    def status(self) -> Literal["complete", "partial"]:
        return self.manifest.status

    @property
    def recording_id(self) -> str:
        return self.manifest.recording_id

    @property
    def meta(self) -> TranscriptMeta:
        if self._meta is None:
            raw = self._read_json("meta")
            migrated = migrate_meta(raw, self.schema_version)
            # A migration rewrites the records, so the version it reports must be the
            # one the caller is actually holding. Leaving the on-disk number in place
            # would have every consumer branching on a lie.
            migrated["schema_version"] = CURRENT_VERSION
            self._meta = _validate(TranscriptMeta, migrated, self._role_path("meta"))
        return self._meta

    # -------------------------------------------------------------- records

    def iter_segments(self) -> Iterator[Segment]:
        target = self._role_path("segments")
        for number, raw in self._iter_jsonl("segments"):
            yield _validate(Segment, migrate_segment(raw, self.schema_version), target, number)

    def segments_between(self, t0: float, t1: float) -> Iterator[Segment]:
        """Segments that overlap ``[t0, t1)`` at all, not only those contained by it.

        A turn straddling the boundary is usually the one the caller was looking
        for, so a half-open containment test would answer the wrong question.
        """
        for segment in self.iter_segments():
            if segment.t1 > t0 and segment.t0 < t1:
                yield segment

    def by_track(self, track: int) -> Iterator[Segment]:
        for segment in self.iter_segments():
            if segment.track == track:
                yield segment

    def speech_regions(self) -> Iterator[SpeechRegion]:
        """VAD regions, if the producer emitted them. Absence is normal, not an error."""
        if self.manifest.file("speech") is None:
            return
        target = self._role_path("speech")
        for number, raw in self._iter_jsonl("speech"):
            yield _validate(SpeechRegion, migrate_speech(raw, self.schema_version), target, number)

    def speakers(self) -> list[SpeakerInfo]:
        return [
            SpeakerInfo(
                track=track.track,
                user_id=track.user_id,
                username=track.username,
                speech_s=track.speech_s,
                segments=track.segments,
                skipped=track.skipped,
            )
            for track in self.meta.tracks
        ]

    def turns(self, *, merge_gap_s: float = 1.5, drop_bleed: bool = False) -> Iterator[Turn]:
        """Merge consecutive same-speaker segments into turns.

        Lives here rather than in each consumer because generated documents cite
        turn IDs: two implementations that disagree by one merge produce evidence
        links that point at the wrong line. See :mod:`craig_stt_dataset.turns` for
        the exact rules.
        """
        yield from assemble_turns(self.iter_segments(), merge_gap_s=merge_gap_s, drop_bleed=drop_bleed)

    # ------------------------------------------------------------- internals

    def _role_path(self, role: str) -> Path:
        entry = self.manifest.file(role)
        if entry is None:
            raise DatasetError(f"{self.path} declares no {role!r} file")
        return self.path / entry.path

    def _read_json(self, role: str) -> dict[str, Any]:
        target = self._role_path(role)
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise DatasetIntegrityError(f"{target} is declared by the manifest but missing") from exc
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{target} is not valid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise DatasetError(f"{target} does not contain a JSON object")
        return payload

    def _iter_jsonl(self, role: str) -> Iterator[tuple[int, dict[str, Any]]]:
        target = self._role_path(role)
        try:
            handle = target.open("r", encoding="utf-8")
        except FileNotFoundError as exc:
            raise DatasetIntegrityError(f"{target} is declared by the manifest but missing") from exc
        with handle:
            for number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DatasetError(f"{target}:{number} is not valid JSON: {exc}") from exc
                if not isinstance(record, dict):
                    raise DatasetError(f"{target}:{number} is not a JSON object")
                yield number, record

    def __repr__(self) -> str:
        return f"<Dataset {self.recording_id} schema={self.schema_version} status={self.status}>"


def open_dataset(path: str | Path, *, verify: bool = False) -> Dataset:
    """Open a dataset directory (or its ``dataset.json``).

    ``verify=True`` re-digests every declared file. Absent roles marked prunable are
    skipped: a pruned dataset is in an intended state, not a corrupt one.
    """
    target = Path(path)
    if target.name == MANIFEST_FILENAME:
        target = target.parent
    if not target.exists():
        raise DatasetError(f"no such dataset directory: {target}")

    manifest = read_manifest(target)
    version = manifest.schema_version

    if version not in supported_versions():
        supported = supported_versions()
        raise DatasetVersionError(
            f"dataset at {target} declares schema version {version}; this craig-stt-dataset supports "
            f"{min(supported)}–{max(supported)}. Upgrade:\n  " + _UPGRADE_HINT.format(version=version)
        )

    if verify:
        problems = verify_files(target, manifest)
        if problems:
            listed = "\n  ".join(problems)
            raise DatasetIntegrityError(f"{target} does not match its manifest:\n  {listed}")

    return Dataset(target, manifest)


def dataset_exists(path: str | Path) -> bool:
    """True when the directory carries a manifest, without validating it."""
    return manifest_path(Path(path)).exists()


def known_datasets(work_dir: str | Path) -> Sequence[Path]:
    """Dataset directories directly under ``work_dir``.

    Skips dot-directories: craig-stt stages a download under ``.incoming/``, and a
    consumer enumerating recordings should not trip over it.
    """
    root = Path(work_dir)
    if not root.is_dir():
        return []
    return sorted(
        child for child in root.iterdir() if child.is_dir() and not child.name.startswith(".") and dataset_exists(child)
    )
