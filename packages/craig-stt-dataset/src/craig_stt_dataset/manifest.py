"""``dataset.json`` — what makes a dataset directory self-describing.

Without it a consumer has to guess: which files exist, which of them are
regenerable, whether the capture was live, and — the expensive one — whether the
transcript it cached last week is still the transcript on disk. The manifest
answers all four in one small read.

Two rules shape the design and are worth stating where the code lives:

**The segments digest is the dataset's identity.** Consumers key their caches on
``files[role=segments].sha256``, never on mtime, size or mere existence. Keying on
existence is how a stale transcript gets served for a recording that was still
growing.

**The manifest is removed before any file it describes is rewritten**
(:func:`remove_manifest`). Writing it last is not enough on its own: a re-run
overwrites ``segments.jsonl`` first, so a failure part-way through would otherwise
leave new segments beside a manifest still advertising the previous digest. Absence
is a signal a consumer can act on; a stale manifest is a lie it cannot detect.

The version is a plain integer, shared with ``models.SCHEMA_VERSION`` so there is
exactly one version number in the system. It increments only on a *breaking* change
— a rename, a removal, a retype — because that is the only kind of change any code
here branches on. Additive fields need no bump: readers are tolerant and ignore what
they do not know.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .errors import DatasetError
from .models import SCHEMA_VERSION

#: Constant discriminator. A directory whose manifest says anything else is not ours.
DATASET_NAME = "craig-stt/transcript-dataset"

MANIFEST_FILENAME = "dataset.json"

#: Roles known at this version, in manifest order. ``prunable`` marks what a cleanup
#: tool may delete: everything regenerable from the archive. The archive itself is
#: never in that set because it is the only irreplaceable artifact.
_ROLES: tuple[tuple[str, str, str | None, bool], ...] = (
    # (role, relative path, media type, prunable)
    ("meta", "meta.json", "application/json", False),
    ("segments", "segments.jsonl", "application/x-ndjson", False),
    ("speech", "speech.jsonl", "application/x-ndjson", False),
    ("audio_extracted", "source/extracted", None, True),
    ("pcm", "pcm", None, True),
    ("stt_cache", "stt", None, True),
)

#: Roles a reader cannot do without.
REQUIRED_ROLES = frozenset({"meta", "segments"})

_CHUNK = 1024 * 1024


class FileEntry(BaseModel):
    """One artifact in the dataset, addressed by role rather than by guessing names."""

    model_config = ConfigDict(extra="allow")

    role: str
    path: str = Field(description="Relative to the dataset directory, '/'-separated")
    media_type: str | None = None
    sha256: str | None = Field(default=None, description="Omitted for directory-valued roles")
    bytes: int | None = None
    records: int | None = Field(default=None, description="Line count, for JSONL roles")
    prunable: bool = False
    pruned: bool = Field(default=False, description="Deleted by prune(); the entry stays for history")

    @field_validator("path")
    @classmethod
    def _must_stay_inside_the_dataset(cls, value: str) -> str:
        """Reject any path that could escape the dataset directory.

        ``path`` is untrusted: it comes out of a JSON file that anything may have
        written. ``prune()`` turns it into ``shutil.rmtree``, and ``Path("/data") /
        "/etc"`` silently collapses to ``/etc``, so an absolute or ``..``-bearing
        entry would delete outside the dataset. Rejecting it here — at the one place
        every reader passes through — is why this is a validator and not a check in
        ``prune``.
        """
        if not value or value != value.strip():
            raise ValueError("file path must be a non-empty, unpadded relative path")
        if "\\" in value:
            raise ValueError(f"file path must be '/'-separated, got {value!r}")
        candidate = PurePosixPath(value)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError(f"file path must stay inside the dataset directory, got {value!r}")
        return value


class DatasetManifest(BaseModel):
    model_config = ConfigDict(extra="allow")

    dataset: str = DATASET_NAME
    schema_version: int = SCHEMA_VERSION
    produced_by: dict[str, str] = Field(default_factory=dict)
    created_at: datetime | None = None
    recording_id: str
    status: Literal["complete", "partial"] = "complete"
    files: list[FileEntry] = Field(default_factory=list)

    # ------------------------------------------------------------------ helpers

    def file(self, role: str) -> FileEntry | None:
        return next((entry for entry in self.files if entry.role == role), None)

    @property
    def segments_digest(self) -> str:
        entry = self.file("segments")
        if entry is None or entry.sha256 is None:
            raise DatasetError("manifest declares no segments digest; the dataset cannot be identified")
        return entry.sha256


# ------------------------------------------------------------------- digesting


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def count_lines(path: Path) -> int:
    count = 0
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            count += chunk.count(b"\n")
    return count


def _dir_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


# -------------------------------------------------------------------- building


def build_manifest(
    dataset_dir: Path,
    *,
    recording_id: str,
    produced_by: dict[str, str],
    status: Literal["complete", "partial"] = "complete",
    archive: Path | None = None,
    digest_archive: bool = True,
    created_at: datetime | None = None,
) -> DatasetManifest:
    """Describe what is actually on disk.

    Only roles that exist are listed, so a dataset written without
    ``emit_speech_regions`` simply has no ``speech`` entry — absent means absent,
    the same convention the record schemas use for null.

    ``digest_archive`` exists because the archive is two orders of magnitude larger
    than everything else combined. Skipping its digest is honest (the field is
    omitted); guessing one would not be.
    """
    dataset_dir = Path(dataset_dir)
    entries: list[FileEntry] = []

    for role, rel, media_type, prunable in _ROLES:
        target = dataset_dir / rel
        if not target.exists():
            continue
        if target.is_dir():
            entries.append(FileEntry(role=role, path=rel, prunable=prunable, bytes=_dir_bytes(target)))
            continue
        entry = FileEntry(
            role=role,
            path=rel,
            media_type=media_type,
            sha256=sha256_file(target),
            bytes=target.stat().st_size,
            prunable=prunable,
        )
        if media_type == "application/x-ndjson":
            entry.records = count_lines(target)
        entries.append(entry)

    if archive is not None and archive.exists():
        # A source archive the caller handed us from elsewhere on disk is not part of
        # the dataset and must not be described by a relative path that would not
        # resolve. Only an archive living inside the directory is an artifact of it.
        try:
            rel_archive = archive.resolve().relative_to(dataset_dir.resolve()).as_posix()
        except ValueError:
            rel_archive = None
        if rel_archive is not None:
            entries.append(
                FileEntry(
                    role="audio_archive",
                    path=rel_archive,
                    media_type="application/zip",
                    sha256=sha256_file(archive) if digest_archive else None,
                    bytes=archive.stat().st_size,
                    prunable=False,
                )
            )

    missing = REQUIRED_ROLES - {entry.role for entry in entries}
    if missing:
        raise DatasetError(f"cannot describe {dataset_dir}: missing required file(s) for role(s) {sorted(missing)}")

    return DatasetManifest(
        schema_version=SCHEMA_VERSION,
        produced_by=produced_by,
        created_at=created_at or datetime.now(UTC),
        recording_id=recording_id,
        status=status,
        files=entries,
    )


# --------------------------------------------------------------- read / write


def manifest_path(dataset_dir: Path) -> Path:
    return Path(dataset_dir) / MANIFEST_FILENAME


def write_manifest(dataset_dir: Path, manifest: DatasetManifest) -> Path:
    """Write atomically. A half-written manifest is worse than none at all."""
    path = manifest_path(dataset_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(manifest.model_dump_json(indent=2, exclude_none=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def read_manifest(dataset_dir: Path) -> DatasetManifest:
    path = manifest_path(dataset_dir)
    if not path.exists():
        raise DatasetError(
            f"no {MANIFEST_FILENAME} in {dataset_dir}. "
            f"Datasets written before manifests existed can be described without re-transcribing: "
            f"craig-stt manifest {dataset_dir}"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise DatasetError(f"{path} does not contain a JSON object")
    if payload.get("dataset") != DATASET_NAME:
        raise DatasetError(f"{path} declares dataset {payload.get('dataset')!r}, expected {DATASET_NAME!r}")
    on_disk = payload.get("schema_version")
    if not isinstance(on_disk, int):
        raise DatasetError(
            f"{path} declares schema_version {on_disk!r}; expected an integer. "
            f"Re-describe it with: craig-stt manifest --force {dataset_dir}"
        )
    # The manifest is migrated like every other record. Validating the raw payload
    # instead would make ``VersionMigration(manifest=...)`` unreachable and a breaking
    # change to the manifest itself unrepairable. Only older versions are migrated: a
    # newer one is open_dataset's to report, with the upgrade command.
    from .migrations import CURRENT_VERSION, migrate_manifest

    if on_disk < CURRENT_VERSION:
        payload = migrate_manifest(payload, on_disk)
    try:
        return DatasetManifest.model_validate(payload)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}" for err in exc.errors())
        raise DatasetError(f"{path} is not a valid manifest: {problems}") from exc


def remove_manifest(dataset_dir: Path) -> None:
    """Drop the manifest before rewriting anything it describes.

    Called by the producer at the start of the write phase. See the module
    docstring for why writing it last is not sufficient by itself.
    """
    manifest_path(dataset_dir).unlink(missing_ok=True)


def verify_files(dataset_dir: Path, manifest: DatasetManifest) -> list[str]:
    """Return human-readable problems; empty means the dataset matches its manifest.

    Pruned and prunable roles are exempt: their absence is an intended state, not
    corruption. Everything else must be present, and must digest to what was
    recorded.
    """
    problems: list[str] = []
    for entry in manifest.files:
        target = Path(dataset_dir) / entry.path
        if not target.exists():
            if entry.prunable or entry.pruned:
                continue
            problems.append(f"{entry.role}: declared file is missing ({entry.path})")
            continue
        if entry.sha256 is None or target.is_dir():
            continue
        actual = sha256_file(target)
        if actual != entry.sha256:
            problems.append(f"{entry.role}: digest mismatch (manifest {entry.sha256[:12]}…, on disk {actual[:12]}…)")
    return problems


def known_roles() -> Iterable[str]:
    return (role for role, _, _, _ in _ROLES)
