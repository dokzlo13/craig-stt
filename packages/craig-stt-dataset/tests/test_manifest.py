"""The manifest is what makes a dataset directory self-describing.

The tests that matter here are the ones about *identity*: a consumer keys its cache
on the segments digest, so a manifest that describes the wrong bytes — or survives a
failed rewrite — is the worst failure this format has, because it is silent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from craig_stt_dataset.errors import DatasetError
from craig_stt_dataset.manifest import (
    DATASET_NAME,
    build_manifest,
    manifest_path,
    read_manifest,
    remove_manifest,
    sha256_file,
    verify_files,
    write_manifest,
)
from craig_stt_dataset.models import SCHEMA_VERSION
from synthetic import RECORDING_ID, make_segment


def test_manifest_round_trips(make_dataset) -> None:
    root = make_dataset()

    manifest = read_manifest(root)

    assert manifest.dataset == DATASET_NAME
    assert manifest.schema_version == SCHEMA_VERSION
    assert manifest.recording_id == RECORDING_ID
    assert manifest.status == "complete"


def test_segments_digest_matches_the_file_on_disk(make_dataset) -> None:
    root = make_dataset()

    manifest = read_manifest(root)

    assert manifest.segments_digest == sha256_file(root / "segments.jsonl")


def test_record_count_matches_the_lines_written(make_dataset) -> None:
    segments = [make_segment(i, float(i), float(i) + 0.5, 1, f"line {i}") for i in range(7)]

    root = make_dataset(segments)

    entry = read_manifest(root).file("segments")
    assert entry is not None
    assert entry.records == 7


def test_absent_optional_role_is_simply_not_listed(make_dataset) -> None:
    """No speech.jsonl means no speech entry — absent means absent, never 'unknown'."""
    root = make_dataset()

    assert read_manifest(root).file("speech") is None


def test_regenerable_roles_are_marked_prunable(make_dataset) -> None:
    root = make_dataset(with_pcm=True, with_archive=True)

    manifest = read_manifest(root)

    prunable = {entry.role for entry in manifest.files if entry.prunable}
    assert prunable == {"pcm", "audio_extracted"}
    archive = manifest.file("audio_archive")
    assert archive is not None
    assert archive.prunable is False, "the recording itself is the one irreplaceable artifact"


def test_archive_outside_the_dataset_is_not_described(make_dataset, tmp_path: Path) -> None:
    """A user's archive elsewhere on disk is an input, not an artifact of the dataset."""
    outside = tmp_path / "elsewhere.flac.zip"
    outside.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    root = make_dataset(manifest=False)

    manifest = build_manifest(
        root, recording_id=RECORDING_ID, produced_by={"tool": "craig-stt", "version": "0.0.0"}, archive=outside
    )

    assert manifest.file("audio_archive") is None


def test_unknown_role_survives_a_read(make_dataset) -> None:
    """A role added by a newer producer must not break an older reader (C-6)."""
    root = make_dataset()
    payload = json.loads(manifest_path(root).read_text(encoding="utf-8"))
    payload["files"].append({"role": "waveform_preview", "path": "preview.png", "bytes": 12})
    manifest_path(root).write_text(json.dumps(payload), encoding="utf-8")

    manifest = read_manifest(root)

    assert manifest.file("waveform_preview") is not None


def test_live_capture_is_stamped_partial(make_dataset) -> None:
    root = make_dataset(status="partial")

    assert read_manifest(root).status == "partial"


def test_missing_manifest_names_the_backfill_command(make_dataset) -> None:
    root = make_dataset(manifest=False)

    with pytest.raises(DatasetError, match="craig-stt manifest"):
        read_manifest(root)


def test_foreign_manifest_is_refused(make_dataset) -> None:
    root = make_dataset()
    payload = json.loads(manifest_path(root).read_text(encoding="utf-8"))
    payload["dataset"] = "someone-else/transcripts"
    manifest_path(root).write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(DatasetError, match="someone-else/transcripts"):
        read_manifest(root)


def test_dataset_without_segments_cannot_be_described(tmp_path: Path, minimal_meta_dict: dict[str, Any]) -> None:
    root = tmp_path / "half"
    root.mkdir()
    (root / "meta.json").write_text(json.dumps(minimal_meta_dict), encoding="utf-8")

    with pytest.raises(DatasetError, match="segments"):
        build_manifest(root, recording_id=RECORDING_ID, produced_by={})


def test_removal_before_rewrite_leaves_no_stale_manifest(make_dataset) -> None:
    """The ordering rule that keeps a failed re-run from lying about its contents.

    A re-run overwrites segments.jsonl first. If the manifest were merely rewritten
    last, a crash in between would leave new segments beside a manifest advertising
    the old digest — and a consumer keying on that digest would conclude nothing had
    changed. Removing it first turns that into an observable absence.
    """
    root = make_dataset()
    original = read_manifest(root).segments_digest

    remove_manifest(root)  # producer does this before touching anything it describes
    (root / "segments.jsonl").write_text(json.dumps(make_segment(0, 0.0, 1.0, 1, "rewritten")) + "\n")

    assert not manifest_path(root).exists()
    assert sha256_file(root / "segments.jsonl") != original


def test_verify_reports_a_digest_mismatch(make_dataset) -> None:
    root = make_dataset()
    manifest = read_manifest(root)
    (root / "segments.jsonl").write_text(json.dumps(make_segment(0, 0.0, 1.0, 1, "tampered")) + "\n")

    problems = verify_files(root, manifest)

    assert any("digest mismatch" in problem for problem in problems)


def test_verify_ignores_an_absent_prunable_role(make_dataset) -> None:
    """A pruned dataset is in an intended state, not a corrupt one."""
    root = make_dataset(with_pcm=True)
    manifest = read_manifest(root)
    for leftover in (root / "pcm").iterdir():
        leftover.unlink()
    (root / "pcm").rmdir()

    assert verify_files(root, manifest) == []


def test_verify_reports_a_missing_required_role(make_dataset) -> None:
    root = make_dataset()
    manifest = read_manifest(root)
    (root / "meta.json").unlink()

    problems = verify_files(root, manifest)

    assert any("meta" in problem and "missing" in problem for problem in problems)


def test_write_is_atomic_leaving_no_part_file(make_dataset) -> None:
    root = make_dataset()

    write_manifest(root, read_manifest(root))

    assert list(root.glob("*.part")) == []


def test_a_non_integer_version_is_refused_with_the_fix(make_dataset) -> None:
    """The old hyphenated scheme, or anything else, is not silently coerced."""
    root = make_dataset()
    payload = json.loads(manifest_path(root).read_text(encoding="utf-8"))
    payload["schema_version"] = "1-0-0"
    manifest_path(root).write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(DatasetError, match="craig-stt manifest --force"):
        read_manifest(root)
