"""``open_dataset`` and the reading API.

The failure paths matter more than the happy one here: the caller is usually a
pinned consumer in another repository, and an unhelpful error there costs an hour.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from craig_stt_dataset import open_dataset
from craig_stt_dataset.dataset import known_datasets
from craig_stt_dataset.errors import DatasetError, DatasetIntegrityError, DatasetVersionError
from craig_stt_dataset.manifest import manifest_path
from synthetic import RECORDING_ID, make_segment


def test_opens_a_directory(make_dataset) -> None:
    ds = open_dataset(make_dataset())

    assert ds.recording_id == RECORDING_ID
    assert ds.status == "complete"
    assert ds.upgraded_from is None


def test_opens_the_manifest_path_directly(make_dataset) -> None:
    root = make_dataset()

    assert open_dataset(manifest_path(root)).recording_id == RECORDING_ID


def test_digest_is_the_cache_key(make_dataset) -> None:
    """Identity is content, not mtime and not existence."""
    ds = open_dataset(make_dataset())

    assert ds.digest == ds.manifest.segments_digest
    assert len(ds.digest) == 64


def test_segments_round_trip(make_dataset) -> None:
    segments = [make_segment(i, float(i), float(i) + 0.5, 1, f"line {i}") for i in range(5)]

    ds = open_dataset(make_dataset(segments))

    assert [segment.text for segment in ds.iter_segments()] == [f"line {i}" for i in range(5)]


def test_iteration_is_lazy(make_dataset) -> None:
    """A three-hour session must not be materialised to read its first segment.

    Proven by poisoning a later line: a streaming reader yields the first record
    before it ever sees the damage, while one that builds a list up front raises.
    Asserting only that the result has ``__next__`` passes for ``iter(a_list)``.
    """
    root = make_dataset()
    good = json.dumps(make_segment(0, 0.0, 1.0, 1, "readable"))
    (root / "segments.jsonl").write_text(f"{good}\nnot json at all\n", encoding="utf-8")

    stream = open_dataset(root).iter_segments()

    assert next(stream).text == "readable"
    with pytest.raises(DatasetError):
        next(stream)


def test_segments_between_includes_straddling_segments(make_dataset) -> None:
    segments = [
        make_segment(0, 0.0, 5.0, 1, "before and into the window"),
        make_segment(1, 6.0, 7.0, 1, "inside"),
        make_segment(2, 20.0, 21.0, 1, "after"),
    ]

    ds = open_dataset(make_dataset(segments))

    assert [segment.text for segment in ds.segments_between(4.0, 10.0)] == [
        "before and into the window",
        "inside",
    ]


def test_by_track_filters(make_dataset) -> None:
    segments = [make_segment(0, 0.0, 1.0, 1, "a"), make_segment(1, 2.0, 3.0, 2, "b")]

    ds = open_dataset(make_dataset(segments))

    assert [segment.text for segment in ds.by_track(2)] == ["b"]


def test_speakers_come_from_track_stats(make_dataset) -> None:
    ds = open_dataset(make_dataset())

    assert [(speaker.track, speaker.username) for speaker in ds.speakers()] == [(1, "alice"), (2, "bob")]


def test_absent_speech_file_yields_nothing(make_dataset) -> None:
    """No speech.jsonl is a normal dataset, not a broken one."""
    ds = open_dataset(make_dataset())

    assert list(ds.speech_regions()) == []


def test_speech_regions_are_read_when_present(make_dataset) -> None:
    ds = open_dataset(make_dataset(speech=[{"track": 1, "t0": 0.0, "t1": 1.0}]))

    assert [region.track for region in ds.speech_regions()] == [1]


def test_verify_accepts_an_untouched_dataset(make_dataset) -> None:
    assert open_dataset(make_dataset(with_pcm=True), verify=True).status == "complete"


def test_verify_rejects_tampered_segments(make_dataset) -> None:
    root = make_dataset()
    (root / "segments.jsonl").write_text(json.dumps(make_segment(0, 0.0, 1.0, 1, "changed")) + "\n")

    with pytest.raises(DatasetIntegrityError, match="digest mismatch"):
        open_dataset(root, verify=True)


def test_without_verify_a_tampered_dataset_still_opens(make_dataset) -> None:
    """Digesting is opt-in: the common path should not re-hash megabytes."""
    root = make_dataset()
    (root / "segments.jsonl").write_text(json.dumps(make_segment(0, 0.0, 1.0, 1, "changed")) + "\n")

    assert open_dataset(root).recording_id == RECORDING_ID


def test_verify_tolerates_a_pruned_role(make_dataset) -> None:
    root = make_dataset(with_pcm=True)
    for leftover in (root / "pcm").iterdir():
        leftover.unlink()
    (root / "pcm").rmdir()

    assert open_dataset(root, verify=True).status == "complete"


def test_a_newer_version_names_the_upgrade_command(make_dataset) -> None:
    root = make_dataset()
    payload = json.loads(manifest_path(root).read_text(encoding="utf-8"))
    payload["schema_version"] = 3
    manifest_path(root).write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(DatasetVersionError) as caught:
        open_dataset(root)

    message = str(caught.value)
    assert "version 3" in message
    assert "dataset-v3.0.0" in message
    assert "uv add" in message


def test_missing_manifest_names_the_backfill_command(make_dataset) -> None:
    with pytest.raises(DatasetError, match="craig-stt manifest"):
        open_dataset(make_dataset(manifest=False))


def test_missing_directory_says_so(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="no such dataset directory"):
        open_dataset(tmp_path / "nope")


def test_corrupt_jsonl_names_the_line(make_dataset) -> None:
    root = make_dataset()
    valid = json.dumps(make_segment(0, 0.0, 1.0, 1, "fine"))
    (root / "segments.jsonl").write_text(f"{valid}\nnot json\n", encoding="utf-8")

    with pytest.raises(DatasetError, match=r"segments\.jsonl:2"):
        list(open_dataset(root).iter_segments())


def test_a_parseable_but_invalid_record_names_the_line_too(make_dataset) -> None:
    """Never a raw pydantic traceback: the caller needs the file and the line."""
    root = make_dataset()
    (root / "segments.jsonl").write_text('{"i": 0}\n', encoding="utf-8")

    with pytest.raises(DatasetError, match=r"segments\.jsonl:1 is not a valid Segment") as caught:
        list(open_dataset(root).iter_segments())

    assert "t0" in str(caught.value)


def test_invalid_meta_names_the_file(make_dataset) -> None:
    root = make_dataset()
    (root / "meta.json").write_text('{"recording": {}}', encoding="utf-8")

    with pytest.raises(DatasetError, match=r"meta\.json is not a valid TranscriptMeta"):
        _ = open_dataset(root).meta


def test_blank_lines_are_skipped(make_dataset) -> None:
    root = make_dataset()
    (root / "segments.jsonl").write_text(json.dumps(make_segment(0, 0.0, 1.0, 1, "a")) + "\n\n\n", encoding="utf-8")

    assert len(list(open_dataset(root).iter_segments())) == 1


def test_declared_file_that_vanished_is_an_integrity_error(make_dataset) -> None:
    root = make_dataset()
    (root / "segments.jsonl").unlink()

    with pytest.raises(DatasetIntegrityError, match="declared by the manifest but missing"):
        list(open_dataset(root).iter_segments())


def test_unknown_meta_fields_survive(make_dataset, minimal_meta_dict: dict[str, Any]) -> None:
    minimal_meta_dict["provenance"]["future_knob"] = 7

    ds = open_dataset(make_dataset(meta=minimal_meta_dict))

    assert ds.meta.recording.id == RECORDING_ID


def test_known_datasets_skips_dot_directories(make_dataset, tmp_path: Path) -> None:
    """craig-stt stages a download under .incoming/; enumeration must not trip on it."""
    make_dataset(name="2026-01-01")
    (tmp_path / ".incoming").mkdir()

    found = known_datasets(tmp_path)

    assert [path.name for path in found] == ["2026-01-01"]


def test_turns_are_available_from_the_dataset(make_dataset) -> None:
    segments = [make_segment(0, 0.0, 1.0, 1, "one"), make_segment(1, 1.2, 2.0, 1, "two")]

    turns = list(open_dataset(make_dataset(segments)).turns())

    assert [turn.text for turn in turns] == ["one two"]
