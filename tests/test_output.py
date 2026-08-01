"""Output contract.

``segments.jsonl`` and ``meta.json`` are the product. Field names, ordering and the
null convention are what downstream tools depend on, so they are pinned here.
"""

from __future__ import annotations

import json

from craig_stt_dataset.models import (
    Bleed,
    Counts,
    Note,
    Provenance,
    RecordingMeta,
    Segment,
    SpeechRegion,
    TrackStats,
    TranscriptMeta,
    WordSpan,
)

from craig_stt.output import write_meta, write_segments, write_speech_regions


def make_segment(**overrides: object) -> Segment:
    """A minimal valid Segment; overrides go straight to the model for validation."""
    return Segment.model_validate({"i": 0, "t0": 1.0, "t1": 2.0, "track": 1, "text": "hello", **overrides})


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_segments_are_one_json_object_per_line(tmp_path):
    path = tmp_path / "segments.jsonl"

    count = write_segments(path, [make_segment(i=0), make_segment(i=1, t0=3.0, t1=4.0)])

    assert count == 2
    assert [r["i"] for r in read_jsonl(path)] == [0, 1]


def test_null_fields_are_omitted(tmp_path):
    """The convention is 'absent means null', which keeps a 3 h file manageable."""
    path = tmp_path / "segments.jsonl"

    write_segments(path, [make_segment()])

    record = read_jsonl(path)[0]
    assert "words" not in record
    assert "bleed" not in record
    assert "avg_logprob" not in record
    assert record["text"] == "hello"


def test_populated_fields_survive_the_roundtrip(tmp_path):
    path = tmp_path / "segments.jsonl"
    segment = make_segment(
        username="alice",
        user_id="200000000000000001",
        avg_logprob=-0.25,
        no_speech_prob=0.01,
        compression_ratio=1.4,
        temperature=0.0,
        overlap=[2, 3],
        bleed=Bleed(suspect=True, louder_track=2, delta_db=-11.5),
        words=[WordSpan(t0=1.0, t1=1.5, w=" hello", p=0.98)],
    )

    write_segments(path, [segment])

    record = read_jsonl(path)[0]
    assert record["username"] == "alice"
    assert record["overlap"] == [2, 3]
    assert record["bleed"] == {"suspect": True, "louder_track": 2, "delta_db": -11.5}
    assert record["words"] == [{"t0": 1.0, "t1": 1.5, "w": " hello", "p": 0.98}]


def test_empty_overlap_is_still_emitted(tmp_path):
    """An empty list is a real answer ('nobody else spoke'), not a missing value."""
    path = tmp_path / "segments.jsonl"

    write_segments(path, [make_segment(overlap=[])])

    assert read_jsonl(path)[0]["overlap"] == []


def test_non_ascii_text_is_not_escaped_away(tmp_path):
    """Transcripts are often non-English; the file has to stay readable."""
    path = tmp_path / "segments.jsonl"

    write_segments(path, [make_segment(text="Grüße, привет, 你好")])

    assert read_jsonl(path)[0]["text"] == "Grüße, привет, 你好"


def test_writing_nothing_produces_an_empty_file(tmp_path):
    path = tmp_path / "segments.jsonl"

    assert write_segments(path, []) == 0
    assert path.read_text(encoding="utf-8") == ""


def test_writes_leave_no_partial_files(tmp_path):
    """A killed run must not leave something that looks like a complete dataset."""
    path = tmp_path / "segments.jsonl"

    write_segments(path, [make_segment()])

    assert not path.with_suffix(path.suffix + ".part").exists()


def test_speech_regions_are_written(tmp_path):
    path = tmp_path / "speech.jsonl"

    count = write_speech_regions(path, [SpeechRegion(track=1, t0=0.0, t1=1.5)])

    assert count == 1
    assert read_jsonl(path)[0] == {"track": 1, "t0": 0.0, "t1": 1.5}


def test_meta_records_the_schema_version_and_provenance(tmp_path):
    path = tmp_path / "meta.json"
    meta = TranscriptMeta(
        recording=RecordingMeta(id="Tr4nscR1ptX", notes=[Note(t=61.5, text="marker")]),
        tracks=[TrackStats(track=1, filename="1-alice.flac", username="alice")],
        counts=Counts(tracks=1, segments=2),
        provenance=Provenance(
            craig_stt_version="0.1.0",
            python_version="3.14.0",
            sample_rate=16000,
            engine="faster-whisper",
            model="test-model",
            device="cpu",
            compute_type="float16",
        ),
    )

    write_meta(path, meta)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["recording"]["notes"] == [{"t": 61.5, "text": "marker"}]
    assert payload["provenance"]["model"] == "test-model"
    assert payload["counts"]["segments"] == 2


def test_meta_records_a_live_capture(tmp_path):
    """Downstream needs to know the transcript may be truncated."""
    path = tmp_path / "meta.json"
    meta = TranscriptMeta(
        recording=RecordingMeta(id="Tr4nscR1ptX", live_at_capture=True),
        provenance=Provenance(
            craig_stt_version="0.1.0",
            python_version="3.14.0",
            sample_rate=16000,
            engine="faster-whisper",
            model="test-model",
            device="cpu",
            compute_type="float16",
        ),
    )

    write_meta(path, meta)

    assert json.loads(path.read_text(encoding="utf-8"))["recording"]["live_at_capture"] is True
