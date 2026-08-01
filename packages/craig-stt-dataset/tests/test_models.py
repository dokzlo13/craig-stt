"""Tolerant-reader behaviour of the dataset models.

A dataset written by a newer producer must survive a round trip through an older
consumer. That is one half of the compatibility promise; the other half is that a
consumer never fails on a field it does not use.
"""

from __future__ import annotations

import json

from craig_stt_dataset.models import Segment, TranscriptMeta


def test_unknown_segment_field_is_preserved_not_dropped() -> None:
    raw = {"i": 0, "t0": 1.0, "t1": 2.0, "track": 1, "text": "hi", "language": "ru"}

    segment = Segment.model_validate(raw)

    assert json.loads(segment.model_dump_json())["language"] == "ru"


def test_unknown_nested_field_is_preserved() -> None:
    raw = {
        "i": 0,
        "t0": 1.0,
        "t1": 2.0,
        "track": 1,
        "text": "hi",
        "bleed": {"suspect": True, "confidence": 0.4},
    }

    segment = Segment.model_validate(raw)

    assert json.loads(segment.model_dump_json())["bleed"]["confidence"] == 0.4


def test_unknown_meta_field_does_not_raise(minimal_meta_dict: dict[str, object]) -> None:
    minimal_meta_dict["future_section"] = {"anything": [1, 2, 3]}

    meta = TranscriptMeta.model_validate(minimal_meta_dict)

    assert meta.recording.id == "EXAMPLEREC01"


def test_absent_optional_fields_fall_back_to_defaults() -> None:
    segment = Segment.model_validate({"i": 0, "t0": 1.0, "t1": 2.0, "track": 1, "text": "hi"})

    assert segment.overlap == []
    assert segment.words is None
    assert segment.bleed is None
    assert segment.username is None


def test_null_fields_are_omitted_on_write() -> None:
    """ "Absent means null, never unknown" — the writer contract for consumers."""
    segment = Segment(i=0, t0=1.0, t1=2.0, track=1, text="hi")

    written = json.loads(segment.model_dump_json(exclude_none=True))

    assert "username" not in written
    assert "bleed" not in written
