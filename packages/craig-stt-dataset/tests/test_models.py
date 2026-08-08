"""Tolerant-reader behaviour of the dataset models.

A dataset written by a newer producer must survive a round trip through an older
consumer. That is one half of the compatibility promise; the other half is that a
consumer never fails on a field it does not use.
"""

from __future__ import annotations

import json

import pytest
from craig_stt_dataset.models import Segment, TrackStats, TranscriptMeta
from pydantic import ValidationError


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


def test_a_track_skipped_before_the_category_existed_reads_as_none() -> None:
    """Older datasets carry only the sentence, and must not become unreadable."""
    track = TrackStats.model_validate({"track": 3, "skipped": True, "skip_reason": "no speech detected"})

    assert track.skip_category is None
    assert "skip_category" not in json.loads(track.model_dump_json(exclude_none=True))


def test_a_skip_category_survives_a_round_trip() -> None:
    track = TrackStats.model_validate(
        {"track": 4, "skipped": True, "skip_category": "ignored", "skip_reason": "ignored: bot account"}
    )

    assert track.skip_category == "ignored"
    assert json.loads(track.model_dump_json(exclude_none=True))["skip_category"] == "ignored"


def test_the_skip_category_is_a_closed_set() -> None:
    """A skip is either a decision or a failure; a third value is a schema change.

    Pinned deliberately. The value is the field consumers branch on, so accepting an
    unknown one would hand them a category they have no defined behaviour for.
    """
    with pytest.raises(ValidationError):
        TrackStats.model_validate({"track": 4, "skipped": True, "skip_category": "postponed"})


def test_null_fields_are_omitted_on_write() -> None:
    """ "Absent means null, never unknown" — the writer contract for consumers."""
    segment = Segment(i=0, t0=1.0, t1=2.0, track=1, text="hi")

    written = json.loads(segment.model_dump_json(exclude_none=True))

    assert "username" not in written
    assert "bleed" not in written
