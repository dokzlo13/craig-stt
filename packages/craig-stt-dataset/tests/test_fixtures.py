"""Golden fixtures: one committed dataset per version ever shipped.

This is the test that makes the compatibility promise real. Every version keeps a
tiny dataset here, and all of them must open with the current package. When a
breaking change lands without its migration, this goes red — which is the whole
point, because the alternative is discovering it years later against an archive that
cannot be regenerated.

The fixtures are entirely invented: example.com, made-up recording IDs and Discord
snowflakes, nonsense transcript text.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from craig_stt_dataset import open_dataset
from craig_stt_dataset.migrations import CURRENT_VERSION, supported_versions
from craig_stt_dataset.models import SCHEMA_VERSION

FIXTURES = Path(__file__).parent / "fixtures"
VERSIONS = sorted(int(path.name.removeprefix("v")) for path in FIXTURES.iterdir() if path.is_dir())

#: The decoded-content expectation each fixture is compared against, field for field.
EXPECTATION = "expected.json"


def fixture_dir(version: int) -> Path:
    return FIXTURES / f"v{version}"


def test_every_shipped_version_has_a_fixture() -> None:
    """A version with no fixture is a version nobody is checking."""
    assert set(VERSIONS) == supported_versions()


@pytest.mark.parametrize("version", VERSIONS)
def test_fixture_opens_and_verifies(version: int) -> None:
    ds = open_dataset(fixture_dir(version), verify=True)

    assert ds.schema_version == version
    assert ds.recording_id == "EXAMPLEREC01"


@pytest.mark.parametrize("version", VERSIONS)
def test_fixture_migrates_to_the_current_models(version: int) -> None:
    ds = open_dataset(fixture_dir(version))

    segments = list(ds.iter_segments())

    assert len(segments) == 4
    assert [segment.i for segment in segments] == [0, 1, 2, 3]
    assert ds.meta.counts.tracks == 4
    assert ds.meta.recording.notes[0].text == "scene one"


@pytest.mark.parametrize("version", VERSIONS)
def test_fixture_decodes_to_exactly_the_expected_content(version: int) -> None:
    """The whole decoded dataset, field for field, against a committed expectation.

    Spot-checking a handful of fields is not enough, and the gap is not theoretical:
    with ``extra="allow"``, renaming a model field leaves the old key readable in
    ``__pydantic_extra__``, so attribute access on the *other* fields keeps working
    and a rename sails through. Comparing the full ``model_dump`` is what makes an
    unmigrated breaking change — to any field, including ones no test names — fail
    here rather than years later against an archive nobody can regenerate.

    A legitimate breaking change updates ``expected.json`` in the same commit, and
    that edit is the reviewable artifact.
    """
    root = fixture_dir(version)
    expected = json.loads((root / EXPECTATION).read_text(encoding="utf-8"))
    ds = open_dataset(root)

    actual = {
        "meta": ds.meta.model_dump(mode="json", exclude_none=True),
        "segments": [segment.model_dump(mode="json", exclude_none=True) for segment in ds.iter_segments()],
        "speech": [region.model_dump(mode="json", exclude_none=True) for region in ds.speech_regions()],
        "turns": [dataclasses.asdict(turn) for turn in ds.turns(merge_gap_s=1.5)],
    }

    assert actual == expected


@pytest.mark.parametrize("version", VERSIONS)
def test_fixture_exercises_the_awkward_fields(version: int) -> None:
    """Word timestamps, overlap, bleed and a skipped track — the parts that break."""
    ds = open_dataset(fixture_dir(version))
    segments = list(ds.iter_segments())

    assert segments[0].words is not None and segments[0].words[0].w == " first"
    assert segments[2].overlap == [1]
    assert segments[3].bleed is not None and segments[3].bleed.suspect is True
    assert [speaker.skipped for speaker in ds.speakers()] == [False, False, True, True]


@pytest.mark.parametrize("version", VERSIONS)
def test_fixture_carries_a_skip_category_and_a_track_without_one(version: int) -> None:
    """Absent is a state of its own: skipped before the field existed reads as None.

    Both halves matter. A consumer that branches on the category has to handle the
    older datasets that carry only the sentence, and every fixture is one of those
    until a track is written with the field.
    """
    tracks = {track.track: track for track in open_dataset(fixture_dir(version)).meta.tracks}

    assert tracks[3].skipped is True and tracks[3].skip_category is None
    assert tracks[4].skipped is True and tracks[4].skip_category == "ignored"
    assert tracks[1].skipped is False and tracks[1].skip_category is None


@pytest.mark.parametrize("version", VERSIONS)
def test_fixture_turns_are_stable(version: int) -> None:
    """Turn IDs are cited by generated documents; they must not drift silently."""
    turns = list(open_dataset(fixture_dir(version)).turns(merge_gap_s=1.5))

    assert [turn.id for turn in turns] == ["t100-1", "t500-2", "t540-1"]
    assert turns[0].text == "first line still alice"
    assert turns[2].bleed_suspect is True


def test_the_current_version_has_a_fixture() -> None:
    assert SCHEMA_VERSION in VERSIONS
    assert CURRENT_VERSION == SCHEMA_VERSION
