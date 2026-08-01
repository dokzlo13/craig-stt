"""Turn assembly rules.

Every test here is a rule two implementations have to agree on, because turn IDs
end up in generated documents as evidence links.
"""

from __future__ import annotations

import pytest
from craig_stt_dataset.models import Segment
from craig_stt_dataset.turns import assemble_turns, turn_id
from synthetic import make_segment


def seg(i: int, t0: float, t1: float, track: int, text: str = "x", **extra) -> Segment:
    return Segment.model_validate(make_segment(i, t0, t1, track, text, **extra))


def test_same_speaker_within_the_gap_merges() -> None:
    turns = list(assemble_turns([seg(0, 0.0, 1.0, 1, "one"), seg(1, 1.4, 2.0, 1, "two")], merge_gap_s=1.5))

    assert len(turns) == 1
    assert turns[0].text == "one two"
    assert turns[0].segment_indices == [0, 1]


def test_same_speaker_beyond_the_gap_does_not_merge() -> None:
    turns = list(assemble_turns([seg(0, 0.0, 1.0, 1, "one"), seg(1, 3.0, 4.0, 1, "two")], merge_gap_s=1.5))

    assert [turn.text for turn in turns] == ["one", "two"]


def test_interleaved_speech_stays_interleaved() -> None:
    """A→B→A does not merge the two A turns, however small the gap.

    Merging across an interjection would silently reorder the conversation, and the
    reordering would be invisible in the output.
    """
    segments = [seg(0, 0.0, 1.0, 1, "first"), seg(1, 1.05, 1.5, 2, "cutting in"), seg(2, 1.6, 2.0, 1, "second")]

    turns = list(assemble_turns(segments, merge_gap_s=1.5))

    assert [(turn.track, turn.text) for turn in turns] == [(1, "first"), (2, "cutting in"), (1, "second")]


def test_a_change_in_bleed_flag_splits_a_turn() -> None:
    """Joining a doubtful segment to genuine speech would launder it into confidence."""
    segments = [
        seg(0, 0.0, 1.0, 1, "real"),
        seg(1, 1.1, 2.0, 1, "maybe someone else", bleed={"suspect": True}),
    ]

    turns = list(assemble_turns(segments, merge_gap_s=1.5))

    assert [turn.bleed_suspect for turn in turns] == [False, True]


def test_bleed_suspect_is_uniform_across_a_turn() -> None:
    segments = [
        seg(0, 0.0, 1.0, 1, "a", bleed={"suspect": True}),
        seg(1, 1.1, 2.0, 1, "b", bleed={"suspect": True}),
    ]

    (turn,) = list(assemble_turns(segments, merge_gap_s=1.5))

    assert turn.bleed_suspect is True
    assert turn.segment_indices == [0, 1]


def test_drop_bleed_removes_suspect_segments() -> None:
    segments = [seg(0, 0.0, 1.0, 1, "real"), seg(1, 1.1, 2.0, 1, "leak", bleed={"suspect": True})]

    turns = list(assemble_turns(segments, merge_gap_s=1.5, drop_bleed=True))

    assert [turn.text for turn in turns] == ["real"]


def test_overlap_is_the_sorted_union_over_merged_segments() -> None:
    """Sorted because the source is a set, and two runs must be byte-identical."""
    segments = [seg(0, 0.0, 1.0, 1, "a", overlap=[3, 2]), seg(1, 1.1, 2.0, 1, "b", overlap=[2, 5])]

    (turn,) = list(assemble_turns(segments, merge_gap_s=1.5))

    assert turn.overlap == [2, 3, 5]


def test_empty_text_is_dropped_but_still_extends_its_turn() -> None:
    """Dropping it before merging would shorten turns and lose overlap."""
    segments = [seg(0, 0.0, 1.0, 1, "spoken"), seg(1, 1.1, 4.0, 1, "   ", overlap=[9])]

    (turn,) = list(assemble_turns(segments, merge_gap_s=1.5))

    assert turn.text == "spoken"
    assert turn.t1 == 4.0
    assert turn.overlap == [9]


def test_a_turn_that_is_entirely_empty_is_not_emitted() -> None:
    turns = list(assemble_turns([seg(0, 0.0, 1.0, 1, "  "), seg(1, 9.0, 9.5, 2, "real")]))

    assert [turn.text for turn in turns] == ["real"]


def test_zero_merge_gap_disables_merging() -> None:
    turns = list(assemble_turns([seg(0, 0.0, 1.0, 1, "a"), seg(1, 1.0, 2.0, 1, "b")], merge_gap_s=0.0))

    assert len(turns) == 2


def test_ids_are_unique_for_two_tracks_starting_together() -> None:
    turns = list(assemble_turns([seg(0, 4512.34, 4513.0, 1, "a"), seg(1, 4512.34, 4513.0, 2, "b")]))

    assert turns[0].id != turns[1].id
    assert {turn.id for turn in turns} == {"t451234-1", "t451234-2"}


def test_ids_are_unique_for_same_track_turns_in_one_second() -> None:
    """A small merge gap can leave two turns on one track inside the same second."""
    turns = list(assemble_turns([seg(0, 10.10, 10.20, 1, "a"), seg(1, 10.80, 10.9, 1, "b")], merge_gap_s=0.1))

    assert len({turn.id for turn in turns}) == 2


def test_ids_are_stable_across_runs() -> None:
    segments = [seg(0, 1.234, 2.0, 1, "a"), seg(1, 9.0, 9.5, 2, "b")]

    first = [turn.id for turn in assemble_turns(segments)]
    second = [turn.id for turn in assemble_turns(segments)]

    assert first == second == ["t123-1", "t900-2"]


@pytest.mark.parametrize(
    ("t0", "track", "expected"),
    [(0.0, 1, "t0-1"), (1.005, 2, "t100-2"), (4512.345, 3, "t451234-3"), (10.999, 1, "t1100-1")],
)
def test_id_formula_is_centiseconds_and_track(t0: float, track: int, expected: str) -> None:
    assert turn_id(t0, track) == expected
