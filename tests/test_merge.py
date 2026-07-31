"""Cross-track merge: segment re-cutting, overlap, bleed.

The correctness core. Everything downstream reads these timestamps and labels, and two
of the three behaviours here exist to work around engine quirks rather than to
implement something obvious — so they need pinning.
"""

from __future__ import annotations

import numpy as np
import pytest

from craig_stt.audio.pcm import PcmTrack
from craig_stt.config import MergeSettings
from craig_stt.merge import RegionIndex, TrackResult, merge_tracks, split_on_word_gaps
from craig_stt.stt.base import EngineSegment, EngineWord


def seg(t0: float, t1: float, text: str, words: list[EngineWord] | None = None) -> EngineSegment:
    return EngineSegment(t0=t0, t1=t1, text=text, words=words)


def word(t0: float, t1: float, text: str) -> EngineWord:
    return EngineWord(t0=t0, t1=t1, word=f" {text}")


def pcm_at(tmp_path, track: int, amplitude: int) -> PcmTrack:
    path = tmp_path / f"{track:02d}.s16"
    path.write_bytes(np.full(16000 * 4, amplitude, dtype=np.int16).tobytes())
    return PcmTrack(track=track, path=path, sample_rate=16000)


# ------------------------------------------------------------------ region index


@pytest.mark.parametrize(
    ("window", "expected"),
    [
        ((0.5, 6.0), 1.5),  # 0.5 of the first region + 1.0 of the second
        ((2.0, 4.0), 0.0),  # entirely in a gap
        ((20.0, 30.0), 0.0),  # past the end
        ((0.0, 11.0), 4.0),  # spans all three regions
        ((5.0, 5.0), 0.0),  # empty window
    ],
)
def test_region_index_intersection(window, expected):
    index = RegionIndex([(0.0, 1.0), (5.0, 7.0), (10.0, 11.0)])

    assert index.intersection(*window) == pytest.approx(expected)


def test_region_index_handles_unsorted_input():
    index = RegionIndex([(10.0, 11.0), (0.0, 1.0)])

    assert index.intersection(0.0, 11.0) == pytest.approx(2.0)


def test_empty_region_index_never_overlaps():
    assert RegionIndex([]).intersection(0.0, 100.0) == 0.0


# ------------------------------------------------------------- segment re-cutting


def test_split_recuts_a_segment_stretched_across_a_gap():
    """The engine's VAD concatenates speech, so one segment can span every gap in it.

    Observed on real audio: 10 s of scattered speech returned as a single 204 s segment,
    which then appeared to overlap every other speaker.
    """
    stretched = seg(
        0.5,
        180.6,
        "hello world bye",
        [word(0.5, 0.9, "hello"), word(0.9, 1.4, "world"), word(180.0, 180.6, "bye")],
    )

    pieces = split_on_word_gaps(stretched, max_gap_s=1.0)

    assert len(pieces) == 2
    assert (pieces[0].t0, pieces[0].t1) == (0.5, 1.4)
    assert pieces[0].text == "hello world"
    assert (pieces[1].t0, pieces[1].t1) == (180.0, 180.6)
    assert pieces[1].text == "bye"


def test_split_tightens_boundaries_even_without_a_gap():
    """Segment bounds are looser than the words inside them; overlap needs the tight ones."""
    loose = seg(0.0, 30.0, "hello world", [word(4.0, 4.5, "hello"), word(4.5, 5.0, "world")])

    (piece,) = split_on_word_gaps(loose, max_gap_s=1.0)

    assert (piece.t0, piece.t1) == (4.0, 5.0)


def test_split_preserves_per_piece_words():
    stretched = seg(0.0, 20.0, "a b", [word(0.0, 0.5, "a"), word(10.0, 10.5, "b")])

    pieces = split_on_word_gaps(stretched, max_gap_s=1.0)

    assert [len(p.words or []) for p in pieces] == [1, 1]


def test_split_carries_quality_metrics_onto_every_piece():
    """Downstream filters on these; losing them on a split would hide bad segments."""
    original = EngineSegment(
        t0=0.0,
        t1=20.0,
        text="a b",
        avg_logprob=-0.5,
        no_speech_prob=0.1,
        compression_ratio=1.2,
        temperature=0.0,
        words=[word(0.0, 0.5, "a"), word(10.0, 10.5, "b")],
    )

    for piece in split_on_word_gaps(original, max_gap_s=1.0):
        assert piece.avg_logprob == -0.5
        assert piece.no_speech_prob == 0.1
        assert piece.compression_ratio == 1.2


@pytest.mark.parametrize("max_gap", [0.0, -1.0])
def test_split_is_disabled_by_a_non_positive_gap(max_gap):
    original = seg(0.0, 20.0, "a b", [word(0.0, 0.5, "a"), word(10.0, 10.5, "b")])

    assert split_on_word_gaps(original, max_gap_s=max_gap) == [original]


def test_split_without_word_timestamps_is_a_noop():
    """Accurate boundaries effectively require stt.word_timestamps."""
    original = seg(0.0, 5.0, "no words")

    assert split_on_word_gaps(original, max_gap_s=1.0) == [original]


# ----------------------------------------------------------------------- merging


def test_merge_orders_globally_and_indexes_sequentially():
    a = TrackResult(
        track=1,
        username="alice",
        segments=[seg(0.0, 2.0, "first"), seg(10.0, 11.0, "third")],
        regions=[(0.0, 2.0), (10.0, 11.0)],
    )
    b = TrackResult(track=2, username="bob", segments=[seg(1.0, 3.0, "second")], regions=[(1.0, 3.0)])

    merged = merge_tracks([a, b], MergeSettings(detect_bleed=False))

    assert [s.text for s in merged] == ["first", "second", "third"]
    assert [s.i for s in merged] == [0, 1, 2]
    assert [s.track for s in merged] == [1, 2, 1]


def test_merge_annotates_overlap_from_speech_regions():
    a = TrackResult(track=1, segments=[seg(0.0, 2.0, "a"), seg(10.0, 11.0, "c")], regions=[(0.0, 2.0), (10.0, 11.0)])
    b = TrackResult(track=2, segments=[seg(1.0, 3.0, "b")], regions=[(1.0, 3.0)])

    merged = merge_tracks([a, b], MergeSettings(detect_bleed=False))

    assert merged[0].overlap == [2]
    assert merged[1].overlap == [1]
    assert merged[2].overlap == []  # nobody else was speaking


def test_merge_ignores_overlap_below_the_threshold():
    a = TrackResult(track=1, segments=[seg(0.0, 1.0, "a")], regions=[(0.0, 1.0)])
    b = TrackResult(track=2, segments=[], regions=[(0.99, 5.0)])  # 0.01 s intersection

    merged = merge_tracks([a, b], MergeSettings(detect_bleed=False, overlap_min_s=0.12))

    assert merged[0].overlap == []


def test_merge_carries_speaker_identity_onto_every_segment():
    result = TrackResult(
        track=3,
        user_id="200000000000000003",
        username="carol",
        segments=[seg(0.0, 1.0, "hi")],
        regions=[(0.0, 1.0)],
    )

    (merged,) = merge_tracks([result], MergeSettings(detect_bleed=False))

    assert merged.username == "carol"
    assert merged.user_id == "200000000000000003"


def test_merge_of_nothing_is_empty():
    assert merge_tracks([], MergeSettings()) == []


def test_merge_drops_empty_text():
    result = TrackResult(track=1, segments=[seg(0.0, 1.0, "   ")], regions=[(0.0, 1.0)])

    assert merge_tracks([result], MergeSettings(detect_bleed=False)) == []


# ------------------------------------------------------------------------- bleed


def test_bleed_flags_the_much_quieter_track(tmp_path):
    """The same utterance on two mics: the far one is a copy, not a speaker."""
    quiet = TrackResult(track=1, segments=[seg(0.0, 1.0, "echo")], regions=[(0.0, 1.0)], pcm=pcm_at(tmp_path, 1, 50))
    loud = TrackResult(
        track=2, segments=[seg(0.0, 1.0, "original")], regions=[(0.0, 1.0)], pcm=pcm_at(tmp_path, 2, 8000)
    )

    merged = merge_tracks([quiet, loud], MergeSettings(detect_bleed=True, bleed_delta_db=9.0))
    by_track = {s.track: s for s in merged}

    assert by_track[1].bleed is not None
    assert by_track[1].bleed.suspect is True
    assert by_track[1].bleed.louder_track == 2
    assert by_track[2].bleed is not None
    assert by_track[2].bleed.suspect is False


def test_bleed_ignores_comparable_levels(tmp_path):
    """Two people genuinely talking at once must not be mistaken for leakage."""
    a = TrackResult(track=1, segments=[seg(0.0, 1.0, "a")], regions=[(0.0, 1.0)], pcm=pcm_at(tmp_path, 1, 7000))
    b = TrackResult(track=2, segments=[seg(0.0, 1.0, "b")], regions=[(0.0, 1.0)], pcm=pcm_at(tmp_path, 2, 8000))

    merged = merge_tracks([a, b], MergeSettings(detect_bleed=True, bleed_delta_db=9.0))

    assert all(s.bleed is not None and s.bleed.suspect is False for s in merged)


def test_bleed_uses_recorded_levels_not_normalised_ones(tmp_path):
    """Gain is applied at read time precisely so this comparison stays meaningful.

    A quiet track lifted by +30 dB must still read as quiet here, or every boosted
    participant would look like the loudest speaker in the room.
    """
    from craig_stt.audio.transforms import Gain, ReadChain

    quiet = pcm_at(tmp_path, 1, 50)
    quiet.read_chain = ReadChain([Gain(gain_db=30.0)])
    loud = pcm_at(tmp_path, 2, 8000)

    merged = merge_tracks(
        [
            TrackResult(track=1, segments=[seg(0.0, 1.0, "echo")], regions=[(0.0, 1.0)], pcm=quiet),
            TrackResult(track=2, segments=[seg(0.0, 1.0, "original")], regions=[(0.0, 1.0)], pcm=loud),
        ],
        MergeSettings(detect_bleed=True, bleed_delta_db=9.0),
    )
    by_track = {s.track: s for s in merged}

    assert by_track[1].bleed is not None
    assert by_track[1].bleed.suspect is True


def test_bleed_needs_audio_and_is_skipped_without_it():
    a = TrackResult(track=1, segments=[seg(0.0, 1.0, "a")], regions=[(0.0, 1.0)])
    b = TrackResult(track=2, segments=[], regions=[(0.0, 1.0)])

    (merged,) = merge_tracks([a, b], MergeSettings(detect_bleed=True))

    assert merged.bleed is None


def test_bleed_is_not_computed_without_overlap(tmp_path):
    alone = TrackResult(track=1, segments=[seg(0.0, 1.0, "a")], regions=[(0.0, 1.0)], pcm=pcm_at(tmp_path, 1, 5000))

    (merged,) = merge_tracks([alone], MergeSettings(detect_bleed=True))

    assert merged.bleed is None


def test_drop_bleed_is_opt_in(tmp_path):
    """Dropping is destructive, so annotating has to be the default."""
    tracks = [
        TrackResult(track=1, segments=[seg(0.0, 1.0, "echo")], regions=[(0.0, 1.0)], pcm=pcm_at(tmp_path, 1, 50)),
        TrackResult(track=2, segments=[seg(0.0, 1.0, "real")], regions=[(0.0, 1.0)], pcm=pcm_at(tmp_path, 2, 8000)),
    ]

    annotated = merge_tracks(tracks, MergeSettings(detect_bleed=True, drop_bleed=False))
    dropped = merge_tracks(tracks, MergeSettings(detect_bleed=True, drop_bleed=True))

    assert len(annotated) == 2
    assert [s.text for s in dropped] == ["real"]
    assert [s.i for s in dropped] == [0]  # indices stay contiguous after dropping
