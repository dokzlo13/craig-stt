"""Cross-track merge.

Craig gives one track per speaker, all sharing a clock, so merging is a sort rather
than a diarization problem. Two things are computed here that only exist *because*
the tracks are separate:

**Overlap** — which other participants were speaking during this segment. In a
single-mixed recording this information is destroyed; here it is exact.

**Bleed** — the same utterance captured on several tracks, which happens when someone
runs speakers instead of headphones. Detected by comparing speech energy across the
overlapping tracks, and *annotated* rather than dropped: a wrong guess would silently
delete real dialogue. Levels are read pre-gain (see :mod:`craig_stt.audio.pcm`), since
normalisation would destroy exactly the relative loudness this test depends on.

Both depend on **tight segment boundaries**, which the engine does not give us for
free: its VAD concatenates speech regions before inference, so one returned segment can
span every gap it was built from — 10 s of speech scattered over 200 s comes back as a
single 200 s segment, which would then appear to overlap everything. Word timestamps
are unaffected, so segments are re-cut at word-level silences before anything else
happens.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field, replace
from itertools import pairwise

from craig_stt_dataset.models import Bleed, Segment, WordSpan

from .audio.pcm import PcmTrack
from .config import MergeSettings
from .logging import get_logger
from .stt.base import EngineSegment, EngineWord

log = get_logger(__name__)


@dataclass(slots=True)
class TrackResult:
    """Everything one track contributed."""

    track: int
    user_id: str | None = None
    username: str | None = None
    segments: list[EngineSegment] = field(default_factory=list)
    regions: list[tuple[float, float]] = field(default_factory=list)
    pcm: PcmTrack | None = None
    gain_db: float = 0.0


class RegionIndex:
    """Overlap queries over one track's sorted, non-overlapping speech regions."""

    __slots__ = ("_regions", "_starts")

    def __init__(self, regions: list[tuple[float, float]]) -> None:
        self._regions = sorted(regions)
        self._starts = [start for start, _ in self._regions]

    def intersection(self, t0: float, t1: float) -> float:
        """Total seconds of speech inside ``[t0, t1]``."""
        if not self._regions or t1 <= t0:
            return 0.0
        total = 0.0
        # Regions are sorted and disjoint, so walking backwards from the last region
        # that starts before t1 can stop as soon as one ends at or before t0.
        for index in range(bisect_right(self._starts, t1) - 1, -1, -1):
            start, end = self._regions[index]
            if end <= t0:
                break
            total += min(end, t1) - max(start, t0)
        return max(0.0, total)


def split_on_word_gaps(segment: EngineSegment, max_gap_s: float) -> list[EngineSegment]:
    """Re-cut one engine segment at word-level silences.

    Without word timestamps there is nothing to cut on, so the segment is returned
    as-is — accurate boundaries effectively require ``stt.word_timestamps``.
    """
    words = segment.words
    if not words or max_gap_s <= 0:
        return [segment]

    groups: list[list[EngineWord]] = [[words[0]]]
    for previous, current in pairwise(words):
        if current.t0 - previous.t1 > max_gap_s:
            groups.append([current])
        else:
            groups[-1].append(current)

    pieces: list[EngineSegment] = []
    for group in groups:
        # faster-whisper words carry their leading space, so join then strip.
        text = "".join(word.word for word in group).strip()
        if not text:
            continue
        pieces.append(replace(segment, t0=group[0].t0, t1=group[-1].t1, text=text, words=group))
    return pieces or [segment]


def merge_tracks(results: list[TrackResult], settings: MergeSettings) -> list[Segment]:
    """Flatten per-track segments into one globally ordered stream."""
    indexes = {r.track: RegionIndex(r.regions) for r in results}
    by_track = {r.track: r for r in results}

    ordered: list[tuple[float, int, TrackResult, EngineSegment]] = [
        (piece.t0, result.track, result, piece)
        for result in results
        for segment in result.segments
        for piece in split_on_word_gaps(segment, settings.split_word_gap_s)
    ]
    ordered.sort(key=lambda item: (item[0], item[1]))

    merged: list[Segment] = []
    dropped = 0
    for t0, track, result, segment in ordered:
        overlap = [
            other
            for other, index in indexes.items()
            if other != track and index.intersection(t0, segment.t1) >= settings.overlap_min_s
        ]
        bleed = _assess_bleed(result, segment, overlap, by_track, settings) if settings.detect_bleed else None

        if bleed is not None and bleed.suspect and settings.drop_bleed:
            dropped += 1
            continue

        text = segment.text.strip()
        if not text:
            # Whisper emits the occasional whitespace-only segment; it carries no
            # information and would show up downstream as an empty speaker turn.
            continue

        merged.append(
            Segment(
                i=len(merged),
                t0=round(t0, 3),
                t1=round(segment.t1, 3),
                track=track,
                user_id=result.user_id,
                username=result.username,
                text=text,
                avg_logprob=segment.avg_logprob,
                no_speech_prob=segment.no_speech_prob,
                compression_ratio=segment.compression_ratio,
                temperature=segment.temperature,
                overlap=sorted(overlap),
                bleed=bleed,
                words=_convert_words(segment),
            )
        )

    if dropped:
        log.warning("dropped segments flagged as microphone bleed", count=dropped)
    return merged


def _convert_words(segment: EngineSegment) -> list[WordSpan] | None:
    if not segment.words:
        return None
    return [
        WordSpan(t0=round(w.t0, 3), t1=round(w.t1, 3), w=w.word, p=round(w.probability, 4) if w.probability else None)
        for w in segment.words
    ]


def _assess_bleed(
    result: TrackResult,
    segment: EngineSegment,
    overlap: list[int],
    by_track: dict[int, TrackResult],
    settings: MergeSettings,
) -> Bleed | None:
    """Compare this segment's level against the overlapping tracks'."""
    if not overlap or result.pcm is None:
        return None

    # rms_dbfs reports the level as recorded, ignoring normalisation gain.
    own = result.pcm.rms_dbfs(segment.t0, segment.t1)
    if own is None:
        return None

    loudest_track: int | None = None
    loudest_level: float | None = None
    for other in overlap:
        candidate = by_track.get(other)
        if candidate is None or candidate.pcm is None:
            continue
        level = candidate.pcm.rms_dbfs(segment.t0, segment.t1)
        if level is None:
            continue
        if loudest_level is None or level > loudest_level:
            loudest_level, loudest_track = level, other

    if loudest_level is None:
        return None

    delta = own - loudest_level
    return Bleed(
        suspect=delta <= -settings.bleed_delta_db,
        louder_track=loudest_track,
        delta_db=round(delta, 1),
    )
