"""Turn assembly: consecutive same-speaker segments merged into readable turns.

This is the one piece of *mechanical* processing the package provides, and it is
here for a specific reason. Generated documents cite turn IDs — a recap bullet links
to the line that supports it — so two implementations that disagree by a single
merge produce evidence links that point at the wrong words. One implementation,
stated rules, one ID formula.

The rules below are normative. Three of them look like details and are not:

**Merging is against the previous turn in global time order only.** A→B→A does not
merge the two A turns, however small the gap, because interleaved speech must stay
interleaved — merging across an interjection would silently reorder the
conversation.

**The bleed flag is part of the merge predicate.** A bleed-suspect segment is
probably someone else's voice picked up on this track; joining it to genuine speech
would launder a doubtful segment into a confident one. As a consequence
``bleed_suspect`` is uniform across a turn rather than "any merged segment".

**Empty text is dropped after merging, not before.** A silent segment still
contributes its time span and its overlap set to the turn it lands in; removing it
first would shorten turns and lose overlap information.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from .models import Segment

#: Matches ``scripts/render_markdown.py``'s default, which is the number a human
#: reading a transcript has been calibrated against.
DEFAULT_MERGE_GAP_S = 1.5


@dataclass(slots=True)
class Turn:
    """One speaker's uninterrupted run of speech."""

    id: str
    t0: float
    t1: float
    track: int
    user_id: str | None = None
    username: str | None = None
    text: str = ""
    segment_indices: list[int] = field(default_factory=list)
    overlap: list[int] = field(default_factory=list)
    bleed_suspect: bool = False


def turn_id(t0: float, track: int) -> str:
    """Stable identifier for a turn: centisecond start plus track.

    Centiseconds rather than seconds because two turns on the same track can begin
    inside the same second once the merge gap is small; the track suffix separates
    speakers who begin together.

    Stability has two preconditions, and both bite in practice. The ID moves if the
    merge gap changes, and it moves if the recording is transcribed again — a new
    ASR pass shifts every ``t0`` by milliseconds. Anything that writes these IDs
    into a durable document must record the merge gap *and* the dataset digest
    beside them, and re-link when either changes.
    """
    return f"t{round(t0 * 100)}-{track}"


@dataclass(slots=True)
class _Builder:
    track: int
    t0: float
    t1: float
    user_id: str | None
    username: str | None
    bleed: bool
    texts: list[str] = field(default_factory=list)
    indices: list[int] = field(default_factory=list)
    overlap: set[int] = field(default_factory=set)

    def finish(self) -> Turn:
        return Turn(
            id=turn_id(self.t0, self.track),
            t0=self.t0,
            t1=self.t1,
            track=self.track,
            user_id=self.user_id,
            username=self.username,
            text=" ".join(part.strip() for part in self.texts if part.strip()),
            segment_indices=list(self.indices),
            # A set has no order; sorting is what makes two runs byte-identical.
            overlap=sorted(self.overlap),
            bleed_suspect=self.bleed,
        )


def assemble_turns(
    segments: Iterable[Segment],
    *,
    merge_gap_s: float = DEFAULT_MERGE_GAP_S,
    drop_bleed: bool = False,
) -> Iterator[Turn]:
    """Merge ``segments`` into turns.

    ``segments`` must already be in global time order — ``segments.jsonl`` is written
    that way, so a caller streaming the file is fine.

    ``drop_bleed`` removes bleed-suspect segments entirely. Off by default: bleed is
    annotated, never silently dropped, because a wrong guess deletes real dialogue.
    A consumer feeding a language model has the opposite trade-off — a misattributed
    line is worse than a missing one — and can opt in.
    """
    current: _Builder | None = None

    for segment in segments:
        bleed = bool(segment.bleed and segment.bleed.suspect)
        if drop_bleed and bleed:
            continue

        mergeable = (
            current is not None
            and current.track == segment.track
            and current.bleed == bleed
            and merge_gap_s > 0
            and segment.t0 - current.t1 <= merge_gap_s
        )
        if mergeable and current is not None:
            current.t1 = max(current.t1, segment.t1)
            current.texts.append(segment.text)
            current.indices.append(segment.i)
            current.overlap.update(segment.overlap)
            continue

        if current is not None:
            finished = current.finish()
            if finished.text:
                yield finished

        current = _Builder(
            track=segment.track,
            t0=segment.t0,
            t1=segment.t1,
            user_id=segment.user_id,
            username=segment.username,
            bleed=bleed,
            texts=[segment.text],
            indices=[segment.i],
            overlap=set(segment.overlap),
        )

    if current is not None:
        finished = current.finish()
        if finished.text:
            yield finished
