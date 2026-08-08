"""Who is on which track, and which of them to leave out.

A recording's track numbers are assigned by join order, so they differ between
sessions. Naming a participant is therefore the only stable way to exclude one — a
music bot playing into the voice channel is recorded as its own track like anybody
else, and cooking plus transcribing it is pure waste.

The same participant reaches us in three shapes, and matching has to reconcile all of
them:

* the API — ``username`` and ``discriminator`` as separate fields, plus ``globalName``
  and a ``bot`` flag;
* ``info.txt`` — one string per track with the discriminator already stripped by
  :func:`craig_stt.archive.parse_info_txt`, and no bot flag at all;
* the track filename — Craig's sanitised form, where ``a.name`` becomes ``a_name``.

So names are compared normalised (casefolded, ``.`` and whitespace collapsed to ``_``)
against every candidate spelling, and a pattern carrying a discriminator is tried both
with and without it. Discord IDs are compared exactly: they are opaque and a
normalisation that ever altered one would silently match the wrong account.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from .archive import InfoTxt, TrackFile
from .craig import RecordingResponse

_DISCRIMINATOR = re.compile(r"#\d{1,4}$")
_SEPARATORS = re.compile(r"[.\s]+")


@dataclass(frozen=True, slots=True)
class Participant:
    """One recorded track's owner, from whichever sources described them."""

    track: int
    user_id: str | None = None
    username: str | None = None
    discriminator: str | None = None
    global_name: str | None = None
    bot: bool = False
    filename: str | None = None

    @property
    def display(self) -> str:
        name = self.username or self.global_name or "unknown"
        if self.discriminator and self.discriminator != "0":
            return f"{name}#{self.discriminator}"
        return name

    def names(self) -> set[str]:
        """Every spelling of this participant a pattern may reasonably use."""
        spellings = {self.username, self.global_name, self.filename}
        if self.username and self.discriminator:
            spellings.add(f"{self.username}#{self.discriminator}")
        return {normalise(name) for name in spellings if name}


@dataclass(frozen=True, slots=True)
class IgnoreDecision:
    """Which tracks to leave out, and why."""

    tracks: dict[int, str] = field(default_factory=dict)
    unmatched: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.tracks)

    @property
    def numbers(self) -> list[int]:
        return sorted(self.tracks)


@dataclass(frozen=True, slots=True)
class IgnoredTrack:
    """An excluded track, kept so ``meta.json`` can say the omission was deliberate.

    ``filename`` is empty when the track was excluded before cooking and therefore
    never existed on disk.
    """

    track: int
    reason: str
    user_id: str | None = None
    username: str | None = None
    filename: str | None = None


def normalise(name: str) -> str:
    """Casefold and collapse the separators Craig rewrites in filenames."""
    return _SEPARATORS.sub("_", name.strip()).casefold()


def matches(participant: Participant, pattern: str) -> bool:
    """Does ``pattern`` name this participant, as an ID or as any of their names?"""
    pattern = pattern.strip()
    if not pattern:
        return False
    if participant.user_id and pattern == participant.user_id:
        return True
    names = participant.names()
    candidates = {normalise(pattern), normalise(_DISCRIMINATOR.sub("", pattern))}
    return bool(names & candidates)


def from_api(recording: RecordingResponse) -> list[Participant]:
    return [
        Participant(
            track=user.track,
            user_id=user.id or None,
            username=user.username,
            discriminator=user.discriminator,
            global_name=user.global_name,
            bot=bool(user.bot),
        )
        for user in recording.users
    ]


def from_info(info: InfoTxt) -> list[Participant]:
    """``info.txt`` lists tracks in order and carries no track number of its own."""
    return [
        Participant(track=index, user_id=user_id, username=username or None)
        for index, (username, user_id) in enumerate(info.tracks, start=1)
    ]


def build_roster(
    info: InfoTxt | None = None,
    api: RecordingResponse | None = None,
    tracks: Iterable[TrackFile] | None = None,
) -> list[Participant]:
    """Merge every identity source into one participant per track.

    The API wins because it is the only source carrying real track numbers, a bot flag
    and a discriminator. ``info.txt`` fills in when there is no API access, and the
    filename contributes its sanitised name so a pattern can still match a track whose
    owner nothing else identified. Only the API is available before cooking, which is
    why every argument is optional.
    """
    merged: dict[int, Participant] = {p.track: p for p in from_info(info)} if info else {}
    if api is not None:
        for participant in from_api(api):
            merged[participant.track] = participant
    for track_file in tracks or ():
        existing = merged.get(track_file.track, Participant(track=track_file.track))
        merged[track_file.track] = Participant(
            track=existing.track,
            user_id=existing.user_id,
            username=existing.username or track_file.username,
            discriminator=existing.discriminator,
            global_name=existing.global_name,
            bot=existing.bot,
            filename=track_file.username,
        )
    return [merged[track] for track in sorted(merged)]


def resolve_ignored(
    roster: Sequence[Participant],
    patterns: Sequence[str] = (),
    *,
    ignore_bots: bool = False,
    ignore_tracks: Sequence[int] = (),
) -> IgnoreDecision:
    """Decide which tracks to exclude.

    Unmatched patterns are reported, not raised: a configured list is shared across
    sessions, and a participant simply not being in this one is normal.
    """
    reasons: dict[int, str] = {}
    for number in ignore_tracks:
        reasons.setdefault(number, "ignored: listed in craig.ignore_tracks")
    if ignore_bots:
        for participant in roster:
            if participant.bot:
                reasons.setdefault(participant.track, "ignored: bot account")

    unmatched: list[str] = []
    for pattern in patterns:
        hits = [p for p in roster if matches(p, pattern)]
        if not hits:
            unmatched.append(pattern)
            continue
        for participant in hits:
            reasons[participant.track] = f'ignored: matched "{pattern}"'
    return IgnoreDecision(tracks=reasons, unmatched=unmatched)


def describe_roster(roster: Sequence[Participant]) -> str:
    """A one-line roster for the warning that reports an unmatched pattern."""
    if not roster:
        return "(no tracks)"
    return ", ".join(f"{p.track}={p.display}" for p in roster)
