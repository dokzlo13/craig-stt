"""Matching a configured name or ID against the participants of one recording.

Track numbers are assigned per recording by join order, so an exclusion has to be
written as a name or an ID. The same participant reaches us spelled three different
ways — API fields, a discriminator-stripped ``info.txt`` line, a sanitised filename —
and every one of them has to match the name a user copies off the recording page.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from craig_stt.archive import TrackFile, parse_info_txt
from craig_stt.craig import RecordingResponse
from craig_stt.roster import Participant, build_roster, resolve_ignored
from tests.conftest import BOT, BOT_DISCRIMINATOR, SPEAKERS, make_info_txt, make_user


@pytest.fixture
def api_roster() -> list[Participant]:
    """The roster as the API describes it: discriminators, global names, bot flags."""
    payload = {
        "recording": {"id": "Tr4nscR1ptX"},
        "users": [make_user(track, nickname, user_id) for track, nickname, user_id in SPEAKERS]
        + [make_user(*BOT, bot=True, discriminator=BOT_DISCRIMINATOR)],
    }
    return build_roster(api=RecordingResponse.model_validate(payload))


@pytest.fixture
def info_roster() -> list[Participant]:
    """The roster as a local archive describes it: names only, discriminator stripped."""
    speakers = [*SPEAKERS, BOT]
    return build_roster(parse_info_txt(make_info_txt(speakers=speakers)))


def ignored_tracks(roster: list[Participant], *patterns: str) -> list[int]:
    return resolve_ignored(roster, patterns).numbers


def test_a_discord_id_matches_exactly(api_roster):
    assert ignored_tracks(api_roster, BOT[2]) == [BOT[0]]


def test_a_username_matches(api_roster):
    assert ignored_tracks(api_roster, BOT[1]) == [BOT[0]]


def test_a_global_name_matches(api_roster):
    """The recording page shows whichever of the two Discord is displaying."""
    assert ignored_tracks(api_roster, "Alice") == [1]


def test_a_name_with_its_discriminator_matches(api_roster):
    """Bots keep a discriminator, so the page shows `Jukebox#4242`, not `Jukebox`."""
    assert ignored_tracks(api_roster, f"{BOT[1]}#{BOT_DISCRIMINATOR}") == [BOT[0]]


def test_a_name_with_a_discriminator_matches_an_archive_that_stripped_it(info_roster):
    """``info.txt`` parsing drops `#NNNN`, so the two spellings must still meet.

    Without this, the same config works against a /rec URL and silently excludes
    nobody when the source is a local zip.
    """
    assert ignored_tracks(info_roster, f"{BOT[1]}#{BOT_DISCRIMINATOR}") == [BOT[0]]


def test_matching_ignores_case(api_roster):
    assert ignored_tracks(api_roster, BOT[1].upper()) == [BOT[0]]


def test_a_dotted_name_matches_craigs_sanitised_filename():
    """Craig writes `a.name` as `2-a_name.flac`; a user types the name they can see."""
    roster = build_roster(tracks=[TrackFile(track=2, path=Path("2-dana_smith.flac"), username="dana_smith")])

    assert ignored_tracks(roster, "dana.smith") == [2]


def test_an_id_is_never_normalised(api_roster):
    """IDs are opaque; a normalisation that altered one would match the wrong account."""
    assert ignored_tracks(api_roster, BOT[2].replace("0", ".", 1)) == []


def test_ignore_bots_excludes_only_the_bot(api_roster):
    decision = resolve_ignored(api_roster, ignore_bots=True)

    assert decision.numbers == [BOT[0]]
    assert decision.tracks[BOT[0]] == "ignored: bot account"


def test_bots_are_kept_when_the_switch_is_off(api_roster):
    assert resolve_ignored(api_roster, ignore_bots=False).numbers == []


def test_info_txt_carries_no_bot_flag(info_roster):
    """A local archive cannot tell a bot apart; only an explicit name or ID works."""
    assert resolve_ignored(info_roster, ignore_bots=True).numbers == []


def test_track_numbers_and_names_combine(api_roster):
    decision = resolve_ignored(api_roster, [BOT[1]], ignore_tracks=[1])

    assert decision.numbers == [1, BOT[0]]


def test_an_unmatched_pattern_is_reported_not_raised(api_roster):
    """A configured list is shared across sessions; an absent participant is normal."""
    decision = resolve_ignored(api_roster, ["nobody-here", BOT[1]])

    assert decision.unmatched == ["nobody-here"]
    assert decision.numbers == [BOT[0]]


def test_every_holder_of_a_shared_name_is_excluded():
    """Two participants can share a username. Excluding one of them silently would
    leave the other in the transcript under the name you thought you had removed."""
    roster = [Participant(track=1, username="twin"), Participant(track=2, username="twin")]

    assert ignored_tracks(roster, "twin") == [1, 2]


def test_the_api_wins_over_the_positional_info_txt_index():
    """``info.txt`` has no track numbers, so its index is a guess; the API knows."""
    info = parse_info_txt(make_info_txt(speakers=[(1, "alice", "200000000000000001")]))
    api = RecordingResponse.model_validate(
        {"recording": {"id": "Tr4nscR1ptX"}, "users": [make_user(7, "alice", "200000000000000001")]}
    )

    roster = build_roster(info, api)

    assert [p.track for p in roster] == [1, 7]
    assert ignored_tracks(roster, "200000000000000001") == [1, 7]


def test_an_empty_pattern_matches_nobody(api_roster):
    """A trailing comma or a blank config line must not exclude the whole recording."""
    assert resolve_ignored(api_roster, ["", "   "]).numbers == []
