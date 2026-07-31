"""Archive handling: info.txt parsing, track discovery, extraction freshness.

``info.txt`` is Craig's own text format with no schema and no version, so parsing it is
guesswork that upstream can invalidate silently. Extraction freshness matters because
skipping it for a re-cooked export is how a stale transcript gets produced.
"""

from __future__ import annotations

import zipfile

import pytest

from craig_stt.archive import (
    SOURCE_MARKER,
    discover_tracks,
    extract_archive,
    parse_info_txt,
    peek_recording_id,
)
from craig_stt.errors import ArchiveError
from tests.conftest import RECORDING_ID, make_info_txt

# ---------------------------------------------------------------- info.txt parsing


def test_parses_the_header_block():
    info = parse_info_txt(make_info_txt())

    assert info.recording_id == RECORDING_ID
    assert info.guild == "Example Guild"
    assert info.guild_id == "100000000000000001"
    assert info.channel == "example-voice"
    assert info.channel_id == "100000000000000002"
    assert info.requester == "requester"  # the legacy #0 discriminator is dropped
    assert info.requester_id == "100000000000000003"
    assert info.start_time is not None
    assert info.start_time.year == 2020


def test_parses_the_track_roster_in_order():
    info = parse_info_txt(make_info_txt())

    assert info.tracks == [
        ("alice", "200000000000000001"),
        ("bob", "200000000000000002"),
        ("carol", "200000000000000003"),
    ]


@pytest.mark.parametrize(
    ("stamp", "expected"),
    [
        ("00:00:00.00", 0.0),
        ("00:03:04.24", 184.24),
        ("01:02:03", 3723.0),
        ("02:00:00.50", 7200.5),
    ],
)
def test_note_timestamps_become_seconds(stamp, expected):
    """Notes are the cheapest scene-boundary signal, so their offsets must be exact."""
    info = parse_info_txt(make_info_txt(notes=[(stamp, "marker")]))

    assert info.notes[0].t == pytest.approx(expected)
    assert info.notes[0].text == "marker"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("alice#0 (200000000000000001)", "alice"),
        ("alice#1234 (200000000000000001)", "alice"),
        ("alice (200000000000000001)", "alice"),
        ("alice#0", "alice"),
        ("some#name#0 (200000000000000001)", "some#name"),
    ],
)
def test_the_legacy_discriminator_is_dropped_from_names(raw, expected):
    """info.txt keeps Discord's old `#0` suffix; the API does not.

    Without stripping it, a run from a local archive labels speakers `alice#0` while the
    same recording fetched through the API labels them `alice`.
    """
    info = parse_info_txt(make_info_txt().replace("\talice#0 (200000000000000001)", f"\t{raw}"))

    assert info.tracks[0][0] == expected


def test_unparseable_pieces_are_skipped_not_fatal():
    """A malformed line upstream must not abort a run; the rest still parses."""
    text = make_info_txt(notes=[("not-a-timestamp", "bad")])
    text = text.replace("Start time:\t2020-01-02T03:04:05.000Z", "Start time:\tnonsense")
    text += "SomeNewHeader:\tvalue we do not know\n"

    info = parse_info_txt(text)

    assert info.notes == []
    assert info.start_time is None
    assert info.guild == "Example Guild"


def test_entity_without_an_id_keeps_the_raw_name():
    info = parse_info_txt(make_info_txt().replace(" (100000000000000001)", ""))

    assert info.guild == "Example Guild"
    assert info.guild_id is None


def test_empty_info_txt_parses_to_empty():
    info = parse_info_txt("")

    assert info.recording_id is None
    assert info.tracks == []
    assert info.notes == []


# -------------------------------------------------------------- track discovery


def test_discovers_tracks_by_leading_number(tmp_path):
    for name in ("1-alice.flac", "2-bob.flac", "10-late.flac", "info.txt", "raw.dat"):
        (tmp_path / name).write_bytes(b"")

    tracks = discover_tracks(tmp_path)

    assert [t.track for t in tracks] == [1, 2, 10]  # numeric, not lexicographic
    assert tracks[0].username == "alice"


def test_discovers_tracks_without_a_nickname(tmp_path):
    """Craig omits the `-user` suffix for unknown users."""
    (tmp_path / "1.flac").write_bytes(b"")
    (tmp_path / "info.txt").write_bytes(b"")

    tracks = discover_tracks(tmp_path)

    assert tracks[0].track == 1
    assert tracks[0].username is None


@pytest.mark.parametrize("suffix", [".flac", ".oga", ".ogg", ".opus", ".aac", ".mp3", ".wav"])
def test_every_ferret_export_format_is_discovered(tmp_path, suffix):
    """The export format is configurable, so discovery must cover the whole allow-list."""
    (tmp_path / f"1-alice{suffix}").write_bytes(b"")

    assert discover_tracks(tmp_path)[0].track == 1


def test_non_track_files_are_ignored(tmp_path):
    for name in ("info.txt", "raw.dat", "RunMe.bat", "notes.md"):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "1-alice.flac").write_bytes(b"")

    assert len(discover_tracks(tmp_path)) == 1


def test_missing_audio_is_an_error(tmp_path):
    (tmp_path / "info.txt").write_bytes(b"")

    with pytest.raises(ArchiveError, match="no per-track audio"):
        discover_tracks(tmp_path)


def test_finds_audio_nested_one_level(tmp_path):
    """aupzip/sesxzip containers put audio in a `<id>_data` subdirectory."""
    nested = tmp_path / f"{RECORDING_ID}_data"
    nested.mkdir()
    (nested / "1-alice.flac").write_bytes(b"")

    assert discover_tracks(tmp_path)[0].track == 1


# ------------------------------------------------------------------- extraction


def test_extracts_and_records_its_source(make_archive, tmp_path):
    dest = tmp_path / "extracted"

    extract_archive(make_archive(), dest)

    assert (dest / "info.txt").is_file()
    assert (dest / "1-alice.flac").is_file()
    assert (dest / SOURCE_MARKER).is_file()


def test_extraction_is_skipped_for_the_same_archive(make_archive, tmp_path):
    archive, dest = make_archive(), tmp_path / "extracted"
    extract_archive(archive, dest)
    marker_mtime = (dest / SOURCE_MARKER).stat().st_mtime_ns

    extract_archive(archive, dest)

    assert (dest / SOURCE_MARKER).stat().st_mtime_ns == marker_mtime


def test_extraction_is_redone_when_the_archive_changes(make_archive, tmp_path):
    """A re-cooked (longer) export must not be skipped just because info.txt exists.

    This is the failure that silently produced a stale transcript for a live recording.
    """
    dest = tmp_path / "extracted"
    first = make_archive("first.zip", notes=[("00:00:01", "first")], track_bytes=100)
    second = make_archive("second.zip", notes=[("00:00:01", "second")], track_bytes=5000)

    extract_archive(first, dest)
    assert "first" in (dest / "info.txt").read_text()

    extract_archive(second, dest)
    assert "second" in (dest / "info.txt").read_text()
    assert (dest / "1-alice.flac").stat().st_size == 5000


def test_force_re_extracts(make_archive, tmp_path):
    archive, dest = make_archive(), tmp_path / "extracted"
    extract_archive(archive, dest)
    (dest / "1-alice.flac").unlink()

    extract_archive(archive, dest, force=True)

    assert (dest / "1-alice.flac").is_file()


def test_path_traversal_members_are_refused(make_archive, tmp_path):
    """Archive paths are attacker-influenced input; never write outside the target."""
    archive = make_archive(extra={"../escaped.txt": b"nope"})
    dest = tmp_path / "extracted"

    extract_archive(archive, dest)

    assert not (tmp_path / "escaped.txt").exists()
    assert (dest / "info.txt").is_file()


def test_corrupt_archive_is_reported(tmp_path):
    archive = tmp_path / "broken.zip"
    archive.write_bytes(b"not a zip at all")

    with pytest.raises(ArchiveError, match="corrupt archive"):
        extract_archive(archive, tmp_path / "extracted")


def test_missing_archive_is_reported(tmp_path):
    with pytest.raises(ArchiveError, match="archive not found"):
        extract_archive(tmp_path / "absent.zip", tmp_path / "extracted")


# ------------------------------------------------------------- recording id peek


def test_peek_reads_the_recording_id_without_extracting(make_archive):
    """Ferret names artifacts after the job, so the id has to come from inside."""
    assert peek_recording_id(make_archive("job1234.flac.zip")) == RECORDING_ID


def test_peek_finds_a_nested_info_txt(tmp_path):
    archive = tmp_path / "nested.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(f"{RECORDING_ID}_data/info.txt", make_info_txt())

    assert peek_recording_id(archive) == RECORDING_ID


@pytest.mark.parametrize("content", [b"not a zip", b""])
def test_peek_returns_none_rather_than_raising(tmp_path, content):
    """Falling back to the filename is fine; crashing during acquisition is not."""
    archive = tmp_path / "bad.zip"
    archive.write_bytes(content)

    assert peek_recording_id(archive) is None


def test_peek_returns_none_without_an_info_txt(tmp_path):
    archive = tmp_path / "noinfo.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("1-alice.flac", b"")

    assert peek_recording_id(archive) is None
