"""Craig archive handling: extraction, ``info.txt`` parsing, track discovery.

A ``container=zip`` export holds one audio file per track named ``<NN>-<user>.<ext>``
(the ``-<user>`` part is omitted for unknown users), plus ``info.txt`` and ``raw.dat``.
``NN`` is the 1-based Craig track number and matches ``RecordingUser.track``.
"""

from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath

from craig_stt_dataset.models import Note
from pydantic import BaseModel, Field

from .errors import ArchiveError
from .logging import get_logger

log = get_logger(__name__)

AUDIO_SUFFIXES = frozenset({".flac", ".oga", ".ogg", ".opus", ".aac", ".mp3", ".wav"})
_TRACK_FILE = re.compile(r"^(?P<num>\d{1,3})(?:-(?P<name>.*))?$")
_NOTE_LINE = re.compile(r"^(?P<h>\d+):(?P<m>\d{2}):(?P<s>\d{2}(?:\.\d+)?):\s*(?P<text>.*)$")
_ENTITY = re.compile(r"^(?P<name>.*?)\s*\((?P<id>\d{5,})\)$")
_DISCRIMINATOR = re.compile(r"#\d{1,4}$")


@dataclass(frozen=True, slots=True)
class TrackFile:
    """One per-user audio file inside an extracted export."""

    track: int
    path: Path
    username: str | None = None


class InfoTxt(BaseModel):
    """Parsed ``info.txt``.

    This is the only metadata source available when working from a local archive with
    no API access, so it carries the same fields the API would provide.
    """

    recording_id: str | None = None
    guild: str | None = None
    guild_id: str | None = None
    channel: str | None = None
    channel_id: str | None = None
    requester: str | None = None
    requester_id: str | None = None
    start_time: datetime | None = None
    tracks: list[tuple[str, str | None]] = Field(default_factory=list, description="(username, user_id) in track order")
    notes: list[Note] = Field(default_factory=list)


#: Records which archive produced an extracted directory. Presence of `info.txt` alone
#: is not enough: a re-cooked (e.g. longer) export must not be skipped.
SOURCE_MARKER = ".craig-stt-source.json"


def _marker_value(archive: Path) -> str:
    stat = archive.stat()
    return json.dumps({"archive": archive.name, "size": stat.st_size}, sort_keys=True)


def extract_archive(archive: Path, dest: Path, *, force: bool = False) -> Path:
    """Extract a Craig zip into ``dest``, skipping only if *this* archive produced it."""
    if not archive.is_file():
        raise ArchiveError(f"archive not found: {archive}")

    marker_path = dest / SOURCE_MARKER
    expected = _marker_value(archive)
    if not force and (dest / "info.txt").is_file():
        current = marker_path.read_text(encoding="utf-8").strip() if marker_path.is_file() else None
        if current == expected:
            log.info("archive already extracted", dest=str(dest))
            return dest
        log.info("re-extracting: extracted content came from a different archive", dest=str(dest))

    dest.mkdir(parents=True, exist_ok=True)
    # Extracting over the previous export would leave its extra tracks behind, and
    # discover_tracks globs the directory — a re-cook with fewer tracks (ignore_tracks, or
    # a participant who left) would otherwise transcribe orphans from the old capture.
    for stale in dest.iterdir():
        if stale.is_file() and (stale.suffix.lower() in AUDIO_SUFFIXES or stale.name in ("info.txt", "raw.dat")):
            stale.unlink()

    try:
        with zipfile.ZipFile(archive) as zf:
            for member in zf.infolist():
                name = Path(member.filename)
                if member.is_dir() or name.is_absolute() or ".." in name.parts:
                    continue  # never trust archive paths
                zf.extract(member, dest)
    except zipfile.BadZipFile as exc:
        raise ArchiveError(f"corrupt archive {archive}: {exc}") from exc

    marker_path.write_text(expected, encoding="utf-8")
    log.info("archive extracted", dest=str(dest))
    return dest


def peek_recording_id(archive: Path) -> str | None:
    """Read the recording ID from ``info.txt`` inside the zip, without extracting.

    Ferret names its artifacts after the *job* (``<jobId>.flac.zip``), not the
    recording, so the filename cannot be trusted to place the work directory. Reading
    one small member is far cheaper than extracting and then discovering the mismatch.
    """
    try:
        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                if PurePosixPath(name).name != "info.txt":
                    continue
                first = zf.read(name).decode("utf-8", errors="replace").splitlines()[:1]
                if first and first[0].startswith("Recording "):
                    return first[0].removeprefix("Recording ").strip() or None
    except (zipfile.BadZipFile, OSError, KeyError, IndexError) as exc:
        log.debug("could not read the recording id from the archive", archive=archive.name, error=str(exc))
    return None


def discover_tracks(directory: Path) -> list[TrackFile]:
    """Find per-track audio files, ordered by track number."""
    found = _scan(directory)
    if not found:
        # aupzip/sesxzip nest audio in a `<id>_data` directory.
        for child in sorted(p for p in directory.iterdir() if p.is_dir()):
            found = _scan(child)
            if found:
                break
    if not found:
        raise ArchiveError(f"no per-track audio found in {directory}")
    return sorted(found, key=lambda t: t.track)


def _scan(directory: Path) -> list[TrackFile]:
    tracks: list[TrackFile] = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in AUDIO_SUFFIXES:
            continue
        match = _TRACK_FILE.match(path.stem)
        if not match:
            continue
        name = match.group("name")
        tracks.append(TrackFile(track=int(match.group("num")), path=path, username=name or None))
    return tracks


def parse_info_txt(text: str) -> InfoTxt:
    """Parse Craig's ``info.txt``.

    Format (tab-separated key/value header, then indented ``Tracks:``/``Notes:``
    sections). Unknown keys are ignored so a Craig change cannot break a run.
    """
    info = InfoTxt()
    section: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            continue

        indented = raw_line[:1] in ("\t", " ")
        if not indented:
            section = None
            if line.startswith("Recording "):
                info.recording_id = line.removeprefix("Recording ").strip() or None
                continue
            if line.rstrip(":") in ("Tracks", "Notes"):
                section = line.rstrip(":").lower()
                continue
            key, _, value = line.partition(":")
            _apply_header(info, key.strip().lower(), value.strip())
            continue

        entry = line.strip()
        if section == "tracks":
            name, user_id = _split_entity(entry)
            info.tracks.append((name, user_id))
        elif section == "notes":
            if note := _parse_note(entry):
                info.notes.append(note)

    return info


def _apply_header(info: InfoTxt, key: str, value: str) -> None:
    if not value:
        return
    if key == "guild":
        info.guild, info.guild_id = _split_entity(value)
    elif key == "channel":
        info.channel, info.channel_id = _split_entity(value)
    elif key == "requester":
        info.requester, info.requester_id = _split_entity(value)
    elif key in ("start time", "starttime"):
        info.start_time = _parse_timestamp(value)


def _split_entity(value: str) -> tuple[str, str | None]:
    """``"Name#0 (123456789)"`` -> ``("Name", "123456789")``.

    Craig writes the legacy Discord discriminator into ``info.txt``. It is always ``0``
    for migrated accounts and is not part of the display name, so it is dropped to match
    what the API returns — otherwise a local-archive run labels speakers ``name#0``.
    """
    name, identifier = value, None
    if match := _ENTITY.match(value):
        name, identifier = match.group("name").strip(), match.group("id")
    return _DISCRIMINATOR.sub("", name), identifier


def _parse_timestamp(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        log.warning("unparseable start time in info.txt", value=value)
        return None


def _parse_note(entry: str) -> Note | None:
    """``"00:03:04.24: test1"`` -> ``Note(t=184.24, text="test1")``."""
    match = _NOTE_LINE.match(entry)
    if not match:
        log.warning("unparseable note in info.txt", entry=entry)
        return None
    seconds = int(match.group("h")) * 3600 + int(match.group("m")) * 60 + float(match.group("s"))
    return Note(t=seconds, text=match.group("text").strip())
