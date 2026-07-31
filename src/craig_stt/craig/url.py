"""Source resolution.

Three accepted inputs, in decreasing convenience:

* ``https://host/rec/<id>?key=<key>`` — the share link; everything is derived from it
* ``https://host/dl/<file>.zip`` — a pre-cooked artifact, skips job orchestration
* a local ``.zip`` or an already-extracted directory — re-runs never re-download
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import ParseResult, parse_qs, urlparse

from ..errors import SourceError

RECORDING_ID = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_REC_PATH = re.compile(r"^/rec/(?P<id>[A-Za-z0-9_-]{1,32})/?$")
_DL_PATH = re.compile(r"^/dl/(?P<file>[\w-]+(?:\.[A-Za-z0-9]+)+)$")


@dataclass(frozen=True, slots=True)
class RecordingSource:
    """A share link: the recording can be inspected and cooked on demand."""

    base_url: str
    recording_id: str
    key: str | None = None


@dataclass(frozen=True, slots=True)
class DirectSource:
    """A ready artifact under ``/dl``; no API interaction is needed to fetch it."""

    base_url: str
    filename: str
    recording_id: str | None = None


@dataclass(frozen=True, slots=True)
class LocalSource:
    """An already-downloaded archive or extracted directory."""

    path: Path
    recording_id: str | None = None


Source = RecordingSource | DirectSource | LocalSource


def parse_source(raw: str, *, default_base_url: str | None = None, default_key: str | None = None) -> Source:
    """Classify a CLI source argument.

    A bare recording ID is accepted when a base URL is configured, so
    ``craig-stt transcribe <recording-id> --key ...`` works.
    """
    value = raw.strip()
    if not value:
        raise SourceError("empty source")

    parsed = urlparse(value)
    if parsed.scheme in ("http", "https"):
        return _parse_url(parsed, default_key=default_key)

    path = Path(value).expanduser()
    if path.exists():
        if path.is_dir() or path.suffix.lower() == ".zip":
            return LocalSource(path=path)
        raise SourceError(f"unsupported local source (expected a .zip or a directory): {path}")

    if RECORDING_ID.match(value):
        if not default_base_url:
            raise SourceError(
                f"'{value}' looks like a recording ID but no Craig base URL is configured "
                "(set craig.base_url or CRAIG_STT_CRAIG__BASE_URL)"
            )
        return RecordingSource(base_url=default_base_url.rstrip("/"), recording_id=value, key=default_key)

    raise SourceError(f"cannot interpret source: {raw!r}")


def _parse_url(parsed: ParseResult, *, default_key: str | None) -> Source:
    base_url = f"{parsed.scheme}://{parsed.netloc}"
    query_key = parse_qs(parsed.query).get("key", [None])[0]
    key = query_key or default_key

    if match := _REC_PATH.match(parsed.path):
        return RecordingSource(base_url=base_url, recording_id=match.group("id"), key=key)

    if match := _DL_PATH.match(parsed.path):
        return DirectSource(base_url=base_url, filename=match.group("file"))

    raise SourceError(f"unrecognised Craig URL path: {parsed.path!r} (expected /rec/<id> or /dl/<file>)")


def redact(url: str) -> str:
    """Strip the recording key from a URL for logging."""
    return re.sub(r"([?&](?:key|delete)=)[^&]*", r"\1***", url)
