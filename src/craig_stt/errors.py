"""Exception hierarchy.

Every error the CLI is expected to hit in normal operation has a distinct type so
the top-level handler can print one actionable line instead of a traceback.
"""

from __future__ import annotations


class CraigSttError(Exception):
    """Base class for all expected failures."""


class ConfigError(CraigSttError):
    """Configuration is missing or invalid."""


class SourceError(CraigSttError):
    """The requested source could not be understood or resolved."""


class CraigApiError(CraigSttError):
    """Ferret returned an error response.

    ``code`` carries ferret's ``APIErrorCode`` string (``no_rec``, ``invalid_key``,
    ``kitchen_down``, ``job_exists``, ...) so callers can branch on it.
    """

    def __init__(self, message: str, *, code: str | None = None, status: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status = status

    def __str__(self) -> str:
        base = super().__str__()
        parts = [p for p in (self.code, f"HTTP {self.status}" if self.status else None) if p]
        return f"{base} ({', '.join(parts)})" if parts else base


class RecordingLiveError(CraigSttError):
    """The recording is still being written to."""


class JobFailedError(CraigSttError):
    """A cook job finished in a non-complete state."""


class ArchiveError(CraigSttError):
    """The Craig archive is missing expected content."""


class AudioError(CraigSttError):
    """ffmpeg failed or produced unusable output."""


class EngineError(CraigSttError):
    """The STT engine could not be created or used."""
