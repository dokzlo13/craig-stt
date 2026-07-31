"""Client for a self-hosted Craig (ferret) instance."""

from __future__ import annotations

from .client import CraigClient
from .types import DiscordEntity, Job, JobEnvelope, RecordingInfo, RecordingResponse, RecordingUser
from .url import DirectSource, LocalSource, RecordingSource, Source, parse_source

__all__ = [
    "CraigClient",
    "DirectSource",
    "DiscordEntity",
    "Job",
    "JobEnvelope",
    "LocalSource",
    "RecordingInfo",
    "RecordingResponse",
    "RecordingSource",
    "RecordingUser",
    "Source",
    "parse_source",
]
