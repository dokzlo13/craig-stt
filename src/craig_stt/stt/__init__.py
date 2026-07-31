"""Speech-to-text engines.

Imports are lazy on purpose: ``faster_whisper`` pulls in ``huggingface_hub``, which
reads its cache environment at import time, so :func:`craig_stt.paths.pin_library_caches`
has to run first.
"""

from __future__ import annotations

from .base import EngineInfo, EngineSegment, EngineWord, SttEngine

__all__ = ["EngineInfo", "EngineSegment", "EngineWord", "SttEngine", "create_engine", "prepare_engine"]


def create_engine(settings, cache_dir):
    """Build the configured engine."""
    from ..errors import EngineError
    from .whisper import FasterWhisperEngine

    if settings.engine == "faster-whisper":
        return FasterWhisperEngine(settings, cache_dir)
    raise EngineError(f"unknown stt engine: {settings.engine}")


def prepare_engine(settings, cache_dir):
    """Pre-download whatever the configured engine needs. Returns a description."""
    from ..errors import EngineError
    from .whisper import prepare_whisper

    if settings.engine == "faster-whisper":
        return prepare_whisper(settings, cache_dir)
    raise EngineError(f"unknown stt engine: {settings.engine}")
