"""Engine interface.

A second backend (a language-specialised model, say) only has to satisfy
:class:`SttEngine`; the pipeline knows nothing else about transcription.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True, slots=True)
class EngineWord:
    t0: float
    t1: float
    word: str
    probability: float | None = None


@dataclass(frozen=True, slots=True)
class EngineSegment:
    """One transcribed segment with timestamps relative to the audio it was given."""

    t0: float
    t1: float
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None
    temperature: float | None = None
    words: list[EngineWord] | None = None


@dataclass(frozen=True, slots=True)
class EngineInfo:
    language: str | None = None
    language_probability: float | None = None
    duration_s: float | None = None
    duration_after_vad_s: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class SttEngine(Protocol):
    """Transcribes 16 kHz mono float32 audio."""

    name: str

    def transcribe(
        self,
        samples: np.ndarray,
        *,
        vad_options: dict[str, Any] | None = None,
        clip_timestamps: list[dict[str, float]] | None = None,
    ) -> tuple[list[EngineSegment], EngineInfo]:
        """Transcribe a whole track. Timestamps are relative to ``samples[0]``.

        Supply either ``vad_options`` (let the engine find the speech) or
        ``clip_timestamps`` (explicit windows, in seconds).
        """
        ...

    def describe(self) -> dict[str, Any]:
        """Provenance fields for ``meta.json``."""
        ...

    def close(self) -> None: ...
