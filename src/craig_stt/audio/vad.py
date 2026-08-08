"""Voice activity detection.

Uses the Silero model bundled with faster-whisper (no download, no extra dependency).

This pass exists for three things the engine's internal VAD cannot give us:

* per-track speech statistics
* skipping silent tracks outright — participants who join without speaking still get a
  track, and transcribing it is pure waste
* cross-track energy comparison for microphone-bleed detection

Transcription itself uses the engine's own VAD, which packs speech regions into full
30 s encoder windows. Handing our regions over as ``clip_timestamps`` would instead
make every short region its own 30 s window and waste most of the GPU work.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..logging import get_logger

log = get_logger(__name__)

SUPPORTED_SAMPLE_RATE = 16000


def preload_vad() -> None:
    """Import the VAD stack before a live progress display opens.

    onnxruntime writes a device-discovery warning straight to stderr while it is being
    imported — under WSL there is no ``/sys/class/drm/card0`` to read. It cannot be
    silenced: the message is emitted before any logger severity is readable, and none
    of ORT's environment variables reach it. Pulling the import forward is all that is
    left, and it keeps the line above the progress bar rather than through it — the
    same reason every other writer goes through :mod:`craig_stt.console`.
    """
    import faster_whisper.vad  # noqa: F401


def detect_speech(samples: np.ndarray, *, sample_rate: int, options: dict[str, Any]) -> list[tuple[float, float]]:
    """Return speech regions as ``(start_s, end_s)`` pairs.

    Imported lazily: :func:`craig_stt.paths.pin_library_caches` must run before
    faster-whisper pulls in ``huggingface_hub``.
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    if sample_rate != SUPPORTED_SAMPLE_RATE:
        raise ValueError(f"Silero VAD expects {SUPPORTED_SAMPLE_RATE} Hz, got {sample_rate}")
    if samples.size == 0:
        return []

    vad_options = VadOptions(**options)
    chunks = get_speech_timestamps(samples, vad_options, sampling_rate=sample_rate)
    return [(chunk["start"] / sample_rate, chunk["end"] / sample_rate) for chunk in chunks]


def total_speech_s(regions: list[tuple[float, float]]) -> float:
    return sum(end - start for start, end in regions)
