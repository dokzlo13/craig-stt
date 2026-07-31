"""Access to decoded PCM tracks.

Tracks are headerless int16 files read through ``numpy.memmap``, so a 3 h session
(about 115 MB per track-hour) never has to be fully resident. Sample index ``n`` is the
same instant on every track — see :mod:`craig_stt.audio.ffmpeg`.

This module owns *storage and raw access* only. Processing is split in two elsewhere:
decode-time ffmpeg filters are already baked into the file
(:mod:`craig_stt.audio.filters`), and read-time transforms are applied here on load via
an attached :class:`~craig_stt.audio.transforms.ReadChain`
(:mod:`craig_stt.audio.transforms`).

The raw accessors matter: level measurement and bleed detection must see the audio as
Craig recorded it, not as the read chain presents it.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from ..logging import get_logger

if TYPE_CHECKING:
    from .transforms import ReadChain

log = get_logger(__name__)

INT16_FULL_SCALE = 32768.0
_ESTIMATE_BUDGET = 4_000_000  # samples used for the level estimate


@dataclass(slots=True)
class PcmTrack:
    """One decoded track on disk, plus the read chain to apply when loading it."""

    track: int
    path: Path
    sample_rate: int
    read_chain: ReadChain | None = None

    @property
    def n_samples(self) -> int:
        return self.path.stat().st_size // 2

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.sample_rate

    @property
    def gain_db(self) -> float:
        """Gain the attached read chain applies, for reporting."""
        return self.read_chain.gain_db if self.read_chain is not None else 0.0

    def _open(self, mode: Literal["r", "r+"] = "r") -> np.memmap:
        return np.memmap(self.path, dtype=np.int16, mode=mode)

    def _to_float(self, raw: np.ndarray) -> np.ndarray:
        return raw.astype(np.float32) / INT16_FULL_SCALE

    # ------------------------------------------------------------- processed reads

    def load_float32(self) -> np.ndarray:
        """Whole track as float32 in [-1, 1] with the read chain applied.

        This is what the STT engine and VAD consume.
        """
        samples = self._to_float(self._open())
        return self.read_chain.apply(samples) if self.read_chain is not None else samples

    # ------------------------------------------------------------------- raw reads

    def _bounds(self, t0: float, t1: float) -> tuple[int, int]:
        start = max(0, int(t0 * self.sample_rate))
        end = min(self.n_samples, math.ceil(t1 * self.sample_rate))
        return start, end

    def slice_raw_float32(self, t0: float, t1: float) -> np.ndarray:
        """A window as recorded, with no read transforms applied."""
        start, end = self._bounds(t0, t1)
        if end <= start:
            return np.zeros(0, dtype=np.float32)
        return self._to_float(self._open()[start:end])

    def rms_dbfs(self, t0: float, t1: float) -> float | None:
        """RMS level of a window as recorded, in dBFS.

        Bleed detection compares tracks against each other, so it needs the original
        relative loudness — which is why gain is never baked into the file.
        """
        window = self.slice_raw_float32(t0, t1)
        if window.size == 0:
            return None
        rms = float(np.sqrt(np.mean(np.square(window, dtype=np.float64))))
        if rms <= 0.0:
            return None
        return 20.0 * math.log10(rms)

    def content_digest(self, *, chunks: int = 24, chunk_bytes: int = 65536) -> str:
        """A cheap identity for the decoded audio.

        Length alone is not enough: a re-cooked export in a different Craig format has
        the same duration but different samples, and a cache keyed on length would
        happily reuse a transcript of the old audio. Sampling chunks spread across the
        file catches any re-encode for about 1 MB of reads instead of hashing 350 MB.
        """
        size = self.path.stat().st_size
        digest = hashlib.blake2b(digest_size=16)
        digest.update(str(size).encode())
        if size:
            step = max(chunk_bytes, size // max(1, chunks))
            with self.path.open("rb") as fh:
                for offset in range(0, size, step):
                    fh.seek(offset)
                    digest.update(fh.read(chunk_bytes))
        return digest.hexdigest()

    def level_dbfs(self, percentile: float) -> float | None:
        """A robust level estimate: the given percentile of ``|sample|``, as recorded.

        Estimated from a strided subsample to bound the cost on a 3 h track.
        """
        data = self._open()
        if data.size == 0:
            return None
        step = max(1, data.size // _ESTIMATE_BUDGET)
        sample = np.abs(data[::step].astype(np.float32))
        reference = float(np.percentile(sample, percentile))
        if reference <= 0.0:
            return None
        return 20.0 * math.log10(reference / INT16_FULL_SCALE)
