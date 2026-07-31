"""Read-time transforms.

The non-destructive half of audio processing (see :mod:`craig_stt.audio.filters` for
the other). A transform is fitted once per track — usually by measuring it — and then
applied to float32 samples every time they are loaded. It never touches the PCM file.

That distinction is not cosmetic. Gain used to be written into the cached PCM, which
broke two things at once: a second run measured an already-normalised track and
recorded a gain of 0, and microphone-bleed detection lost the recorded relative
loudness it needs to compare tracks. Keeping the file pristine fixes both, and lets
normalisation be re-tuned without re-decoding.

Adding a transform means implementing :class:`ReadTransform` and registering a factory
in :data:`READ_TRANSFORMS`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from ..logging import get_logger

if TYPE_CHECKING:
    from ..config import AudioSettings
    from .pcm import PcmTrack

log = get_logger(__name__)


@runtime_checkable
class ReadTransform(Protocol):
    """Applied to float32 samples in [-1, 1] on every load."""

    name: str

    def apply(self, samples: np.ndarray) -> np.ndarray:
        """Transform in place where possible and return the result."""
        ...

    def describe(self) -> dict[str, Any]:
        """Provenance for ``meta.json``."""
        ...


@dataclass(slots=True)
class Gain:
    """A fixed gain, chosen by measuring the track.

    Quiet participants are the practical problem: a track sitting 30 dB down still
    contains speech but under-triggers VAD, and a track that is silent throughout is
    common enough to be worth handling explicitly.
    """

    gain_db: float = 0.0
    measured_dbfs: float | None = None
    name: str = "gain"

    def apply(self, samples: np.ndarray) -> np.ndarray:
        if abs(self.gain_db) < 0.01:
            return samples
        samples *= 10.0 ** (self.gain_db / 20.0)
        np.clip(samples, -1.0, 1.0, out=samples)
        return samples

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "gain_db": round(self.gain_db, 2),
            "measured_dbfs": round(self.measured_dbfs, 2) if self.measured_dbfs is not None else None,
        }


@dataclass(slots=True)
class ReadChain:
    """An ordered set of read transforms."""

    transforms: list[ReadTransform]

    def apply(self, samples: np.ndarray) -> np.ndarray:
        for transform in self.transforms:
            samples = transform.apply(samples)
        return samples

    def describe(self) -> list[dict[str, Any]]:
        return [t.describe() for t in self.transforms]

    def get(self, name: str) -> ReadTransform | None:
        return next((t for t in self.transforms if t.name == name), None)

    @property
    def gain_db(self) -> float:
        """Convenience for reporting: the gain this chain applies, if any."""
        transform = self.get("gain")
        return transform.gain_db if isinstance(transform, Gain) else 0.0


def fit_gain(
    track: PcmTrack,
    *,
    mode: str,
    target_dbfs: float,
    percentile: float,
    max_gain_db: float,
) -> Gain:
    """Measure a track and decide its read-time gain.

    Percentile rather than peak, so one cough or door slam does not define the level.
    """
    if mode == "none":
        return Gain()

    level = track.level_dbfs(percentile)
    if level is None:
        log.debug("track is silent, no gain applied", track=track.track)
        return Gain()

    gain_db = min(target_dbfs - level, max_gain_db)
    if abs(gain_db) < 0.5:
        gain_db = 0.0
    else:
        log.debug("track gain", track=track.track, level_dbfs=round(level, 1), gain_db=round(gain_db, 1))
    return Gain(gain_db=gain_db, measured_dbfs=level)


#: Factories, keyed by transform name. Each takes (track, AudioSettings).
READ_TRANSFORMS: dict[str, Any] = {
    "gain": lambda track, settings: fit_gain(
        track,
        mode=settings.normalize,
        target_dbfs=settings.normalize_target_dbfs,
        percentile=settings.normalize_percentile,
        max_gain_db=settings.normalize_max_gain_db,
    ),
}


def fit_read_chain(track: PcmTrack, settings: AudioSettings) -> ReadChain:
    """Build the read chain for one track by fitting each configured transform."""
    transforms: list[ReadTransform] = []
    for name in settings.read_transforms:
        factory = READ_TRANSFORMS.get(name)
        if factory is None:
            from ..errors import ConfigError

            raise ConfigError(f"unknown read transform: {name} (available: {', '.join(sorted(READ_TRANSFORMS))})")
        transforms.append(factory(track, settings))
    return ReadChain(transforms=transforms)


def describe_read_transforms() -> list[tuple[str, str]]:
    return [
        (
            "gain",
            "Fixed per-track gain from a high-percentile level measurement; lifts quiet participants into VAD range",
        ),
    ]
