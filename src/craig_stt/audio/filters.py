"""Decode-time filters.

One of the two audio processing subsystems, and the *destructive* one:

* **decode filters** (here) compose into a single ffmpeg ``-af`` expression applied
  while a track is decoded to PCM. They are baked into the cached PCM file, so
  changing them invalidates the cache and requires ``--force``. Cheap — no extra pass
  over the audio — but not reversible.
* **read transforms** (:mod:`craig_stt.audio.transforms`) run on samples as they are
  loaded. They cost a little CPU per read but are pure metadata on disk, so they can
  be re-tuned without re-decoding and the recorded level stays available for
  cross-track comparison.

Anything that must not perturb measured levels belongs in the read stage. Anything
that is a fixed property of "how this audio should be decoded" belongs here.

The default chain is deliberately almost empty. Whisper is trained on noisy audio and
aggressive denoising measurably *lowers* accuracy on conversational speech, so
anything beyond removing sub-speech rumble is opt-in and meant to be A/B tested on a
real session first.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..errors import ConfigError


@dataclass(frozen=True, slots=True)
class DecodeFilter:
    """An ffmpeg filter fragment applied during decode."""

    name: str
    expression: str
    description: str
    recommended: bool = False


DECODE_FILTERS: dict[str, DecodeFilter] = {
    "highpass": DecodeFilter(
        name="highpass",
        expression="highpass=f=80",
        description="Remove rumble, desk thumps and DC offset below the speech band",
        recommended=True,
    ),
    "lowpass": DecodeFilter(
        name="lowpass",
        expression="lowpass=f=7800",
        description="Drop content above the 16 kHz model's usable band",
    ),
    "afftdn": DecodeFilter(
        name="afftdn",
        expression="afftdn=nr=12:nf=-30:tn=1",
        description="Spectral denoise with noise-floor tracking; test before trusting — can remove quiet speech",
    ),
    "dynaudnorm": DecodeFilter(
        name="dynaudnorm",
        expression="dynaudnorm=f=250:g=15",
        description="Dynamic loudness levelling; pumps on sparse speech, prefer the read-time gain transform",
    ),
    "speechnorm": DecodeFilter(
        name="speechnorm",
        expression="speechnorm=e=12.5:r=0.0001:l=1",
        description="Speech-aware levelling, gentler than dynaudnorm",
    ),
    "deesser": DecodeFilter(
        name="deesser",
        expression="deesser=i=0.4",
        description="Tame harsh sibilance from close-mic headsets",
    ),
}


def build_filter_expression(names: list[str]) -> str | None:
    """Compose an ffmpeg ``-af`` expression from filter names, in order.

    Returns ``None`` for an empty chain so the caller can omit ``-af`` entirely.
    """
    if not names:
        return None
    unknown = [n for n in names if n not in DECODE_FILTERS]
    if unknown:
        raise ConfigError(
            f"unknown decode filter(s): {', '.join(unknown)} (available: {', '.join(sorted(DECODE_FILTERS))})"
        )
    return ",".join(DECODE_FILTERS[n].expression for n in names)


def describe_decode_filters() -> list[DecodeFilter]:
    return sorted(DECODE_FILTERS.values(), key=lambda f: (not f.recommended, f.name))
