"""Local audio preparation.

Two distinct processing subsystems, applied at different stages:

* :mod:`craig_stt.audio.filters` — decode-time ffmpeg filters, baked into the cached
  PCM. Destructive; changing them invalidates the cache.
* :mod:`craig_stt.audio.transforms` — read-time transforms fitted per track and applied
  on load. Non-destructive; re-tunable without re-decoding, and they leave the recorded
  level intact for cross-track comparison.
"""

from __future__ import annotations

from .ffmpeg import decode_to_pcm, ffmpeg_version, probe_duration
from .filters import DECODE_FILTERS, DecodeFilter, build_filter_expression, describe_decode_filters
from .pcm import PcmTrack
from .transforms import READ_TRANSFORMS, Gain, ReadChain, ReadTransform, describe_read_transforms, fit_read_chain
from .vad import detect_speech, preload_vad, total_speech_s

__all__ = [
    "DECODE_FILTERS",
    "READ_TRANSFORMS",
    "DecodeFilter",
    "Gain",
    "PcmTrack",
    "ReadChain",
    "ReadTransform",
    "build_filter_expression",
    "decode_to_pcm",
    "describe_decode_filters",
    "describe_read_transforms",
    "detect_speech",
    "ffmpeg_version",
    "fit_read_chain",
    "preload_vad",
    "probe_duration",
    "total_speech_s",
]
