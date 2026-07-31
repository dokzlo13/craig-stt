"""Cache and work directory layout.

Every large download (model weights, tokenizers) is pinned under one cache root so
nothing lands in a per-library default location. ``pin_library_caches`` must run
*before* ``faster_whisper``/``huggingface_hub`` are imported, because those read
their cache environment variables at import time — hence the lazy imports in
:mod:`craig_stt.stt`.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_CACHE_DIR = Path("~/.cache/craig-stt")
DEFAULT_WORK_DIR = Path("./data")


def expand(path: Path | str) -> Path:
    return Path(path).expanduser()


def model_dir(cache_dir: Path) -> Path:
    """Where CTranslate2 Whisper checkpoints are stored."""
    return cache_dir / "models"


def hf_dir(cache_dir: Path) -> Path:
    return cache_dir / "huggingface"


def pin_library_caches(cache_dir: Path) -> None:
    """Point third-party caches inside our cache root.

    Uses ``setdefault`` so an operator who deliberately exported ``HF_HOME`` keeps
    control.
    """
    cache_dir = expand(cache_dir)
    os.environ.setdefault("HF_HOME", str(hf_dir(cache_dir)))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hf_dir(cache_dir) / "hub"))
    # ORT writes nothing by default, but its telemetry/profiling paths honour TMPDIR.
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")


class WorkLayout:
    """Filesystem layout for one recording's intermediates and outputs."""

    def __init__(self, work_dir: Path, recording_id: str, output_dir: Path | None = None) -> None:
        self.root = expand(work_dir) / recording_id
        self.output = expand(output_dir) if output_dir is not None else self.root

    @property
    def source(self) -> Path:
        return self.root / "source"

    @property
    def extracted(self) -> Path:
        return self.source / "extracted"

    @property
    def pcm(self) -> Path:
        return self.root / "pcm"

    @property
    def acquisition_file(self) -> Path:
        """What the last acquisition fetched; guards the skip-if-done chain."""
        return self.source / "acquisition.json"

    @property
    def stt(self) -> Path:
        """Per-track transcription cache, so a long run is resumable."""
        return self.root / "stt"

    @property
    def meta_file(self) -> Path:
        return self.output / "meta.json"

    @property
    def segments_file(self) -> Path:
        return self.output / "segments.jsonl"

    @property
    def speech_file(self) -> Path:
        return self.output / "speech.jsonl"

    def pcm_file(self, track: int) -> Path:
        return self.pcm / f"{track:02d}.s16"

    def stt_file(self, track: int) -> Path:
        return self.stt / f"{track:02d}.json"

    def ensure(self) -> None:
        for d in (self.root, self.source, self.extracted, self.pcm, self.stt, self.output):
            d.mkdir(parents=True, exist_ok=True)


def dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
