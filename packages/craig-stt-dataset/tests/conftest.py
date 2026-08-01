"""Synthetic fixtures for the dataset package.

Everything here is invented. No recording IDs, keys, hostnames, guild or channel
names, Discord IDs or nicknames from a real instance appear in this suite.

This package ships standalone from a git subdirectory, so it carries its own
fixtures rather than reaching into the application's ``tests/conftest.py``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import pytest
from synthetic import JOB_ID, RECORDING_ID, SPEAKERS, make_segment


@pytest.fixture
def minimal_meta_dict() -> dict[str, Any]:
    """A ``meta.json`` body with every required field and nothing else."""
    return {
        "schema_version": 1,
        "recording": {
            "id": RECORDING_ID,
            "start_time": "2020-01-02T03:04:05Z",
            "duration_s": 240.0,
            "live_at_capture": False,
            "notes": [],
        },
        "tracks": [
            {
                "track": track,
                "filename": f"{track}-{nickname}.flac",
                "user_id": user_id,
                "username": nickname,
                "speech_s": 10.0,
                "speech_ratio": 0.25,
                "segments": 1,
                "skipped": False,
            }
            for track, nickname, user_id in SPEAKERS
        ],
        "counts": {
            "tracks": 2,
            "tracks_transcribed": 2,
            "segments": 2,
            "words": 4,
            "speech_s": 20.0,
            "audio_s": 480.0,
        },
        "provenance": {
            "craig_stt_version": "0.0.0",
            "python_version": "3.13.0",
            "sample_rate": 16000,
            "engine": "faster-whisper",
            "model": "test-model",
            "device": "cpu",
            "compute_type": "float16",
            "language": "xx",
        },
    }


@pytest.fixture
def make_dataset(tmp_path: Path, minimal_meta_dict: dict[str, Any]) -> Callable[..., Path]:
    """Write a dataset directory the way the pipeline would, manifest last.

    Returns the directory. Callers that want a pre-manifest dataset (the shape every
    recording made before manifests existed still has on disk) pass
    ``manifest=False``.
    """

    def build(
        segments: list[dict[str, Any]] | None = None,
        *,
        meta: dict[str, Any] | None = None,
        speech: list[dict[str, Any]] | None = None,
        manifest: bool = True,
        status: Literal["complete", "partial"] = "complete",
        with_pcm: bool = False,
        with_archive: bool = False,
        name: str = "dataset",
    ) -> Path:
        from craig_stt_dataset.manifest import build_manifest, write_manifest

        root = tmp_path / name
        root.mkdir(parents=True, exist_ok=True)

        records = (
            segments
            if segments is not None
            else [make_segment(0, 1.0, 2.0, 1, "one"), make_segment(1, 3.0, 4.0, 2, "two")]
        )
        body = meta if meta is not None else minimal_meta_dict
        (root / "meta.json").write_text(json.dumps(body), encoding="utf-8")
        (root / "segments.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        if speech is not None:
            (root / "speech.jsonl").write_text(
                "".join(json.dumps(region) + "\n" for region in speech), encoding="utf-8"
            )

        archive: Path | None = None
        if with_archive:
            (root / "source").mkdir(exist_ok=True)
            archive = root / "source" / f"{JOB_ID}.flac.zip"
            archive.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
            (root / "source" / "extracted").mkdir(exist_ok=True)
            (root / "source" / "extracted" / "1-alice.flac").write_bytes(b"\x00" * 32)
        if with_pcm:
            (root / "pcm").mkdir(exist_ok=True)
            (root / "pcm" / "01.s16").write_bytes(b"\x00" * 64)

        if manifest:
            write_manifest(
                root,
                build_manifest(
                    root,
                    recording_id=RECORDING_ID,
                    produced_by={"tool": "craig-stt", "version": "0.0.0"},
                    status=status,
                    archive=archive,
                ),
            )
        return root

    return build
