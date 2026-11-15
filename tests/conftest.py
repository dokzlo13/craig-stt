"""Shared fixtures and synthetic Craig data.

Everything here is invented. No recording IDs, keys, hostnames, guild names, channel
names, Discord IDs or nicknames from a real instance appear in the test suite.
"""

from __future__ import annotations

import json
import os
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from craig_stt.craig import CraigClient

# --------------------------------------------------------------- synthetic values

HOST = "https://craig.example.com"
RECORDING_ID = "Tr4nscR1ptX"
KEY = "testkey"
JOB_ID = "job00000000000000000000000001"
ARTIFACT = f"{JOB_ID}.flac.zip"

GUILD = "Example Guild"
GUILD_ID = "100000000000000001"
CHANNEL = "example-voice"
CHANNEL_ID = "100000000000000002"
REQUESTER = "requester"
REQUESTER_ID = "100000000000000003"

# (track, nickname, discord id)
SPEAKERS = [
    (1, "alice", "200000000000000001"),
    (2, "bob", "200000000000000002"),
    (3, "carol", "200000000000000003"),
]

#: A music bot: Craig records it on its own track like any other participant, which is
#: the reason exclusion exists at all. Bots keep a discriminator, unlike modern users.
BOT = (4, "Jukebox", "200000000000000009")
BOT_DISCRIMINATOR = "4242"


def make_user(
    track: int, nickname: str, user_id: str, *, bot: bool = False, discriminator: str = "0"
) -> dict[str, Any]:
    """One entry of the ``users`` list as ferret returns it."""
    return {
        "id": user_id,
        "username": nickname,
        "discriminator": discriminator,
        "globalName": nickname.title(),
        "bot": bot,
        "unknown": False,
        "track": track,
    }


#: Every field ``Provenance`` requires. A partial one produces a meta.json the
#: pipeline would never write, which the reader rightly refuses.
PROVENANCE = {
    "craig_stt_version": "0.0.0",
    "python_version": "3.13.0",
    "craig_format": "flac",
    "sample_rate": 16000,
    "engine": "faster-whisper",
    "model": "test-model",
    "device": "cpu",
    "compute_type": "float16",
    "language": "xx",
}


# ------------------------------------------------------------------ info.txt text


def make_info_txt(
    *,
    recording_id: str = RECORDING_ID,
    speakers: list[tuple[int, str, str]] | None = None,
    notes: list[tuple[str, str]] | None = None,
) -> str:
    """Build an ``info.txt`` in Craig's exact layout (tab-separated header)."""
    speakers = speakers if speakers is not None else SPEAKERS
    lines = [
        f"Recording {recording_id}",
        "",
        f"Guild:\t\t{GUILD} ({GUILD_ID})",
        f"Channel:\t{CHANNEL} ({CHANNEL_ID})",
        f"Requester:\t{REQUESTER}#0 ({REQUESTER_ID})",
        "Start time:\t2020-01-02T03:04:05.000Z",
        "",
        "Tracks:",
    ]
    lines += [f"\t{name}#0 ({user_id})" for _, name, user_id in speakers]
    if notes:
        lines += ["", "Notes:"]
        lines += [f"\t{stamp}: {text}" for stamp, text in notes]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------- fixtures


@pytest.fixture(autouse=True)
def isolate_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the machine's own configuration out of every test.

    Config discovery walks the working directory and ``$HOME``, and ``load_settings``
    caches the resolved TOML path on the settings class. Without this, a developer's
    local ``configs/config.toml`` silently changes what the defaults tests assert, and
    one test's config leaks into the next.
    """
    from craig_stt.config import Settings

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    for name in [key for key in os.environ if key.startswith("CRAIG_STT_")]:
        monkeypatch.delenv(name, raising=False)
    Settings.model_config["toml_file"] = ()


@pytest.fixture(autouse=True)
def reset_json_output() -> None:
    """``--json`` is process-global, so a test that sets it must not silence the next.

    The CLI resets the flag in its callback, but a test driving ``run()`` or the
    reporting module directly never passes through it.
    """
    from craig_stt import report

    report.use_json(False)


@pytest.fixture
def make_archive(tmp_path: Path) -> Callable[..., Path]:
    """Build a Craig-shaped zip: numbered per-user tracks plus info.txt and raw.dat."""

    def build(
        name: str = ARTIFACT,
        *,
        recording_id: str = RECORDING_ID,
        speakers: list[tuple[int, str, str]] | None = None,
        notes: list[tuple[str, str]] | None = None,
        track_bytes: int = 128,
        extra: dict[str, bytes] | None = None,
    ) -> Path:
        speakers = speakers if speakers is not None else SPEAKERS
        path = tmp_path / name
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("info.txt", make_info_txt(recording_id=recording_id, speakers=speakers, notes=notes))
            zf.writestr("raw.dat", b"\x00" * 16)
            for track, nickname, _ in speakers:
                zf.writestr(f"{track}-{nickname}.flac", b"\x00" * track_bytes)
            for member, payload in (extra or {}).items():
                zf.writestr(member, payload)
        return path

    return build


def wav_bytes(seconds: float = 1.0, rate: int = 16000, freq: float = 220.0) -> bytes:
    """A tiny real WAV, so ffmpeg has something decodable to work on."""
    import io
    import wave

    t = np.arange(int(rate * seconds)) / rate
    samples = (np.sin(2 * np.pi * freq * t) * 8000).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())
    return buffer.getvalue()


@pytest.fixture
def make_pcm(tmp_path: Path) -> Callable[..., Path]:
    """Write a headerless int16 PCM track."""

    def build(
        name: str = "01.s16", *, samples: np.ndarray | None = None, amplitude: int = 3000, n: int = 16000
    ) -> Path:
        data = samples if samples is not None else np.full(n, amplitude, dtype=np.int16)
        path = tmp_path / name
        path.write_bytes(data.astype(np.int16).tobytes())
        return path

    return build


@pytest.fixture
def recording_payload() -> dict[str, Any]:
    """A ``GET /api/v1/recordings/{id}`` body in the shape ferret actually returns.

    Note this is *not* the shape ``@craig/types`` documents: guild, channel and
    requester come back as objects and features as a list. That divergence is the whole
    reason these models are lenient, so the fixture mirrors the wire, not the docs.
    """
    return {
        "recording": {
            "id": RECORDING_ID,
            "autorecorded": False,
            "startTime": "2020-01-02T03:04:05.000Z",
            "expiresAfter": 2160,
            "guild": {"name": GUILD, "id": GUILD_ID, "icon": f"{HOST}/icon.png"},
            "channel": {"name": CHANNEL, "id": CHANNEL_ID, "type": 2},
            "client": {"id": "100000000000000009"},
            "requester": {
                "id": REQUESTER_ID,
                "username": REQUESTER,
                "globalName": REQUESTER,
                "discriminator": "0",
                "avatar": f"{HOST}/avatar.png",
            },
            "features": ["mix", "auto"],
        },
        "users": [make_user(track, nickname, user_id) for track, nickname, user_id in SPEAKERS],
        "duration": 240.0,
        "live": False,
    }


@pytest.fixture
def duration_payload(recording_payload) -> dict[str, float]:
    """The separate duration scan used when recording metadata has no cached value."""
    return {"duration": recording_payload["duration"]}


@pytest.fixture
def job_payload() -> dict[str, Any]:
    """A ``GET /api/v1/recordings/{id}/job`` body for a finished cook."""
    return {
        "job": {
            "id": JOB_ID,
            "type": "recording",
            "options": {"format": "flac", "container": "zip", "dynaudnorm": False},
            "status": "complete",
            "state": {"type": "finalizing"},
            "continued": False,
            "startedIn": "2020-01-02T03:10:00.000Z",
            "outputData": {},
            "outputFileName": ARTIFACT,
            "outputSize": 4096,
            "finishedAt": "2020-01-02T03:12:00.000Z",
        },
        "streamOpen": False,
    }


@pytest.fixture
def make_client() -> Callable[..., CraigClient]:
    """A CraigClient wired to a MockTransport, so no socket is ever opened."""

    def build(handler: Callable[[httpx.Request], httpx.Response], *, key: str | None = KEY) -> CraigClient:
        return CraigClient(HOST, key, transport=httpx.MockTransport(handler))

    return build


@pytest.fixture
def error_handler() -> Callable[..., Callable[[httpx.Request], httpx.Response]]:
    """Build a handler that always returns one of ferret's typed error bodies."""

    def build(code: str, message: str, status: int, **extra: Any) -> Callable[[httpx.Request], httpx.Response]:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(status, json={"error": message, "code": code, **extra})

        return handler

    return build


@pytest.fixture(scope="module")
def renderer() -> Any:
    """``scripts/render_markdown.py`` loaded as a module.

    It is stdlib-only and deliberately not importable as part of the package, so it
    is loaded by path. Shared here because two suites need it: the renderer's own
    tests, and the conformance test that keeps its turn assembly identical to the
    SDK's.
    """
    import importlib.util
    import sys

    script = Path(__file__).resolve().parents[1] / "scripts" / "render_markdown.py"
    spec = importlib.util.spec_from_file_location("render_markdown", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered before exec: the module's dataclasses use string annotations, and
    # dataclasses resolves them through sys.modules[cls.__module__].
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def dataset(tmp_path: Path) -> Callable[..., Path]:
    """Write a dataset the way the pipeline would: files first, manifest last.

    ``manifest=False`` produces the shape every recording made before manifests
    existed still has on disk, which readers must refuse rather than guess at.
    """

    def build(
        segments: list[dict[str, Any]],
        *,
        meta: dict[str, Any] | None = None,
        notes: list[dict[str, Any]] | None = None,
        manifest: bool = True,
    ) -> Path:
        root = tmp_path / "dataset"
        root.mkdir(parents=True, exist_ok=True)
        default_meta = {
            "schema_version": 1,
            "recording": {
                "id": RECORDING_ID,
                "guild": GUILD,
                "channel": CHANNEL,
                "requester": REQUESTER,
                "start_time": "2020-01-02T03:04:05Z",
                "duration_s": 240.0,
                "notes": notes or [],
            },
            "tracks": [
                {
                    "track": track,
                    "filename": f"{track}-{nickname}.flac",
                    "username": nickname,
                    "speech_s": 10.0,
                    "speech_ratio": 0.25,
                    "segments": 1,
                    "skipped": False,
                }
                for track, nickname, _ in SPEAKERS
            ],
            "counts": {"tracks": 3, "tracks_transcribed": 3, "segments": len(segments), "speech_s": 30.0},
            "provenance": dict(PROVENANCE),
        }
        (root / "meta.json").write_text(json.dumps(meta if meta is not None else default_meta), encoding="utf-8")
        (root / "segments.jsonl").write_text(
            "".join(json.dumps(segment) + "\n" for segment in segments), encoding="utf-8"
        )
        if manifest:
            from craig_stt_dataset.manifest import build_manifest, write_manifest

            body = meta if meta is not None else default_meta
            # Derived exactly as the pipeline derives it, so the fixture cannot
            # produce a combination the producer never would.
            recording = body.get("recording") or {}
            live = bool(isinstance(recording, dict) and recording.get("live_at_capture"))
            write_manifest(
                root,
                build_manifest(
                    root,
                    recording_id=RECORDING_ID,
                    produced_by={"tool": "craig-stt", "version": "0.0.0"},
                    status="partial" if live else "complete",
                ),
            )
        return root

    return build
