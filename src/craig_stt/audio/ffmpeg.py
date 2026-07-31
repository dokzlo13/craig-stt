"""ffmpeg / ffprobe wrappers.

Decoding produces headerless 16 kHz mono signed 16-bit PCM. Craig tracks are already
silence-padded to a common ``t=0`` (the cook pipeline ends in ``wavduration
<exact-duration>``), and a straight decode preserves that, so sample index ``n`` means
the same instant on every track — which is what makes cross-track merging exact.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from ..errors import AudioError
from ..logging import get_logger

log = get_logger(__name__)

PCM_DTYPE_SIZE = 2  # int16


def _require(tool: str) -> str:
    path = shutil.which(tool)
    if path is None:
        raise AudioError(f"{tool} not found on PATH; install ffmpeg (e.g. `apt install ffmpeg`)")
    return path


def ffmpeg_version() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=15, check=True)
    except (subprocess.SubprocessError, OSError):
        return None
    first = out.stdout.splitlines()[0] if out.stdout else ""
    return first.removeprefix("ffmpeg version ").split(" Copyright")[0].strip() or None


def probe_duration(path: Path) -> float | None:
    """Container duration in seconds, or ``None`` if ffprobe cannot tell."""
    exe = _require("ffprobe")
    cmd = [
        exe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True)
    except subprocess.CalledProcessError as exc:
        raise AudioError(f"ffprobe failed on {path.name}: {exc.stderr.strip()[:300]}") from exc
    except (subprocess.SubprocessError, OSError) as exc:
        raise AudioError(f"ffprobe failed on {path.name}: {exc}") from exc
    text = out.stdout.strip()
    try:
        return float(text)
    except ValueError:
        return None


def decode_to_pcm(
    src: Path,
    dest: Path,
    *,
    sample_rate: int = 16000,
    filter_expression: str | None = None,
    force: bool = False,
) -> Path:
    """Decode one track to raw mono PCM at ``sample_rate``.

    Skips work when ``dest`` is already newer than its source, so re-runs of a long
    session cost nothing — but a re-extracted (e.g. re-cooked and longer) track has a
    fresh mtime and is therefore decoded again rather than silently kept.
    """
    # The recipe is recorded next to the PCM: mtime alone cannot see that the filter
    # chain or sample rate changed, and reusing the old PCM would transcribe stale audio
    # while provenance claimed the new filters had been applied.
    recipe_path = dest.with_suffix(dest.suffix + ".recipe")
    recipe = json.dumps({"sample_rate": sample_rate, "filters": filter_expression}, sort_keys=True)

    if not force and dest.exists() and dest.stat().st_size > 0:
        current = recipe_path.read_text(encoding="utf-8") if recipe_path.is_file() else None
        if current != recipe:
            log.info("re-decoding: decode settings changed since this pcm was written", src=src.name)
        elif dest.stat().st_mtime_ns <= src.stat().st_mtime_ns:
            # `<=`, not `<`: if the two land in the same clock tick the source may still be
            # newer, and re-decoding a track needlessly is far cheaper than transcribing
            # stale audio.
            log.info("re-decoding: source track is newer than its pcm", src=src.name)
        else:
            log.debug("pcm already decoded", src=src.name, dest=str(dest))
            return dest

    exe = _require("ffmpeg")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    cmd = [
        exe,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        # One thread per decode: we run several tracks concurrently instead, which
        # scales better than ffmpeg's internal threading on short-frame audio.
        "-threads",
        "1",
        "-i",
        str(src),
        "-map",
        "0:a:0",
    ]
    if filter_expression:
        cmd += ["-af", filter_expression]
    cmd += ["-ac", "1", "-ar", str(sample_rate), "-f", "s16le", "-y", str(part)]

    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as exc:
        part.unlink(missing_ok=True)
        raise AudioError(f"ffmpeg failed decoding {src.name}: {exc.stderr.strip()[:500]}") from exc
    except OSError as exc:
        part.unlink(missing_ok=True)
        raise AudioError(f"ffmpeg failed decoding {src.name}: {exc}") from exc

    if part.stat().st_size == 0:
        part.unlink(missing_ok=True)
        raise AudioError(f"ffmpeg produced no audio for {src.name}")

    part.replace(dest)
    recipe_path.write_text(recipe, encoding="utf-8")
    log.debug("decoded track", src=src.name, dest=str(dest), bytes=dest.stat().st_size)
    return dest
