"""Cache-freshness behaviours that produce silently wrong output when they regress.

Each of these was a real defect: the pipeline reused an artifact that no longer matched
its inputs, and reported success. None of them raise when broken, which is why they are
pinned here rather than left to manual testing.
"""

from __future__ import annotations

import numpy as np
import pytest
from craig_stt_dataset.manifest import manifest_path, read_manifest, sha256_file
from craig_stt_dataset.models import Provenance, RecordingMeta, Segment, TranscriptMeta

from craig_stt.archive import extract_archive
from craig_stt.audio.ffmpeg import decode_to_pcm
from craig_stt.craig.types import ACTIVE_STATUSES, TERMINAL_STATUSES, Job
from craig_stt.pipeline import _full_coverage_clips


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


# ------------------------------------------------------- decode recipe freshness


@pytest.fixture
def source_track(tmp_path):
    path = tmp_path / "1-alice.wav"
    path.write_bytes(wav_bytes())
    return path


def test_decode_is_skipped_when_nothing_changed(source_track, tmp_path):
    dest = tmp_path / "01.s16"
    decode_to_pcm(source_track, dest, filter_expression="highpass=f=80")
    first = dest.stat().st_mtime_ns

    decode_to_pcm(source_track, dest, filter_expression="highpass=f=80")

    assert dest.stat().st_mtime_ns == first


def test_changing_the_filter_chain_re_decodes(source_track, tmp_path):
    """Otherwise the old PCM is transcribed while provenance claims the new filters."""
    dest = tmp_path / "01.s16"
    decode_to_pcm(source_track, dest, filter_expression="highpass=f=80")
    filtered = dest.read_bytes()

    decode_to_pcm(source_track, dest, filter_expression=None)

    assert dest.read_bytes() != filtered


def test_changing_the_sample_rate_re_decodes(source_track, tmp_path):
    dest = tmp_path / "01.s16"
    decode_to_pcm(source_track, dest, sample_rate=16000)
    at_16k = dest.stat().st_size

    decode_to_pcm(source_track, dest, sample_rate=8000)

    assert dest.stat().st_size != at_16k


def test_a_newer_source_re_decodes(source_track, tmp_path):
    """A re-extracted (re-cooked, possibly longer) track has a fresh mtime."""
    dest = tmp_path / "01.s16"
    decode_to_pcm(source_track, dest)
    before = dest.read_bytes()

    source_track.write_bytes(wav_bytes(seconds=2.0))
    decode_to_pcm(source_track, dest)

    assert len(dest.read_bytes()) > len(before)


# ------------------------------------------------------------- orphaned tracks


def test_re_extraction_removes_tracks_the_new_export_lacks(make_archive, tmp_path):
    """discover_tracks globs the directory, so a leftover track would be transcribed.

    Scenario: a re-cook with ignore_tracks, or a participant who left. The old export's
    extra tracks must not survive into the new dataset.
    """
    dest = tmp_path / "extracted"
    six = [(n, name, f"20000000000000000{n}") for n, name in enumerate(["a", "b", "c", "d", "e", "f"], start=1)]
    extract_archive(make_archive("first.zip", speakers=six), dest)
    assert (dest / "6-f.flac").is_file()

    two = six[:2]
    extract_archive(make_archive("second.zip", speakers=two, track_bytes=999), dest)

    assert sorted(p.name for p in dest.glob("*.flac")) == ["1-a.flac", "2-b.flac"]


# ---------------------------------------------------------- manifest freshness


@pytest.fixture
def write_outputs(tmp_path):
    """Call the pipeline's write phase against a throwaway dataset directory."""
    from craig_stt.archive import InfoTxt
    from craig_stt.config import Settings
    from craig_stt.paths import WorkLayout
    from craig_stt.pipeline import Acquired, Pipeline

    def run(segments, *, recording_id="EXAMPLEREC01"):
        layout = WorkLayout(tmp_path, recording_id)
        layout.ensure()
        settings = Settings(work_dir=tmp_path, emit_speech_regions=False)
        acquired = Acquired(recording_id=recording_id, directory=layout.extracted, info=InfoTxt())
        meta = TranscriptMeta(
            recording=RecordingMeta(id=recording_id),
            provenance=Provenance(
                craig_stt_version="0.0.0",
                python_version="3.13.0",
                sample_rate=16000,
                engine="faster-whisper",
                model="test-model",
                device="cpu",
                compute_type="float16",
            ),
        )
        Pipeline(settings)._write_outputs(layout, acquired, meta, segments, [])
        return layout

    return run


def segment(i: int, text: str) -> Segment:
    return Segment(i=i, t0=float(i), t1=float(i) + 1.0, track=1, text=text)


def test_a_completed_write_leaves_a_manifest_matching_the_segments(write_outputs):
    layout = write_outputs([segment(0, "hello")])

    manifest = read_manifest(layout.output)

    assert manifest.segments_digest == sha256_file(layout.segments_file)


def test_no_manifest_survives_the_moment_segments_are_rewritten(write_outputs, monkeypatch):
    """The silent-staleness case: new segments must never coexist with an old digest.

    A re-run overwrites segments.jsonl. If the manifest were removed any later than
    that, a crash in the window between would leave a manifest advertising the
    *previous* digest, and a consumer keying on it would conclude nothing had changed
    — the bug class the acquisition marker exists to prevent, one layer up.

    The failure is injected at the exact instant segments hit disk, because that is
    where the window opens. Asserting only on the end state after a later failure
    passes even when the ordering is wrong.
    """
    import craig_stt.pipeline as pipeline_module

    layout = write_outputs([segment(0, "first run")])
    stale_digest = read_manifest(layout.output).segments_digest
    real_write_segments = pipeline_module.write_segments

    def write_then_crash(path, segments):
        real_write_segments(path, segments)
        raise RuntimeError("simulated crash the instant segments were rewritten")

    monkeypatch.setattr(pipeline_module, "write_segments", write_then_crash)
    with pytest.raises(RuntimeError):
        write_outputs([segment(0, "second run, different text")])

    assert sha256_file(layout.segments_file) != stale_digest, "segments were rewritten, as a re-run does"
    assert not manifest_path(layout.output).exists(), "a stale manifest would silently claim nothing changed"


# --------------------------------------------------- whole-track clip coverage


def test_full_coverage_clips_are_encoder_sized():
    """One long clip would be truncated to its first 30 s by the engine."""
    clips = _full_coverage_clips(70.0)

    assert clips == [
        {"start": 0.0, "end": 30.0},
        {"start": 30.0, "end": 60.0},
        {"start": 60.0, "end": 70.0},
    ]
    assert all(clip["end"] - clip["start"] <= 30.0 for clip in clips)


def test_full_coverage_clips_cover_the_whole_track():
    clips = _full_coverage_clips(95.0)

    assert clips[0]["start"] == 0.0
    assert clips[-1]["end"] == 95.0


@pytest.mark.parametrize("duration", [0.0, -1.0])
def test_full_coverage_of_an_empty_track_is_empty(duration):
    assert _full_coverage_clips(duration) == []


# ------------------------------------------------------- lenient job statuses


def test_an_unknown_job_status_parses_instead_of_raising():
    """A status added upstream must not abort a wait with a ValidationError."""
    job = Job.model_validate({"id": "j", "type": "recording", "status": "paused"})

    assert job.status == "paused"
    assert job.terminal is False
    assert job.active is False


def test_known_statuses_are_partitioned():
    assert not TERMINAL_STATUSES & ACTIVE_STATUSES
