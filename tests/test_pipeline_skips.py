"""Why a track carries no transcript, as a category rather than a sentence.

``skip_reason`` is free text, so a consumer that has to tell a deliberate omission
from a lost speaker would otherwise be parsing English. ``skip_category`` is the
value it branches on, and every place the pipeline gives up on a track has to set
it — an uncategorised skip is exactly the case that sends a consumer back to the
sentence.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from craig_stt.archive import parse_info_txt
from craig_stt.audio.pcm import PcmTrack
from craig_stt.config import Settings
from craig_stt.paths import WorkLayout
from craig_stt.pipeline import Acquired, Pipeline, PreparedTrack
from tests.conftest import HOST, KEY, RECORDING_ID, SPEAKERS, make_info_txt, wav_bytes

DECODABLE = SPEAKERS[0]
BROKEN = SPEAKERS[1]


def settings_for(tmp_path: Path, **craig: object) -> Settings:
    return Settings(work_dir=tmp_path, craig={"base_url": HOST, "key": KEY, **craig})


def meta_for(pipeline: Pipeline, acquired: Acquired, prepared: list[PreparedTrack]):
    return pipeline._build_meta(acquired, prepared, [], started=datetime.now(UTC), wall_s=1.0)


# ------------------------------------------------------------------- no speech


@pytest.fixture
def silent_track(make_pcm) -> PreparedTrack:
    path = make_pcm(amplitude=0)
    return PreparedTrack(track=1, source=path, pcm=PcmTrack(track=1, path=path, sample_rate=16000))


def detect_with(monkeypatch, regions: list[tuple[float, float]]) -> None:
    """Run ``detect`` without onnxruntime: what VAD returns is not the subject here."""
    import craig_stt.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "preload_vad", lambda: None)
    monkeypatch.setattr(pipeline_module, "detect_speech", lambda samples, **kwargs: regions)


def test_a_track_without_speech_is_ignored_rather_than_failed(tmp_path, monkeypatch, silent_track):
    """Nothing went wrong: the track decoded, VAD ran, the participant was quiet.

    Calling that a failure would make every silent participant — common in a real
    export — look like audio this run lost.
    """
    detect_with(monkeypatch, [])
    Pipeline(settings_for(tmp_path)).detect([silent_track])

    assert silent_track.skipped is True
    assert silent_track.skip_category == "ignored"


def test_a_track_with_speech_carries_no_category(tmp_path, monkeypatch, silent_track):
    detect_with(monkeypatch, [(0.0, 1.0)])
    Pipeline(settings_for(tmp_path)).detect([silent_track])

    assert silent_track.skipped is False
    assert silent_track.skip_category is None


def test_the_category_reaches_meta(tmp_path, monkeypatch, silent_track):
    detect_with(monkeypatch, [])
    pipeline = Pipeline(settings_for(tmp_path))
    pipeline.detect([silent_track])

    acquired = Acquired(recording_id=RECORDING_ID, directory=tmp_path, info=parse_info_txt(make_info_txt()))
    entry = meta_for(pipeline, acquired, [silent_track]).tracks[0]

    assert entry.skip_category == "ignored"
    assert entry.skip_reason is not None and "no speech" in entry.skip_reason


# --------------------------------------------------------------- a failed track


@pytest.fixture
def half_broken_export(tmp_path: Path) -> Acquired:
    """One track ffmpeg can decode and one it cannot, as a partial cook leaves them."""
    directory = tmp_path / "extracted"
    directory.mkdir(parents=True)
    (directory / f"{DECODABLE[0]}-{DECODABLE[1]}.wav").write_bytes(wav_bytes())
    (directory / f"{BROKEN[0]}-{BROKEN[1]}.flac").write_bytes(b"\x00" * 128)
    return Acquired(
        recording_id=RECORDING_ID,
        directory=directory,
        info=parse_info_txt(make_info_txt(speakers=SPEAKERS[:2])),
    )


def test_an_undecodable_track_does_not_take_the_rest_of_the_recording_with_it(tmp_path, half_broken_export):
    pipeline = Pipeline(settings_for(tmp_path))

    prepared = pipeline.prepare(half_broken_export, WorkLayout(tmp_path, RECORDING_ID))

    assert [track.track for track in prepared] == [DECODABLE[0]]


def test_an_undecodable_track_is_recorded_as_failed_not_dropped(tmp_path, half_broken_export):
    """A track left out of meta.json entirely is a participant nobody can miss.

    The same argument the exclusion feature makes: a consumer seeing tracks 1 and 3
    has no way to tell a deliberate omission from audio this run lost, so both are
    reported and the category is what separates them.
    """
    pipeline = Pipeline(settings_for(tmp_path))
    prepared = pipeline.prepare(half_broken_export, WorkLayout(tmp_path, RECORDING_ID))

    meta = meta_for(pipeline, half_broken_export, prepared)

    entry = next(track for track in meta.tracks if track.track == BROKEN[0])
    assert entry.skipped is True
    assert entry.skip_category == "failed"
    assert entry.username == BROKEN[1]
    assert entry.filename == f"{BROKEN[0]}-{BROKEN[1]}.flac"
    assert meta.counts.tracks == 2
    assert meta.counts.tracks_transcribed == 1


def test_a_decodable_track_beside_a_failed_one_keeps_a_clean_record(tmp_path, half_broken_export):
    pipeline = Pipeline(settings_for(tmp_path))
    prepared = pipeline.prepare(half_broken_export, WorkLayout(tmp_path, RECORDING_ID))

    meta = meta_for(pipeline, half_broken_export, prepared)

    entry = next(track for track in meta.tracks if track.track == DECODABLE[0])
    assert entry.skipped is False
    assert entry.skip_category is None
    assert entry.skip_reason is None
