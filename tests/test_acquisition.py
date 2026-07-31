from __future__ import annotations

from craig_stt.acquisition import Acquisition, is_stale, read, write


def base(**kw) -> Acquisition:
    return Acquisition(job_id="j1", output_file_name="j1.flac.zip", output_size=100, duration_s=60.0, **kw)


def test_first_acquisition_is_never_stale():
    assert is_stale(None, base()) == (False, None)


def test_identical_finished_acquisition_reuses_cache():
    assert is_stale(base(), base()) == (False, None)


def test_previous_live_capture_always_invalidates():
    """The earlier run captured a partial recording, so nothing downstream is trustworthy."""
    stale, reason = is_stale(base(live=True), base())
    assert stale
    assert reason is not None and "still in progress" in reason


def test_new_export_invalidates():
    current = Acquisition(job_id="j2", output_file_name="j2.flac.zip", output_size=200, duration_s=60.0)
    stale, reason = is_stale(base(), current)
    assert stale
    assert reason is not None and "j2.flac.zip" in reason


def test_grown_recording_invalidates():
    current = Acquisition(job_id="j1", output_file_name="j1.flac.zip", output_size=100, duration_s=3600.0)
    stale, reason = is_stale(base(), current)
    assert stale
    assert reason is not None and "grew" in reason


def test_roundtrip(tmp_path):
    path = tmp_path / "acquisition.json"
    write(path, base(live=True))
    loaded = read(path)
    assert loaded is not None
    assert loaded.job_id == "j1"
    assert loaded.live is True
    assert loaded.captured_at is not None


def test_unreadable_record_is_ignored(tmp_path):
    path = tmp_path / "acquisition.json"
    path.write_text("not json")
    assert read(path) is None
