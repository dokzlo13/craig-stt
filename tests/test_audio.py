"""Audio preparation: the two processing subsystems and PCM access.

The invariant worth protecting: read-time transforms must never modify the file, and
the raw accessors must keep reporting the level as recorded. Both bleed detection and
cache invalidation depend on that, and it was originally wrong.
"""

from __future__ import annotations

import numpy as np
import pytest

from craig_stt.audio.filters import DECODE_FILTERS, build_filter_expression, describe_decode_filters
from craig_stt.audio.pcm import PcmTrack
from craig_stt.audio.transforms import Gain, ReadChain, describe_read_transforms, fit_gain, fit_read_chain
from craig_stt.config import AudioSettings
from craig_stt.errors import ConfigError

# --------------------------------------------------------- decode-time filters


def test_empty_chain_produces_no_expression():
    """The caller omits -af entirely, rather than passing a no-op filter."""
    assert build_filter_expression([]) is None


def test_filters_compose_in_the_given_order():
    assert build_filter_expression(["highpass", "lowpass"]) == "highpass=f=80,lowpass=f=7800"
    assert build_filter_expression(["lowpass", "highpass"]) == "lowpass=f=7800,highpass=f=80"


def test_unknown_filter_is_rejected_with_the_available_list():
    with pytest.raises(ConfigError) as excinfo:
        build_filter_expression(["nope"])

    assert "unknown decode filter" in str(excinfo.value)
    assert "highpass" in str(excinfo.value)


def test_every_registered_filter_builds():
    for name in DECODE_FILTERS:
        assert build_filter_expression([name])


def test_only_highpass_is_recommended_by_default():
    """Denoising can lower ASR accuracy, so nothing else may be on by default."""
    recommended = [f.name for f in describe_decode_filters() if f.recommended]

    assert recommended == ["highpass"]
    assert AudioSettings().filters == ["highpass"]


# ----------------------------------------------------------- read-time transforms


def test_gain_lifts_a_quiet_track_towards_the_target(make_pcm):
    track = PcmTrack(track=1, path=make_pcm(amplitude=328), sample_rate=16000)  # ~0.01 FS, -40 dBFS

    gain = fit_gain(track, mode="percentile", target_dbfs=-3.0, percentile=99.5, max_gain_db=60.0)

    assert gain.gain_db == pytest.approx(37.0, abs=0.5)
    assert gain.measured_dbfs == pytest.approx(-40.0, abs=0.5)


def test_gain_is_capped(make_pcm):
    track = PcmTrack(track=1, path=make_pcm(amplitude=1), sample_rate=16000)

    gain = fit_gain(track, mode="percentile", target_dbfs=-3.0, percentile=99.5, max_gain_db=30.0)

    assert gain.gain_db == 30.0


def test_gain_mode_none_is_a_noop(make_pcm):
    track = PcmTrack(track=1, path=make_pcm(amplitude=328), sample_rate=16000)

    assert fit_gain(track, mode="none", target_dbfs=-3.0, percentile=99.5, max_gain_db=30.0).gain_db == 0.0


def test_a_digitally_silent_track_gets_no_gain(make_pcm):
    """A participant who never speaks still gets a track; boosting silence is meaningless."""
    track = PcmTrack(track=1, path=make_pcm(amplitude=0), sample_rate=16000)

    gain = fit_gain(track, mode="percentile", target_dbfs=-3.0, percentile=99.5, max_gain_db=30.0)

    assert gain.gain_db == 0.0
    assert gain.measured_dbfs is None


def test_gain_uses_a_percentile_not_the_peak(make_pcm):
    """One cough or door slam must not define a whole track's level."""
    samples = np.full(16000, 300, dtype=np.int16)
    samples[0] = 32000  # a single loud transient
    track = PcmTrack(track=1, path=make_pcm(samples=samples), sample_rate=16000)

    gain = fit_gain(track, mode="percentile", target_dbfs=-3.0, percentile=99.5, max_gain_db=60.0)

    assert gain.gain_db > 20  # driven by the speech level, not the transient


def test_read_chain_never_modifies_the_file(make_pcm):
    path = make_pcm(amplitude=328)
    before = path.read_bytes()
    track = PcmTrack(track=1, path=path, sample_rate=16000)
    track.read_chain = fit_read_chain(track, AudioSettings())

    loaded = track.load_float32()

    assert path.read_bytes() == before
    assert loaded.max() > 0.1  # what the engine sees is louder than the stored samples


def test_re_fitting_is_idempotent(make_pcm):
    """Writing gain into the file made a second run measure an already-boosted track."""
    track = PcmTrack(track=1, path=make_pcm(amplitude=328), sample_rate=16000)

    first = fit_read_chain(track, AudioSettings()).gain_db
    second = fit_read_chain(track, AudioSettings()).gain_db

    assert first == second


def test_raw_reads_ignore_the_read_chain(make_pcm):
    """Bleed detection compares tracks, so it needs the level Craig recorded."""
    track = PcmTrack(track=1, path=make_pcm(amplitude=328), sample_rate=16000)
    without = track.rms_dbfs(0.0, 1.0)
    track.read_chain = ReadChain([Gain(gain_db=30.0)])

    assert track.rms_dbfs(0.0, 1.0) == without


def test_gain_clips_rather_than_wrapping(make_pcm):
    """Wrapped samples would be catastrophic for ASR; clipping merely flattens peaks."""
    track = PcmTrack(track=1, path=make_pcm(amplitude=30000), sample_rate=16000)
    track.read_chain = ReadChain([Gain(gain_db=20.0)])

    loaded = track.load_float32()

    assert loaded.max() <= 1.0
    assert loaded.min() >= -1.0


def test_unknown_read_transform_is_rejected():
    with pytest.raises(ConfigError, match="unknown read transform"):
        fit_read_chain(
            PcmTrack(track=1, path=__import__("pathlib").Path("/nonexistent"), sample_rate=16000),
            AudioSettings(read_transforms=["nope"]),
        )


def test_empty_read_chain_returns_samples_unchanged(make_pcm):
    track = PcmTrack(track=1, path=make_pcm(amplitude=1000), sample_rate=16000)
    track.read_chain = ReadChain([])

    assert track.gain_db == 0.0
    assert track.load_float32().max() == pytest.approx(1000 / 32768, abs=1e-6)


def test_read_transforms_are_documented():
    """`craig-stt filters` lists these; an undocumented transform is a config trap."""
    names = {name for name, _ in describe_read_transforms()}

    assert names == set(AudioSettings().read_transforms) | names
    assert "gain" in names


# --------------------------------------------------------------------- pcm access


def test_duration_derives_from_the_file_length(make_pcm):
    track = PcmTrack(track=1, path=make_pcm(n=32000), sample_rate=16000)

    assert track.n_samples == 32000
    assert track.duration_s == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("window", "expected_samples"),
    [
        ((0.0, 1.0), 16000),
        ((0.5, 1.0), 8000),
        ((0.0, 99.0), 16000),  # clamped to the track
        ((2.0, 3.0), 0),  # entirely past the end
        ((1.0, 0.0), 0),  # inverted
    ],
)
def test_slices_are_clamped_to_the_track(make_pcm, window, expected_samples):
    track = PcmTrack(track=1, path=make_pcm(n=16000), sample_rate=16000)

    assert track.slice_raw_float32(*window).size == expected_samples


def test_rms_of_a_silent_window_is_none(make_pcm):
    track = PcmTrack(track=1, path=make_pcm(amplitude=0), sample_rate=16000)

    assert track.rms_dbfs(0.0, 1.0) is None


def test_rms_of_an_empty_window_is_none(make_pcm):
    track = PcmTrack(track=1, path=make_pcm(n=16000), sample_rate=16000)

    assert track.rms_dbfs(5.0, 6.0) is None


def test_content_digest_is_stable_and_content_sensitive(make_pcm):
    same_a = PcmTrack(track=1, path=make_pcm("a.s16", amplitude=1000), sample_rate=16000)
    same_b = PcmTrack(track=2, path=make_pcm("b.s16", amplitude=1000), sample_rate=16000)
    different = PcmTrack(track=3, path=make_pcm("c.s16", amplitude=2000), sample_rate=16000)

    assert same_a.content_digest() == same_a.content_digest()
    assert same_a.content_digest() == same_b.content_digest()
    assert same_a.content_digest() != different.content_digest()


def test_content_digest_notices_a_change_late_in_a_long_track(make_pcm):
    """Sampling only the head would miss a re-encode that differs further in."""
    base = np.full(16000 * 60, 1000, dtype=np.int16)
    mutated = base.copy()
    mutated[-16000:] = 4000

    a = PcmTrack(track=1, path=make_pcm("long_a.s16", samples=base), sample_rate=16000)
    b = PcmTrack(track=2, path=make_pcm("long_b.s16", samples=mutated), sample_rate=16000)

    assert a.content_digest() != b.content_digest()


def test_content_digest_of_an_empty_track(make_pcm):
    track = PcmTrack(track=1, path=make_pcm(n=0), sample_rate=16000)

    assert track.content_digest()
    assert track.duration_s == 0.0
