"""Transcription cache.

A wrong cache hit here is the worst failure mode in the project: it silently returns a
transcript of *different audio* with no error and no warning. So the tests are mostly
about what must invalidate it.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from craig_stt.config import SttSettings
from craig_stt.stt.base import EngineInfo, EngineSegment, EngineWord
from craig_stt.stt.cache import fingerprint, load, store


class _Unset:
    """Distinguishes "not passed" from an explicit None, which is a real VAD state."""


UNSET = _Unset()
DEFAULT_VAD: dict[str, object] = {"threshold": 0.5}


def print_for(
    settings: SttSettings | None = None,
    *,
    audio_digest: str = "digest-aaa",
    sample_rate: int = 16000,
    filter_expression: str | None = "highpass=f=80",
    read_transforms: list[str] | None = None,
    gain_db: float = 3.0,
    vad_options: dict[str, object] | _Unset | None = UNSET,
) -> str:
    return fingerprint(
        settings or SttSettings(),
        audio_digest=audio_digest,
        sample_rate=sample_rate,
        filter_expression=filter_expression,
        read_transforms=["gain"] if read_transforms is None else read_transforms,
        gain_db=gain_db,
        vad_options=DEFAULT_VAD if isinstance(vad_options, _Unset) else vad_options,
    )


def test_identical_inputs_produce_a_stable_fingerprint():
    assert print_for() == print_for()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("audio_digest", "digest-bbb"),
        ("sample_rate", 8000),
        ("filter_expression", "highpass=f=80,afftdn=nr=12:nf=-30:tn=1"),
        ("read_transforms", []),
        ("gain_db", 12.0),
        ("vad_options", {"threshold": 0.9}),
    ],
)
def test_audio_side_changes_invalidate(field: str, value: Any):
    """Anything that alters the samples the engine sees must miss."""
    assert print_for(**{field: value}) != print_for()


def test_disabling_vad_invalidates():
    """With VAD off the engine transcribes whole tracks, which is a different result."""
    assert print_for(vad_options=None) != print_for()


def test_a_same_length_re_encode_invalidates():
    """A re-cook in another Craig format keeps the duration but changes the samples.

    Keying on byte length alone would happily reuse a transcript of the old audio.
    """
    assert print_for(audio_digest="digest-after-recook") != print_for(audio_digest="digest-aaa")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model", "small"),
        ("compute_type", "float32"),
        ("language", "zz"),
        ("task", "translate"),
        ("beam_size", 1),
        ("batch_size", 4),
        ("temperature", [0.0]),
        ("condition_on_previous_text", True),
        ("word_timestamps", False),
        ("log_prob_threshold", -2.0),
        ("no_speech_threshold", 0.2),
        ("compression_ratio_threshold", 3.0),
        ("initial_prompt", "a glossary"),
        ("hotwords", "some words"),
    ],
)
def test_engine_parameter_changes_invalidate(field, value):
    assert print_for(SttSettings(**{field: value})) != print_for()


def test_changing_the_hotwords_file_contents_invalidates(tmp_path):
    """The fingerprint has to see through the path to the words themselves.

    A per-session glossary is rewritten in place, so keying on the filename would
    reuse a transcript produced with the previous session's terms.
    """
    words = tmp_path / "hotwords.txt"
    words.write_text("first set of terms\n")
    before = print_for(SttSettings(hotwords_file=words))

    words.write_text("a different set of terms\n")

    assert print_for(SttSettings(hotwords_file=words)) != before


def test_hotwords_from_a_file_match_the_same_text_inline(tmp_path):
    """How the terms arrived is not part of the identity; the terms are."""
    words = tmp_path / "hotwords.txt"
    words.write_text("rage sneak-attack\n")

    assert print_for(SttSettings(hotwords_file=words)) == print_for(SttSettings(hotwords="rage sneak-attack"))


def test_irrelevant_settings_do_not_invalidate():
    """Re-running with more GPU workers must not throw away hours of work."""
    assert print_for(SttSettings(workers=4)) == print_for(SttSettings(workers=1))
    assert print_for(SttSettings(local_files_only=True)) == print_for(SttSettings(local_files_only=False))


def test_roundtrip_preserves_segments_and_words(tmp_path):
    path = tmp_path / "01.json"
    segments = [
        EngineSegment(
            t0=1.5,
            t1=2.5,
            text="hello",
            avg_logprob=-0.3,
            no_speech_prob=0.02,
            compression_ratio=1.1,
            temperature=0.0,
            words=[EngineWord(t0=1.5, t1=2.0, word=" hello", probability=0.9)],
        )
    ]
    info = EngineInfo(language="xx", language_probability=0.95, duration_s=10.0)

    store(path, "fp1", segments, info)
    result = load(path, "fp1")

    assert result is not None
    loaded_segments, loaded_info = result
    assert loaded_segments == segments
    assert loaded_info.language == "xx"
    assert loaded_info.duration_s == 10.0


def test_roundtrip_of_an_empty_result(tmp_path):
    """A track with no speech is a legitimate cached result, not a miss."""
    path = tmp_path / "01.json"
    store(path, "fp1", [], EngineInfo())

    result = load(path, "fp1")

    assert result is not None
    assert result[0] == []


def test_a_different_fingerprint_misses(tmp_path):
    path = tmp_path / "01.json"
    store(path, "fp1", [], EngineInfo())

    assert load(path, "fp2") is None


def test_absent_cache_misses(tmp_path):
    assert load(tmp_path / "nothing.json", "fp1") is None


@pytest.mark.parametrize("content", ["{not json", "", "[]", '{"fingerprint": "fp1"}'])
def test_corrupt_cache_misses_instead_of_raising(tmp_path, content):
    """A truncated file from a killed run must degrade to a re-transcribe."""
    path = tmp_path / "01.json"
    path.write_text(content, encoding="utf-8")

    assert load(path, "fp1") is None


def test_malformed_segments_miss_instead_of_raising(tmp_path):
    path = tmp_path / "01.json"
    path.write_text(json.dumps({"fingerprint": "fp1", "segments": [{"nope": 1}], "info": {}}), encoding="utf-8")

    assert load(path, "fp1") is None


def test_store_leaves_no_partial_file(tmp_path):
    path = tmp_path / "01.json"
    store(path, "fp1", [], EngineInfo())

    assert path.is_file()
    assert not path.with_suffix(path.suffix + ".part").exists()
