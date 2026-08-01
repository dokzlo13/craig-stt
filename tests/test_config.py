"""Configuration: source precedence and validation.

Precedence is the part that breaks silently — a flag that quietly loses to a config
file means a long run uses parameters nobody asked for.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from craig_stt.config import (
    DEFAULT_CONFIG_NAMES,
    AudioSettings,
    MergeSettings,
    Settings,
    SttSettings,
    find_config_file,
    load_settings,
    nest_overrides,
)
from craig_stt.errors import ConfigError

# ------------------------------------------------------------------- flat -> nested


def test_nest_overrides_builds_a_tree_and_drops_none():
    """An unset CLI flag must not shadow a configured value."""
    assert nest_overrides({"stt.model": "small", "stt.workers": None, "log_level": "debug"}) == {
        "stt": {"model": "small"},
        "log_level": "debug",
    }


def test_nest_overrides_merges_siblings():
    assert nest_overrides({"stt.model": "small", "stt.batch_size": 4}) == {"stt": {"model": "small", "batch_size": 4}}


def test_nest_overrides_of_nothing_is_empty():
    assert nest_overrides({}) == {}


# ---------------------------------------------------------------------- precedence


def test_cli_beats_env_beats_toml_beats_default(tmp_path, monkeypatch):
    config = tmp_path / "craig-stt.toml"
    config.write_text('[stt]\nmodel = "from-toml"\nbatch_size = 4\nlanguage = "xx"\n')
    monkeypatch.setenv("CRAIG_STT_STT__MODEL", "from-env")
    monkeypatch.setenv("CRAIG_STT_STT__BATCH_SIZE", "8")

    settings = load_settings(config, nest_overrides({"stt.model": "from-cli"}))

    assert settings.stt.model == "from-cli"  # CLI wins
    assert settings.stt.batch_size == 8  # env beats TOML
    assert settings.stt.language == "xx"  # TOML where nothing overrides
    assert settings.stt.beam_size == 5  # default where nothing is set


def test_a_partial_override_keeps_the_rest_of_the_section(tmp_path):
    """Nested overrides must deep-merge, not replace a whole section."""
    config = tmp_path / "craig-stt.toml"
    config.write_text('[stt]\nmodel = "from-toml"\nbeam_size = 9\n')

    settings = load_settings(config, nest_overrides({"stt.model": "from-cli"}))

    assert settings.stt.model == "from-cli"
    assert settings.stt.beam_size == 9


def test_env_parses_json_lists(monkeypatch):
    monkeypatch.setenv("CRAIG_STT_AUDIO__FILTERS", '["highpass","lowpass"]')

    assert load_settings(None).audio.filters == ["highpass", "lowpass"]


def test_paths_are_expanded_and_absolute(tmp_path, monkeypatch):
    """A literal '~' directory was once created in the project root by this."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CRAIG_STT_CACHE_DIR", "~/somewhere")

    cache_dir = load_settings(None).cache_dir

    assert "~" not in str(cache_dir)
    assert cache_dir.is_absolute()


def test_config_file_is_recorded_for_diagnostics(tmp_path):
    config = tmp_path / "craig-stt.toml"
    config.write_text("log_level = 'debug'\n")

    assert load_settings(config).config_file == config


# ---------------------------------------------------------------------- discovery


@pytest.mark.parametrize("name", DEFAULT_CONFIG_NAMES)
def test_each_default_location_is_discovered(tmp_path, monkeypatch, name):
    target = tmp_path / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("log_level = 'debug'\n")
    monkeypatch.chdir(tmp_path)

    assert find_config_file() == target


def test_no_config_file_is_fine(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))

    assert find_config_file() is None
    assert load_settings(None).stt.model == "large-v3"


def test_an_explicit_missing_config_is_an_error(tmp_path):
    with pytest.raises(ConfigError, match="config file not found"):
        find_config_file(tmp_path / "absent.toml")


def test_invalid_toml_is_reported_with_the_path(tmp_path):
    config = tmp_path / "bad.toml"
    config.write_text("this is not = = toml\n")

    with pytest.raises(ConfigError, match="invalid TOML"):
        load_settings(config)


def test_the_shipped_example_config_is_valid():
    """A template that does not load is worse than none."""
    example = Path(__file__).resolve().parents[1] / "configs" / "config-example.toml"

    settings = load_settings(example)

    assert settings.craig.base_url is not None
    assert settings.audio.filters
    assert settings.stt.model


# ---------------------------------------------------------------------- validation


def test_base_url_loses_its_trailing_slash():
    """It is concatenated with paths, so a trailing slash would double up."""
    settings = load_settings(None, {"craig": {"base_url": "https://craig.example.com/"}})

    assert settings.craig.base_url == "https://craig.example.com"


def test_a_missing_ca_bundle_is_rejected_at_load_time(tmp_path):
    """Better to fail now than three hours into a run."""
    with pytest.raises(Exception, match="ca_bundle"):
        load_settings(None, {"craig": {"ca_bundle": str(tmp_path / "absent.pem")}})


def test_a_present_ca_bundle_is_accepted(tmp_path):
    bundle = tmp_path / "ca.pem"
    bundle.write_text("-----BEGIN CERTIFICATE-----\n")

    assert load_settings(None, {"craig": {"ca_bundle": str(bundle)}}).craig.ca_bundle == bundle


def test_an_unknown_export_format_is_rejected():
    """Ferret would reject it too, but only after a round trip."""
    with pytest.raises(Exception, match="format"):
        load_settings(None, {"craig": {"format": "copy"}})


def test_initial_prompt_can_come_from_a_file(tmp_path):
    glossary = tmp_path / "glossary.txt"
    glossary.write_text("  Zephyrine, Quolladine  \n")

    assert SttSettings(initial_prompt_file=glossary).resolved_initial_prompt() == "Zephyrine, Quolladine"


def test_a_missing_prompt_file_is_reported():
    with pytest.raises(ConfigError, match="initial_prompt_file"):
        SttSettings(initial_prompt_file=Path("/nonexistent/glossary.txt")).resolved_initial_prompt()


def test_an_empty_prompt_file_reads_as_no_prompt(tmp_path):
    glossary = tmp_path / "glossary.txt"
    glossary.write_text("   \n")

    assert SttSettings(initial_prompt_file=glossary).resolved_initial_prompt() is None


def test_inline_prompt_is_used_when_no_file_is_given():
    assert SttSettings(initial_prompt="hello").resolved_initial_prompt() == "hello"


def test_hotwords_can_come_from_a_file(tmp_path):
    """A campaign glossary is regenerated per session, so a path is the usable form."""
    words = tmp_path / "hotwords.txt"
    words.write_text("  Zephyrine Quolladine  \n")

    assert SttSettings(hotwords_file=words).resolved_hotwords() == "Zephyrine Quolladine"


def test_a_missing_hotwords_file_is_reported():
    """Silently ignoring it would look exactly like biasing that did not help."""
    with pytest.raises(ConfigError, match="hotwords_file"):
        SttSettings(hotwords_file=Path("/nonexistent/hotwords.txt")).resolved_hotwords()


def test_an_empty_hotwords_file_reads_as_none(tmp_path):
    words = tmp_path / "hotwords.txt"
    words.write_text("\n\n")

    assert SttSettings(hotwords_file=words).resolved_hotwords() is None


def test_inline_hotwords_are_used_when_no_file_is_given():
    assert SttSettings(hotwords="rage sneak-attack").resolved_hotwords() == "rage sneak-attack"


def test_a_glossary_is_read_once_per_settings_object(tmp_path):
    """A file edited mid-run must not change what later tracks are fingerprinted with.

    The engine snapshots the text at construction; the cache fingerprint asks per
    track. If the two disagreed, a later run with the new text would hit the cache on
    a transcript produced from the old one.
    """
    words = tmp_path / "hotwords.txt"
    words.write_text("first terms\n")
    settings = SttSettings(hotwords_file=words)
    before = settings.resolved_hotwords()

    words.write_text("edited halfway through the run\n")

    assert settings.resolved_hotwords() == before == "first terms"
    assert SttSettings(hotwords_file=words).resolved_hotwords() == "edited halfway through the run"


def test_an_unknown_stt_setting_is_rejected():
    """A typo'd nested env var must fail loudly, not vanish.

    Routed through ``load_settings`` because that is the real path: a stray
    ``CRAIG_STT_STT__HOTWRODS`` arrives as a nested dict, never as a keyword.
    """
    with pytest.raises(Exception, match="hotwrods"):
        load_settings(None, {"stt": {"hotwrods": "typo"}})


# ------------------------------------------------------------------------ defaults


def test_defaults_encode_the_decisions_that_matter():
    """These are not arbitrary; each one is a documented finding."""
    settings = Settings()

    assert settings.stt.compute_type == "float16"  # int8 is broken on Blackwell
    assert settings.stt.condition_on_previous_text is False  # avoids hallucination loops
    assert settings.stt.word_timestamps is True  # segment re-cutting depends on these
    assert settings.stt.workers == 1  # batching already saturates one GPU
    assert settings.craig.format == "flac"  # lossless and sample-exact
    assert settings.craig.allow_live is False
    assert settings.vad.enabled is True
    assert settings.vad.max_speech_duration_s <= 30.0  # Whisper's window
    assert MergeSettings().drop_bleed is False  # annotate, never delete by default
    assert AudioSettings().filters == ["highpass"]  # denoising is opt-in


def test_vad_options_map_to_the_engines_parameter_names():
    """These keys go straight into faster-whisper's VadOptions; a rename breaks silently."""
    options = Settings().vad.to_options()

    assert set(options) == {
        "threshold",
        "neg_threshold",
        "min_speech_duration_ms",
        "min_silence_duration_ms",
        "max_speech_duration_s",
        "speech_pad_ms",
    }
