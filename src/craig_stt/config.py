"""Configuration.

Precedence, highest first: CLI flags > environment > ``.env`` > TOML file > defaults.

Environment variables use the ``CRAIG_STT_`` prefix and ``__`` for nesting, e.g.::

    CRAIG_STT_STT__MODEL=large-v3
    CRAIG_STT_CRAIG__FORMAT=aac
    CRAIG_STT_AUDIO__FILTERS='["highpass","afftdn"]'
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict, TomlConfigSettingsSource

from .errors import ConfigError
from .paths import DEFAULT_CACHE_DIR, DEFAULT_WORK_DIR

# Ferret's allow-list for container=zip jobs. `copy` (zero re-encode) exists in the
# legacy cook.sh only and is rejected by the API, so it is deliberately absent.
RecordingFormat = Literal["flac", "oggflac", "opus", "vorbis", "aac", "heaac", "mp3", "adpcm", "wav8"]

#: Craig-node cost / fidelity notes, surfaced by `craig-stt formats`.
FORMAT_NOTES: dict[str, str] = {
    "flac": "lossless, sample-exact, moderate CPU — default and safest source of truth",
    "oggflac": "as flac, Ogg-framed; no advantage here",
    "opus": "smallest download, sample-exact (Ogg preskip handled), tandem-coded from Discord Opus",
    "vorbis": "small, oggenc -q6, higher CPU than opus",
    "aac": "good CPU/size balance (fdkaac VBR); ADTS has no gapless metadata -> ~45 ms constant offset",
    "heaac": "parametric SBR coding, higher CPU, artefacts in the ASR band — not recommended",
    "mp3": "lame -b128, encoder delay without gapless metadata; no advantage over aac",
    "adpcm": "cheapest encode but forces zip -9 and a ~5x larger download",
    "wav8": "8-bit PCM: cheapest encode, ~48 dB noise floor — will hurt quiet speakers",
}


class CraigSettings(BaseModel):
    """Talking to a self-hosted Craig (ferret) instance."""

    base_url: str | None = Field(
        default=None, description="e.g. https://craig.example.com; inferred from the source URL"
    )
    key: str | None = Field(default=None, description="Recording key; normally taken from the ?key= query parameter")
    format: RecordingFormat = "flac"
    container: Literal["zip"] = "zip"
    dynaudnorm: bool = Field(default=False, description="Ask Craig to normalise. Off: we normalise locally instead")
    # Exclusion. Track numbers are assigned per recording by join order, so naming a
    # participant is the only form that survives from one session to the next.
    ignore_tracks: list[int] = Field(default_factory=list, description="Track numbers to exclude before cooking")
    ignore_users: list[str] = Field(
        default_factory=list,
        description="Discord IDs or names to exclude, spelled as the recording page shows them",
    )
    ignore_bots: bool = Field(
        default=True, description="Exclude accounts Discord marks as bots (music bots, soundboards)"
    )

    # A self-hosted Craig usually sits behind an internal CA or a self-signed cert.
    # Prefer pointing at the CA bundle; verify_tls=false is the blunt escape hatch.
    verify_tls: bool = Field(default=True, description="Validate the server certificate")
    ca_bundle: Path | None = Field(
        default=None, description="PEM bundle for an internal CA; preferred over verify_tls=false"
    )

    timeout_s: float = 30.0
    download_timeout_s: float | None = Field(
        default=None, description="None = no timeout; a 3 h export streams for a while"
    )
    job_poll_interval_s: float = 3.0
    job_timeout_s: float = 7200.0
    reuse_completed_job: bool = Field(
        default=True, description="Reuse an existing complete job instead of cooking again"
    )
    allow_live: bool = Field(default=False, description="Permit working on a recording that is still in progress")

    @field_validator("base_url")
    @classmethod
    def _strip_slash(cls, v: str | None) -> str | None:
        return v.rstrip("/") if v else v

    @field_validator("ca_bundle", mode="after")
    @classmethod
    def _resolve_bundle(cls, v: Path | None) -> Path | None:
        if v is None:
            return None
        path = v.expanduser()
        if not path.is_file():
            raise ValueError(f"craig.ca_bundle does not exist: {path}")
        return path


class AudioSettings(BaseModel):
    sample_rate: int = Field(default=16000, description="Whisper's native rate; changing this is not useful")

    # Decode-time: baked into the cached PCM, so changing these needs --force.
    filters: list[str] = Field(
        default_factory=lambda: ["highpass"],
        description="Decode-time ffmpeg filters, applied in order. Kept minimal on purpose",
    )

    # Read-time: fitted per track, applied on load, never written to disk.
    read_transforms: list[str] = Field(
        default_factory=lambda: ["gain"],
        description="Read-time transforms from craig_stt.audio.transforms, applied in order",
    )
    normalize: Literal["none", "percentile"] = Field(
        default="percentile",
        description="How the read-time gain transform picks its level; 'none' makes it a no-op",
    )
    normalize_target_dbfs: float = -3.0
    normalize_percentile: float = Field(default=99.5, description="Percentile of |sample| used as the reference level")
    normalize_max_gain_db: float = 30.0
    decode_workers: int = Field(default=4, description="Concurrent ffmpeg decodes; tracks are independent")


class VadSettings(BaseModel):
    """Silero VAD, as bundled with faster-whisper."""

    enabled: bool = True
    threshold: float = 0.5
    neg_threshold: float | None = None
    min_speech_duration_ms: int = 250
    min_silence_duration_ms: int = 700
    max_speech_duration_s: float = 28.0
    speech_pad_ms: int = 200
    min_track_speech_s: float = Field(default=1.0, description="Tracks with less detected speech than this are skipped")
    workers: int = Field(
        default=2,
        description="Concurrent VAD workers. Each holds ~3x a track in RAM, so this is lower than decode_workers",
    )

    def to_options(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "neg_threshold": self.neg_threshold,
            "min_speech_duration_ms": self.min_speech_duration_ms,
            "min_silence_duration_ms": self.min_silence_duration_ms,
            "max_speech_duration_s": self.max_speech_duration_s,
            "speech_pad_ms": self.speech_pad_ms,
        }


def _read_glossary(path: Path | None, inline: str | None, setting: str) -> str | None:
    """A file wins over inline text; an empty file is the same as none.

    Missing files raise rather than falling back silently: a glossary that quietly
    did not apply looks exactly like one that did not help, and you would blame the
    biasing instead of the path.
    """
    if path is None:
        return inline
    if not path.is_file():
        raise ConfigError(f"{setting} does not exist: {path}")
    return path.read_text(encoding="utf-8").strip() or None


class SttSettings(BaseModel):
    # Strict on purpose. A misspelt nested variable — CRAIG_STT_STT__HOTWORDS_FILE
    # against a build that predates it, say — would otherwise be dropped in silence,
    # and an unbiased transcription looks exactly like a biased one that did not
    # help. The root Settings stays permissive: it shares a .env with unrelated keys.
    model_config = ConfigDict(extra="forbid")

    engine: Literal["faster-whisper"] = "faster-whisper"
    model: str = Field(default="large-v3", description="Whisper size or a CTranslate2 model directory")
    device: Literal["auto", "cuda", "cpu"] = "auto"
    device_index: int = 0
    compute_type: str = Field(default="float16", description="int8 variants are broken on Blackwell (sm_120)")
    cpu_threads: int = 0
    language: str | None = "ru"
    task: Literal["transcribe", "translate"] = "transcribe"
    beam_size: int = 5
    batch_size: int = Field(default=16, description="Batched pipeline window count per forward pass")
    temperature: list[float] = Field(default_factory=lambda: [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    condition_on_previous_text: bool = Field(
        default=False,
        description="Off by default: prevents hallucination loops carrying across a 3 h session",
    )
    word_timestamps: bool = True
    log_prob_threshold: float | None = -1.0
    no_speech_threshold: float | None = 0.6
    compression_ratio_threshold: float | None = 2.4
    initial_prompt: str | None = Field(
        default=None, description="Glossary text biasing recognition (~224 token budget)"
    )
    initial_prompt_file: Path | None = None
    hotwords: str | None = Field(
        default=None, description="Terms biased in every batch window (~224 token budget, truncated from the front)"
    )
    hotwords_file: Path | None = None
    workers: int = Field(
        default=1, description="Concurrent tracks. Batching already saturates one GPU; raise only if measured"
    )
    local_files_only: bool = Field(default=False, description="Never reach the network; requires a warm cache")

    @field_validator("initial_prompt_file", "hotwords_file", mode="after")
    @classmethod
    def _resolve_prompt_file(cls, v: Path | None) -> Path | None:
        return v.expanduser() if v is not None else None

    #: Each glossary is read from disk once per settings object. Two callers ask for
    #: them — the engine, once, at construction; and the transcription-cache
    #: fingerprint, once per track. Re-reading meant a file edited during a long run
    #: fingerprinted later tracks with text they had not been transcribed with, so a
    #: subsequent run hit the cache on a transcript produced from different terms.
    _resolved: dict[str, str | None] = PrivateAttr(default_factory=dict)

    def resolved_initial_prompt(self) -> str | None:
        if "initial_prompt" not in self._resolved:
            self._resolved["initial_prompt"] = _read_glossary(
                self.initial_prompt_file, self.initial_prompt, "stt.initial_prompt_file"
            )
        return self._resolved["initial_prompt"]

    def resolved_hotwords(self) -> str | None:
        """Hotwords text, from the file when one is configured.

        A campaign glossary is regenerated between sessions, so pointing at a file
        is the ergonomic form — the same reason ``initial_prompt_file`` exists.
        """
        if "hotwords" not in self._resolved:
            self._resolved["hotwords"] = _read_glossary(self.hotwords_file, self.hotwords, "stt.hotwords_file")
        return self._resolved["hotwords"]


class MergeSettings(BaseModel):
    split_word_gap_s: float = Field(
        default=1.0,
        description="Re-cut engine segments at word gaps longer than this. 0 disables; requires word_timestamps",
    )
    overlap_min_s: float = Field(
        default=0.12, description="Minimum intersection before two tracks count as overlapping"
    )
    detect_bleed: bool = True
    bleed_delta_db: float = Field(
        default=9.0, description="A segment this much quieter than an overlapping track is flagged"
    )
    drop_bleed: bool = Field(default=False, description="Opt-in: omit flagged segments instead of annotating them")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CRAIG_STT_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        toml_file=(),
    )

    config_file: Path | None = Field(default=None, description="Populated by load_settings; for diagnostics only")
    cache_dir: Path = DEFAULT_CACHE_DIR
    work_dir: Path = DEFAULT_WORK_DIR
    output_dir: Path | None = None
    log_level: Literal["debug", "info", "warning", "error"] = "info"
    log_format: Literal["console", "json"] = "console"
    log_file: Path | None = Field(
        default=None,
        description="Append logs here instead of stderr; the terminal then shows only progress",
    )
    emit_speech_regions: bool = True

    craig: CraigSettings = Field(default_factory=CraigSettings)
    audio: AudioSettings = Field(default_factory=AudioSettings)
    vad: VadSettings = Field(default_factory=VadSettings)
    stt: SttSettings = Field(default_factory=SttSettings)
    merge: MergeSettings = Field(default_factory=MergeSettings)

    # Resolved once here so no consumer can accidentally mkdir a literal "~".
    @field_validator("cache_dir", "work_dir", "output_dir", "log_file", mode="after")
    @classmethod
    def _resolve_paths(cls, v: Path | None) -> Path | None:
        return v.expanduser().resolve() if v is not None else None

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Highest priority first. init_settings carries CLI overrides.
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            TomlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )


#: Searched in order, relative to the working directory. All of these are gitignored;
#: ``configs/example/config.toml`` is the template to copy from.
DEFAULT_CONFIG_NAMES = (
    "craig-stt.toml",
    "config.toml",
    "configs/config.toml",
)


def find_config_file(explicit: Path | None = None) -> Path | None:
    """Locate a TOML config: explicit flag, then the working directory, then XDG."""
    if explicit is not None:
        path = explicit.expanduser()
        if not path.is_file():
            raise ConfigError(f"config file not found: {path}")
        return path
    for name in DEFAULT_CONFIG_NAMES:
        candidate = Path.cwd() / name
        if candidate.is_file():
            return candidate
    xdg = Path("~/.config/craig-stt/config.toml").expanduser()
    return xdg if xdg.is_file() else None


def load_settings(config_file: Path | None = None, overrides: dict[str, Any] | None = None) -> Settings:
    """Build settings from all sources.

    ``overrides`` is a nested dict of CLI values (see :func:`nest_overrides`) and wins
    over everything else.
    """
    resolved = find_config_file(config_file)
    if resolved is not None:
        # Validate early: tomllib gives a far better message than a settings-source
        # failure, and a typo in a long-running command should fail immediately.
        try:
            with resolved.open("rb") as fh:
                tomllib.load(fh)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"invalid TOML in {resolved}: {exc}") from exc

    # pydantic-settings reads `toml_file` off the class at instantiation time. The CLI
    # is single-threaded and builds settings exactly once, so setting it here is safe.
    Settings.model_config["toml_file"] = (resolved,) if resolved else ()
    init: dict[str, Any] = dict(overrides or {})
    init["config_file"] = resolved
    return Settings(**init)


def nest_overrides(flat: dict[str, Any]) -> dict[str, Any]:
    """Turn ``{"stt.model": "large-v3"}`` into ``{"stt": {"model": "large-v3"}}``.

    ``None`` values are dropped so an unset CLI flag does not shadow config.
    """
    nested: dict[str, Any] = {}
    for dotted, value in flat.items():
        if value is None:
            continue
        parts = dotted.split(".")
        cursor = nested
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = value
    return nested
