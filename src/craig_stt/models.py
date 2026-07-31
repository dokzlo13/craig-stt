"""Canonical output schemas.

These models *are* the product. Everything downstream (Markdown rendering, LLM
summarisation, timeline extraction) reads ``segments.jsonl`` plus ``meta.json`` and
nothing else, so field names here are a contract — see ``SCHEMA_VERSION``.

Deliberately raw: text is verbatim ASR output. No name mapping, no punctuation
repair, no speaker→character translation. That belongs to a separate tool.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

SCHEMA_VERSION = 1


class Note(BaseModel):
    """A marker the recorder dropped during the session (Craig ``/note``)."""

    t: float = Field(description="Seconds from recording start")
    text: str


class WordSpan(BaseModel):
    t0: float
    t1: float
    w: str
    p: float | None = Field(default=None, description="Word probability")


class Bleed(BaseModel):
    """Cross-track leakage assessment for one segment.

    Set when the same utterance appears on several tracks — typically a participant
    on speakers rather than headphones. Annotated, never silently dropped.
    """

    suspect: bool
    louder_track: int | None = None
    delta_db: float | None = Field(
        default=None, description="This track's speech energy minus the loudest overlapping track's"
    )


class Segment(BaseModel):
    """One ASR segment, timestamped against the recording's global clock."""

    i: int = Field(description="Index in global time order")
    t0: float
    t1: float
    track: int
    user_id: str | None = None
    username: str | None = None
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None
    temperature: float | None = None
    overlap: list[int] = Field(default_factory=list, description="Other tracks with speech overlapping this segment")
    bleed: Bleed | None = None
    words: list[WordSpan] | None = None


class SpeechRegion(BaseModel):
    """A VAD-detected speech region on one track."""

    track: int
    t0: float
    t1: float


class TrackStats(BaseModel):
    track: int
    filename: str
    user_id: str | None = None
    username: str | None = None
    source_duration_s: float | None = None
    pcm_duration_s: float | None = None
    gain_db: float = Field(default=0.0, description="Read-time gain applied to this track")
    measured_dbfs: float | None = Field(default=None, description="Level as recorded, before any read transform")
    speech_s: float = 0.0
    speech_ratio: float = 0.0
    speech_regions: int = 0
    segments: int = 0
    words: int = 0
    skipped: bool = False
    skip_reason: str | None = None


class RecordingMeta(BaseModel):
    id: str
    base_url: str | None = None
    guild: str | None = None
    guild_id: str | None = None
    channel: str | None = None
    channel_id: str | None = None
    requester: str | None = None
    requester_id: str | None = None
    start_time: datetime | None = None
    duration_s: float | None = None
    live_at_capture: bool = Field(
        default=False,
        description="The recording was still in progress when captured, so this transcript is partial",
    )
    notes: list[Note] = Field(default_factory=list)


class Counts(BaseModel):
    tracks: int = 0
    tracks_transcribed: int = 0
    segments: int = 0
    words: int = 0
    speech_s: float = 0.0
    audio_s: float = 0.0
    overlapping_segments: int = 0
    bleed_suspect_segments: int = 0


class Provenance(BaseModel):
    """Everything needed to reproduce or invalidate this dataset."""

    craig_stt_version: str
    python_version: str
    # Craig export
    craig_format: str | None = None
    craig_container: str | None = None
    dynaudnorm: bool | None = None
    # Audio preparation. Two subsystems: decode filters are baked into the cached PCM,
    # read transforms are applied on load and leave the file untouched.
    sample_rate: int
    decode_filters: list[str] = Field(default_factory=list)
    decode_filter_expression: str | None = None
    read_transforms: list[str] = Field(default_factory=list)
    normalize: str = "none"
    # VAD
    vad: dict[str, object] = Field(default_factory=dict)
    # Engine
    engine: str
    model: str
    device: str
    device_index: int | list[int] = 0
    compute_type: str
    language: str | None = None
    task: str = "transcribe"
    beam_size: int = 5
    batch_size: int = 8
    temperature: list[float] = Field(default_factory=list)
    condition_on_previous_text: bool = False
    word_timestamps: bool = True
    stt_workers: int = 1
    initial_prompt_chars: int | None = None
    initial_prompt_sha256: str | None = None
    hotwords: str | None = None
    # Tool versions
    ffmpeg_version: str | None = None
    faster_whisper_version: str | None = None
    ctranslate2_version: str | None = None
    # Timing
    started_at: datetime | None = None
    finished_at: datetime | None = None
    wall_s: float | None = None
    rtf_audio: float | None = Field(default=None, description="Total track audio seconds / wall seconds")
    rtf_speech: float | None = Field(default=None, description="Detected speech seconds / wall seconds")


class TranscriptMeta(BaseModel):
    schema_version: int = SCHEMA_VERSION
    recording: RecordingMeta
    tracks: list[TrackStats] = Field(default_factory=list)
    counts: Counts = Field(default_factory=Counts)
    provenance: Provenance
