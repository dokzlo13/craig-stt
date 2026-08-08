"""Canonical dataset schemas.

These models *are* the product. Everything downstream (Markdown rendering, LLM
summarisation, timeline extraction) reads ``segments.jsonl`` plus ``meta.json`` and
nothing else, so field names here are a contract.

Deliberately raw: text is verbatim ASR output. No name mapping, no punctuation
repair, no speaker→character translation. That belongs to a separate tool.

``SCHEMA_VERSION`` is the one version number in the system: it appears in
``meta.json`` and in the manifest, and it increments only on a **breaking** change —
a rename, a removal, a retype. Adding an optional field does not bump it, because
readers accept unknown fields and fall back to documented defaults.

Every model is a **tolerant reader**: unknown fields are accepted and preserved
rather than dropped, so a dataset written by a newer producer survives a round trip
through an older consumer.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

#: On-disk format version. Bumped only for breaking changes; see the module docstring.
SCHEMA_VERSION = 1

#: Why a track carries no transcript, as a value rather than a sentence.
#:
#: ``ignored`` — the run deliberately did not transcribe it: excluded by
#: configuration, or holding less speech than the configured floor. Nothing went
#: wrong and nothing is missing that was asked for.
#:
#: ``failed`` — the run tried and could not: the track did not decode. The
#: transcript is incomplete, and the speaker is lost rather than left out.
#:
#: The pair is exhaustive by construction — a skip is either a decision or a
#: failure — which is why this is a closed set. Widening it later is a breaking
#: change and needs a schema bump like any other retype.
SkipCategory = Literal["ignored", "failed"]


class DatasetModel(BaseModel):
    """Base for everything read off disk.

    ``extra="allow"`` is the tolerant-reader half of the compatibility promise: a
    field added by a newer producer must neither raise nor be silently discarded.
    """

    model_config = ConfigDict(extra="allow")


class Note(DatasetModel):
    """A marker the recorder dropped during the session (Craig ``/note``)."""

    t: float = Field(description="Seconds from recording start")
    text: str


class WordSpan(DatasetModel):
    t0: float
    t1: float
    w: str
    p: float | None = Field(default=None, description="Word probability")


class Bleed(DatasetModel):
    """Cross-track leakage assessment for one segment.

    Set when the same utterance appears on several tracks — typically a participant
    on speakers rather than headphones. Annotated, never silently dropped.
    """

    suspect: bool
    louder_track: int | None = None
    delta_db: float | None = Field(
        default=None, description="This track's speech energy minus the loudest overlapping track's"
    )


class Segment(DatasetModel):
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


class SpeechRegion(DatasetModel):
    """A VAD-detected speech region on one track."""

    track: int
    t0: float
    t1: float


class TrackStats(DatasetModel):
    track: int
    filename: str = Field(
        default="", description="Empty when the track was excluded before the export and never reached disk"
    )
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
    skip_category: SkipCategory | None = Field(
        default=None,
        description=(
            "Structured counterpart to skip_reason. None when the track was not skipped, "
            "and on datasets written before this field existed"
        ),
    )
    skip_reason: str | None = Field(
        default=None, description="Human-readable detail for a skip. Free text: display it, never parse it"
    )


class RecordingMeta(DatasetModel):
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


class Counts(DatasetModel):
    tracks: int = 0
    tracks_transcribed: int = 0
    segments: int = 0
    words: int = 0
    speech_s: float = 0.0
    audio_s: float = 0.0
    overlapping_segments: int = 0
    bleed_suspect_segments: int = 0


class Provenance(DatasetModel):
    """Everything needed to reproduce or invalidate this dataset."""

    craig_stt_version: str
    python_version: str
    # Craig export
    craig_format: str | None = None
    craig_container: str | None = None
    dynaudnorm: bool | None = None
    # Exclusion. The excluded participants themselves appear in ``tracks`` with
    # ``skipped=True``; these record what the run was *asked* to exclude, which is what
    # you need to reproduce it.
    ignore_bots: bool | None = None
    ignore_users: list[str] | None = Field(default=None, description="Configured names or IDs to exclude")
    ignored_tracks: list[int] | None = Field(default=None, description="Track numbers actually excluded")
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


class TranscriptMeta(DatasetModel):
    schema_version: int = SCHEMA_VERSION
    recording: RecordingMeta
    tracks: list[TrackStats] = Field(default_factory=list)
    counts: Counts = Field(default_factory=Counts)
    provenance: Provenance
