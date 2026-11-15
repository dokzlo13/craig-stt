"""Ferret API response models.

Field names mirror ``@craig/types`` on the ``next`` branch. Models allow extra keys:
Craig is a moving target and an added field must not break a 3 h pipeline run.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

#: Ferret's known job states. Deliberately *not* a Literal on the model: a status added
#: upstream must not turn into a ValidationError three hours into a cook.
TERMINAL_STATUSES = frozenset({"complete", "error", "cancelled"})
ACTIVE_STATUSES = frozenset({"queued", "running"})


class _Lenient(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class DiscordEntity(_Lenient):
    """A guild or channel as ferret's ``cleanInfo`` reports it."""

    id: str | None = None
    name: str | None = None


class Requester(_Lenient):
    id: str | None = None
    username: str | None = None
    global_name: str | None = Field(default=None, alias="globalName")
    discriminator: str | None = None

    @property
    def label(self) -> str | None:
        return self.username or self.global_name


class RecordingInfo(_Lenient):
    """``cleanInfo`` — the recording info with the key and delete token removed.

    Ferret restructures the on-disk ``RecordingInfo``: ``guild``, ``channel`` and
    ``requester`` come back as objects and ``features`` as a list of names, which is not
    what ``@craig/types`` describes. The unions below accept either shape so an older
    instance (or a future change back) still parses; use the ``*_name`` / ``*_id``
    properties rather than the raw fields.
    """

    id: str | None = None
    guild: DiscordEntity | str | None = None
    channel: DiscordEntity | str | None = None
    requester: Requester | str | None = None
    requester_id: str | None = Field(default=None, alias="requesterId")
    start_time: str | None = Field(default=None, alias="startTime")
    expires_after: int | None = Field(default=None, alias="expiresAfter")
    autorecorded: bool | None = None
    features: list[str] | dict[str, Any] = Field(default_factory=list)

    @property
    def guild_name(self) -> str | None:
        return self.guild.name if isinstance(self.guild, DiscordEntity) else self.guild

    @property
    def guild_id(self) -> str | None:
        return self.guild.id if isinstance(self.guild, DiscordEntity) else None

    @property
    def channel_name(self) -> str | None:
        return self.channel.name if isinstance(self.channel, DiscordEntity) else self.channel

    @property
    def channel_id(self) -> str | None:
        return self.channel.id if isinstance(self.channel, DiscordEntity) else None

    @property
    def requester_name(self) -> str | None:
        return self.requester.label if isinstance(self.requester, Requester) else self.requester

    @property
    def requester_user_id(self) -> str | None:
        if isinstance(self.requester, Requester):
            return self.requester.id
        return self.requester_id

    @property
    def feature_names(self) -> list[str]:
        return list(self.features) if isinstance(self.features, list) else sorted(self.features)


class RecordingUser(_Lenient):
    id: str = ""
    track: int = 0
    username: str | None = None
    discriminator: str | None = None
    global_name: str | None = Field(default=None, alias="globalName")
    bot: bool | None = None
    unknown: bool | None = None


class RecordingResponse(_Lenient):
    recording: RecordingInfo
    users: list[RecordingUser] = Field(default_factory=list)
    duration: float | None = None
    live: bool = False


class RecordingDuration(_Lenient):
    duration: float = Field(ge=0, allow_inf_nan=False)


class JobStateTrack(_Lenient):
    progress: float = 0.0
    processing: bool | None = None
    warn: bool | None = None
    time: str | None = None


class JobState(_Lenient):
    position: int | None = None
    type: str | None = None
    file: str | None = None
    track: int | None = None
    progress: float | None = None
    time: str | None = None
    tracks: dict[int, JobStateTrack] = Field(default_factory=dict)


class JobOptions(_Lenient):
    format: str | None = None
    container: str | None = None
    dynaudnorm: bool | None = None
    parallel: bool | None = None
    ignored_tracks: list[int] | None = Field(default=None, alias="ignoredTracks")


class Job(_Lenient):
    """``MinimalJobInfo`` as returned by ferret."""

    id: str = ""
    type: str = "recording"
    status: str = "idle"
    options: JobOptions = Field(default_factory=JobOptions)
    state: JobState = Field(default_factory=JobState)
    continued: bool = False
    started_in: str | None = Field(default=None, alias="startedIn")
    output_file_name: str | None = Field(default=None, alias="outputFileName")
    output_size: int | None = Field(default=None, alias="outputSize")
    finished_at: str | int | None = Field(default=None, alias="finishedAt")

    @property
    def terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    @property
    def active(self) -> bool:
        return self.status in ACTIVE_STATUSES

    def track_progress(self, total_tracks: int | None = None) -> tuple[int, int | None]:
        """``(finished, total)`` for the cook.

        The kitchen adds a track to ``state.tracks`` only when it starts encoding it, so
        ``len(state.tracks)`` is "tracks started so far", not the total — using it as the
        denominator reports 0/1, 1/2, 2/3 … and never reaches the real count. The caller
        knows the true total from the recording's user list and passes it in; without it
        the total is unknown rather than wrong.
        """
        finished = sum(1 for track in self.state.tracks.values() if track.progress >= 100)
        return finished, total_tracks

    def describe_progress(self, total_tracks: int | None = None) -> str:
        """A one-line human summary of what the kitchen is doing."""
        bits: list[str] = [self.status]
        if self.state.type:
            bits.append(self.state.type)
        if self.state.position is not None:
            bits.append(f"queue#{self.state.position}")
        if self.state.tracks:
            finished, total = self.track_progress(total_tracks)
            bits.append(f"track {finished}/{total}" if total else f"track {finished}")
        elif self.state.progress is not None:
            bits.append(f"{self.state.progress:.0f}%")
        return " ".join(bits)


class JobEnvelope(_Lenient):
    job: Job | None = None
    stream_open: bool = Field(default=False, alias="streamOpen")
