"""Excluding a participant, at both the points where it has to happen.

Server-side ``ignoreTracks`` saves a track's cook and download, but only covers a
``/rec`` URL that cooks a fresh export. The local filter is what makes the exclusion
true for a local zip, a ``/dl`` URL, and a completed cook job that predates it.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from craig_stt.archive import extract_archive, parse_info_txt
from craig_stt.config import Settings
from craig_stt.craig import RecordingResponse
from craig_stt.craig.types import Job
from craig_stt.errors import ConfigError
from craig_stt.paths import WorkLayout
from craig_stt.pipeline import Acquired, Pipeline
from tests.conftest import (
    ARTIFACT,
    BOT,
    BOT_DISCRIMINATOR,
    HOST,
    KEY,
    RECORDING_ID,
    SPEAKERS,
    make_info_txt,
    make_user,
)

WITH_BOT = [*SPEAKERS, BOT]


def settings_for(tmp_path: Path, **craig: object) -> Settings:
    return Settings(work_dir=tmp_path, craig={"base_url": HOST, "key": KEY, **craig})


@pytest.fixture
def acquired(tmp_path: Path, make_archive) -> Acquired:
    """A local export holding one track per participant, bot included."""
    layout = WorkLayout(tmp_path, RECORDING_ID)
    layout.ensure()
    directory = extract_archive(make_archive(speakers=WITH_BOT), layout.extracted)
    return Acquired(
        recording_id=RECORDING_ID,
        directory=directory,
        info=parse_info_txt(make_info_txt(speakers=WITH_BOT)),
    )


@pytest.fixture
def layout(tmp_path: Path) -> WorkLayout:
    return WorkLayout(tmp_path, RECORDING_ID)


def prepared_tracks(pipeline: Pipeline, acquired: Acquired, layout: WorkLayout) -> list[int]:
    from craig_stt.archive import discover_tracks

    return [track.track for track in pipeline._drop_ignored(acquired, layout, discover_tracks(acquired.directory))]


# ------------------------------------------------------------- the local filter


def test_a_named_participant_is_dropped_before_anything_decodes(tmp_path, acquired, layout):
    pipeline = Pipeline(settings_for(tmp_path, ignore_users=[BOT[1]]))

    assert prepared_tracks(pipeline, acquired, layout) == [1, 2, 3]


def test_a_participant_named_by_discord_id_is_dropped(tmp_path, acquired, layout):
    pipeline = Pipeline(settings_for(tmp_path, ignore_users=[BOT[2]]))

    assert prepared_tracks(pipeline, acquired, layout) == [1, 2, 3]


def test_nothing_is_dropped_without_a_reason(tmp_path, acquired, layout):
    pipeline = Pipeline(settings_for(tmp_path))

    assert prepared_tracks(pipeline, acquired, layout) == [1, 2, 3, BOT[0]]


def test_a_local_archive_still_excludes_a_track_the_export_kept(tmp_path, acquired, layout, recording_payload):
    """Reusing a completed cook job hands us every track; the filter is the guarantee."""
    recording_payload["users"].append(make_user(*BOT, bot=True, discriminator=BOT_DISCRIMINATOR))
    acquired.api = RecordingResponse.model_validate(recording_payload)
    pipeline = Pipeline(settings_for(tmp_path, ignore_bots=True))

    assert prepared_tracks(pipeline, acquired, layout) == [1, 2, 3]


def test_excluding_every_track_is_refused(tmp_path, acquired, layout):
    """Silently producing an empty transcript would look like a failed recording."""
    pipeline = Pipeline(settings_for(tmp_path, ignore_tracks=[1, 2, 3, BOT[0]]))

    with pytest.raises(ConfigError, match="every track"):
        prepared_tracks(pipeline, acquired, layout)


def test_artifacts_of_a_previously_transcribed_track_are_removed(tmp_path, acquired, layout):
    """An earlier run decoded and transcribed this track before it was excluded.

    build_manifest digests the pcm/ and stt/ directories whole, so leftovers would be
    published as artifacts of *this* run — a dataset advertising a speaker its
    transcript omits. The sidecars count: a surviving `.recipe` is as much a stray file
    in a digested directory as the PCM it describes.
    """
    layout.ensure()
    pcm, stt = layout.pcm_file(BOT[0]), layout.stt_file(BOT[0])
    pcm.write_bytes(b"\x00" * 64)
    pcm.with_suffix(pcm.suffix + ".recipe").write_text("{}", encoding="utf-8")
    stt.write_text("{}", encoding="utf-8")
    pipeline = Pipeline(settings_for(tmp_path, ignore_users=[BOT[1]]))

    prepared_tracks(pipeline, acquired, layout)

    assert list(layout.pcm.iterdir()) == []
    assert list(layout.stt.iterdir()) == []


def test_artifacts_of_a_kept_track_survive(tmp_path, acquired, layout):
    layout.ensure()
    layout.pcm_file(1).write_bytes(b"\x00" * 64)
    pipeline = Pipeline(settings_for(tmp_path, ignore_users=[BOT[1]]))

    prepared_tracks(pipeline, acquired, layout)

    assert layout.pcm_file(1).exists()


# --------------------------------------------------------------- what meta says


def test_an_excluded_track_is_recorded_as_skipped(tmp_path, acquired, layout):
    """A consumer seeing tracks 1..3 cannot otherwise tell an exclusion from a loss."""
    pipeline = Pipeline(settings_for(tmp_path, ignore_users=[BOT[1]]))
    prepared_tracks(pipeline, acquired, layout)

    meta = pipeline._build_meta(acquired, [], [], started=_now(), wall_s=1.0)

    entry = next(track for track in meta.tracks if track.track == BOT[0])
    assert entry.skipped is True
    assert entry.username == BOT[1]
    assert entry.user_id == BOT[2]
    assert entry.skip_reason is not None and BOT[1] in entry.skip_reason
    assert meta.counts.tracks == len(meta.tracks)
    assert meta.counts.tracks_transcribed == 0


def test_an_excluded_track_is_categorised_as_ignored(tmp_path, acquired, layout):
    """Configuration left it out, so nothing about this recording went wrong."""
    pipeline = Pipeline(settings_for(tmp_path, ignore_users=[BOT[1]]))
    prepared_tracks(pipeline, acquired, layout)

    meta = pipeline._build_meta(acquired, [], [], started=_now(), wall_s=1.0)

    assert next(track for track in meta.tracks if track.track == BOT[0]).skip_category == "ignored"


def test_provenance_records_what_the_run_was_asked_to_exclude(tmp_path, acquired, layout):
    pipeline = Pipeline(settings_for(tmp_path, ignore_users=[BOT[1]], ignore_bots=False))
    prepared_tracks(pipeline, acquired, layout)

    provenance = pipeline._build_meta(acquired, [], [], started=_now(), wall_s=1.0).provenance

    assert provenance.ignore_users == [BOT[1]]
    assert provenance.ignored_tracks == [BOT[0]]
    assert provenance.ignore_bots is False


def _now() -> datetime:
    return datetime.now(UTC)


# ------------------------------------------------------ what reaches the kitchen


def cook_recorder(recording_payload, job_payload, *, existing: dict | None = None):
    """Handler capturing the cook body, with an optional pre-existing job.

    Stateful, because ``_resolve_job`` polls for the job it just created: a POST
    makes the completed job visible to every later GET.
    """
    bodies: list[dict] = []
    state = {"job": existing}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/job"):
            if request.method == "POST":
                bodies.append(json.loads(request.content))
                state["job"] = job_payload["job"]
                return httpx.Response(200, json=job_payload)
            if request.method == "DELETE":
                state["job"] = None
                return httpx.Response(200, json={"ok": True})
            if state["job"] is None:
                return httpx.Response(404, json={"error": "no job", "code": "no_job"})
            return httpx.Response(200, json={"job": state["job"]})
        return httpx.Response(200, json=recording_payload)

    return handler, bodies


def test_a_named_participant_becomes_a_track_number_in_the_cook_request(
    tmp_path, recording_payload, job_payload, make_client
):
    """The API takes ints; the user types a name. This is where the two meet."""
    recording_payload["users"].append(make_user(*BOT, bot=True, discriminator=BOT_DISCRIMINATOR))
    handler, bodies = cook_recorder(recording_payload, job_payload)
    pipeline = Pipeline(settings_for(tmp_path, ignore_users=[f"{BOT[1]}#{BOT_DISCRIMINATOR}"]))

    pipeline._resolve_job(make_client(handler), RECORDING_ID, recook=False, ignore={BOT[0]})

    assert bodies[0]["options"]["ignoreTracks"] == [BOT[0]]


def test_a_completed_job_that_kept_the_track_is_reused(tmp_path, recording_payload, job_payload, make_client):
    """Re-cooking a three-hour session to drop one track is not worth it: the local
    filter removes it for free."""
    handler, bodies = cook_recorder(recording_payload, job_payload, existing=job_payload["job"])
    pipeline = Pipeline(settings_for(tmp_path))

    job = pipeline._resolve_job(make_client(handler), RECORDING_ID, recook=False, ignore={BOT[0]})

    assert job.output_file_name == ARTIFACT
    assert bodies == []


def test_a_completed_job_missing_a_wanted_track_is_cooked_again(tmp_path, recording_payload, job_payload, make_client):
    """Nothing local can bring back a speaker the export never contained."""
    stale = dict(job_payload["job"])
    stale["options"] = {**stale["options"], "ignoredTracks": [2]}
    handler, bodies = cook_recorder(recording_payload, job_payload, existing=stale)
    pipeline = Pipeline(settings_for(tmp_path))

    pipeline._resolve_job(make_client(handler), RECORDING_ID, recook=False, ignore=set())

    assert bodies and bodies[0]["options"].get("ignoreTracks") is None


def test_a_completed_job_excluding_exactly_what_we_want_is_reused(
    tmp_path, recording_payload, job_payload, make_client
):
    same = dict(job_payload["job"])
    same["options"] = {**same["options"], "ignoredTracks": [BOT[0]]}
    handler, bodies = cook_recorder(recording_payload, job_payload, existing=same)
    pipeline = Pipeline(settings_for(tmp_path))

    job = pipeline._resolve_job(make_client(handler), RECORDING_ID, recook=False, ignore={BOT[0]})

    assert job.output_file_name == ARTIFACT
    assert bodies == []


def test_the_job_model_carries_ignored_tracks_back():
    """The reuse decision reads this field; a rename upstream must fail loudly here."""
    job = Job.model_validate({"id": "j", "type": "recording", "options": {"ignoredTracks": [1, 4]}})

    assert job.options.ignored_tracks == [1, 4]
