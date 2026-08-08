"""``--json``: one object on stdout, on every path, and nothing else.

These are contract tests for a caller that is a program. The assertion that matters
most is not which fields are present but that ``json.loads`` gets the *whole* of
stdout: a stray summary line, a progress bar that picked the wrong stream or a
traceback would each be invisible to a human reading the terminal and fatal to a
subprocess reading the pipe.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from craig_stt import report
from craig_stt.cli import app
from craig_stt.errors import AudioError, SourceError
from tests.conftest import (
    BOT,
    BOT_DISCRIMINATOR,
    CHANNEL,
    CHANNEL_ID,
    GUILD,
    GUILD_ID,
    HOST,
    KEY,
    PROVENANCE,
    RECORDING_ID,
    REQUESTER,
    SPEAKERS,
    make_user,
)

runner = CliRunner()

SOURCE = "https://craig.example.com/rec/EXAMPLEREC01?key=testkey"


def track(number: int, nickname: str, user_id: str, **extra: Any) -> dict[str, Any]:
    return {
        "track": number,
        "filename": f"{number}-{nickname}.flac",
        "user_id": user_id,
        "username": nickname,
        "speech_s": 10.0,
        "speech_ratio": 0.25,
        "speech_regions": 2,
        "segments": 1,
        "words": 2,
        "skipped": False,
        **extra,
    }


@pytest.fixture
def written_dataset(dataset) -> Path:
    """A dataset on disk carrying one transcribed track and one skip of each kind."""
    alice, bob, carol = SPEAKERS
    meta = {
        "schema_version": 1,
        "recording": {
            "id": RECORDING_ID,
            "guild": GUILD,
            "channel": CHANNEL,
            "requester": REQUESTER,
            "duration_s": 240.0,
            "notes": [],
        },
        "tracks": [
            track(*alice),
            track(*bob, skipped=True, skip_category="ignored", skip_reason="ignored: bot account"),
            track(*carol, skipped=True, skip_category="failed", skip_reason="could not decode the track: ffmpeg"),
        ],
        "counts": {
            "tracks": 3,
            "tracks_transcribed": 1,
            "segments": 1,
            "words": 2,
            "speech_s": 10.0,
            "audio_s": 30.0,
            "overlapping_segments": 0,
            "bleed_suspect_segments": 0,
        },
        "provenance": {**PROVENANCE, "task": "transcribe", "wall_s": 12.5, "rtf_audio": 2.4, "rtf_speech": 0.8},
    }
    return dataset([{"i": 0, "t0": 0.0, "t1": 1.0, "track": 1, "text": "hi", "username": alice[1]}], meta=meta)


def patch_run(monkeypatch, dataset_dir: Path, during: Any = None) -> None:
    """Stand in for the pipeline: what ``--json`` reports is read back off disk.

    The transcription itself needs a GPU and hours of audio, and none of that changes
    the reporting contract — which is exactly the point of describing the dataset
    rather than the run. ``during`` runs inside the fake, for tests about what the
    pipeline emits while it works.
    """
    from craig_stt import pipeline as pipeline_module
    from craig_stt.paths import WorkLayout

    layout = WorkLayout(dataset_dir.parent, dataset_dir.name)

    def fake_run(self, source, *, force=False, recook=False, dry_run=False):
        from craig_stt_dataset import open_dataset

        if during is not None:
            during(self)
        return pipeline_module.PipelineResult(
            meta=open_dataset(dataset_dir).meta, segments=[], layout=layout, wall_s=12.5
        )

    monkeypatch.setattr(pipeline_module.Pipeline, "run", fake_run)


@pytest.fixture
def transcribed(monkeypatch, written_dataset: Path) -> Path:
    patch_run(monkeypatch, written_dataset)
    return written_dataset


# --------------------------------------------------------------- stdout purity


def test_transcribe_json_writes_one_object_and_nothing_else(transcribed: Path) -> None:
    result = runner.invoke(app, ["transcribe", SOURCE, "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["recording_id"] == RECORDING_ID


def test_the_json_replaces_the_human_summary_rather_than_joining_it(transcribed: Path) -> None:
    """Both on stdout would be one object plus a table, which parses as neither."""
    plain = runner.invoke(app, ["transcribe", SOURCE])
    machine = runner.invoke(app, ["transcribe", SOURCE, "--json"])

    assert "tracks" in plain.stdout and "segments" in plain.stdout
    assert json.loads(machine.stdout)


def test_logs_and_the_progress_bar_stay_off_stdout(monkeypatch, written_dataset: Path) -> None:
    """The two writers that would otherwise ruin it, exercised rather than assumed.

    structlog and the Rich live display both run for the whole of a real transcription.
    Either one on stdout leaves a consumer with an object it cannot parse, and neither
    is visible as a problem to someone watching the terminal.
    """

    def noisy(pipeline) -> None:
        from craig_stt.pipeline import log

        log.warning("excluding track", track=2, username="jukebox")
        pipeline.reporter.start_stage("transcribing", total=10)
        pipeline.reporter.advance(5, "transcribed track 1")
        pipeline.reporter.end_stage()

    patch_run(monkeypatch, written_dataset, during=noisy)

    result = runner.invoke(app, ["transcribe", SOURCE, "--json"])

    assert json.loads(result.stdout)["recording_id"] == RECORDING_ID
    assert "excluding track" in result.stderr


def test_the_human_summary_survives_a_later_json_run(transcribed: Path) -> None:
    """The flag is per invocation; a leaked one would silence the next command."""
    runner.invoke(app, ["transcribe", SOURCE, "--json"])

    plain = runner.invoke(app, ["transcribe", SOURCE])

    assert "Recording" in plain.stdout


# ------------------------------------------------------------------ the object


def test_the_object_describes_what_was_persisted(transcribed: Path) -> None:
    from craig_stt_dataset.manifest import read_manifest

    payload = json.loads(runner.invoke(app, ["transcribe", SOURCE, "--json"]).stdout)

    assert payload["dataset_dir"] == str(transcribed.resolve())
    assert Path(payload["dataset_dir"]).is_absolute()
    assert payload["segments_digest"] == read_manifest(transcribed).segments_digest
    assert payload["status"] == "complete"
    assert payload["schema_version"] == 1


def test_the_object_carries_every_count(transcribed: Path) -> None:
    from craig_stt_dataset.models import Counts

    payload = json.loads(runner.invoke(app, ["transcribe", SOURCE, "--json"]).stdout)

    assert set(payload["counts"]) == set(Counts.model_fields)
    assert payload["counts"]["tracks_transcribed"] == 1


def test_a_track_carries_its_skip_category(transcribed: Path) -> None:
    """The reason a consumer asked for this: a category instead of a sentence."""
    payload = json.loads(runner.invoke(app, ["transcribe", SOURCE, "--json"]).stdout)

    by_track = {entry["track"]: entry for entry in payload["tracks"]}
    assert by_track[1] == {
        "track": 1,
        "username": SPEAKERS[0][1],
        "user_id": SPEAKERS[0][2],
        "transcribed": True,
        "skipped": False,
        "skip_category": None,
        "skip_reason": None,
    }
    assert by_track[2]["skip_category"] == "ignored"
    assert by_track[3]["skip_category"] == "failed"
    assert [entry["transcribed"] for entry in payload["tracks"]] == [True, False, False]


def test_the_provenance_summary_names_the_run(transcribed: Path) -> None:
    payload = json.loads(runner.invoke(app, ["transcribe", SOURCE, "--json"]).stdout)

    assert payload["provenance_summary"] == {
        "model": PROVENANCE["model"],
        "language": PROVENANCE["language"],
        "task": "transcribe",
        "compute_type": PROVENANCE["compute_type"],
        "wall_s": 12.5,
        "rtf_speech": 0.8,
    }


def test_the_same_dataset_describes_identically_however_it_was_reached(transcribed: Path) -> None:
    """A fully cached re-run recomputes nothing, so it must report the same facts."""
    first = runner.invoke(app, ["transcribe", SOURCE, "--json"]).stdout

    assert runner.invoke(app, ["transcribe", SOURCE, "--json"]).stdout == first


# ------------------------------------------------------------------------- info


@pytest.fixture
def craig_api(monkeypatch, recording_payload, job_payload) -> None:
    """A Craig that answers, over MockTransport: no socket, no cook, no download."""
    from craig_stt import cli
    from craig_stt.craig import CraigClient

    recording_payload["users"].append(make_user(*BOT, bot=True, discriminator=BOT_DISCRIMINATOR))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/job"):
            return httpx.Response(200, json=job_payload)
        return httpx.Response(200, json=recording_payload)

    monkeypatch.setattr(
        cli, "CraigClient", lambda *args, **kwargs: CraigClient(HOST, KEY, transport=httpx.MockTransport(handler))
    )


def test_info_json_writes_one_object_and_nothing_else(craig_api) -> None:
    result = runner.invoke(app, ["info", SOURCE, "--json"])

    assert result.exit_code == 0
    assert json.loads(result.stdout)["recording_id"] == "EXAMPLEREC01"


def test_info_json_carries_what_the_table_shows(craig_api) -> None:
    payload = json.loads(runner.invoke(app, ["info", SOURCE, "--json"]).stdout)

    assert payload["guild"] == GUILD
    assert payload["guild_id"] == GUILD_ID
    assert payload["channel"] == CHANNEL
    assert payload["channel_id"] == CHANNEL_ID
    assert payload["requester"] == REQUESTER
    assert payload["start_time"] == "2020-01-02T03:04:05.000Z"
    assert payload["duration_s"] == 240.0
    assert payload["live"] is False
    assert payload["job"]["status"] == "complete"


def test_info_json_lists_the_roster_with_the_bot_flag(craig_api) -> None:
    payload = json.loads(runner.invoke(app, ["info", SOURCE, "--json"]).stdout)

    by_track = {entry["track"]: entry for entry in payload["tracks"]}
    assert by_track[SPEAKERS[0][0]]["username"] == SPEAKERS[0][1]
    assert by_track[SPEAKERS[0][0]]["user_id"] == SPEAKERS[0][2]
    assert by_track[SPEAKERS[0][0]]["bot"] is False
    assert by_track[BOT[0]]["bot"] is True
    assert by_track[BOT[0]]["display"] == f"{BOT[1]}#{BOT_DISCRIMINATOR}"


def test_info_json_says_who_the_current_config_would_exclude(craig_api) -> None:
    """The whole point of running info first: the ignore list, before a 3 h cook."""
    payload = json.loads(runner.invoke(app, ["info", SOURCE, "--json", "--ignore-bots"]).stdout)

    by_track = {entry["track"]: entry for entry in payload["tracks"]}
    assert by_track[BOT[0]]["excluded"] is True
    assert by_track[BOT[0]]["exclude_reason"] == "ignored: bot account"
    assert by_track[SPEAKERS[0][0]]["excluded"] is False
    assert by_track[SPEAKERS[0][0]]["exclude_reason"] is None


def test_info_json_reports_a_pattern_that_matches_nobody(craig_api) -> None:
    """A misspelt name is normal — a shared ignore list outlives one recording."""
    payload = json.loads(
        runner.invoke(app, ["info", SOURCE, "--json", "--no-ignore-bots", "--ignore-user", "nobody"]).stdout
    )

    assert payload["unmatched_ignore_patterns"] == ["nobody"]
    assert all(entry["excluded"] is False for entry in payload["tracks"])


def test_info_json_costs_only_the_tracks_that_would_be_cooked(craig_api) -> None:
    payload = json.loads(runner.invoke(app, ["info", SOURCE, "--json", "--ignore-bots"]).stdout)

    assert payload["cost_estimate"] == {
        "duration_h": round(240.0 / 3600, 4),
        "tracks": len(SPEAKERS),
        "track_hours": round(240.0 * len(SPEAKERS) / 3600, 4),
    }


def test_info_json_replaces_the_tables_rather_than_joining_them(craig_api) -> None:
    plain = runner.invoke(app, ["info", SOURCE])
    machine = runner.invoke(app, ["info", SOURCE, "--json"])

    assert "Recording" in plain.stdout and "Track" in plain.stdout
    assert json.loads(machine.stdout)


# --------------------------------------------------------------------- refusals


def test_a_dry_run_cannot_be_described(transcribed: Path) -> None:
    """It writes no dataset, and an object describing an absent one would be a lie."""
    result = runner.invoke(app, ["transcribe", SOURCE, "--json", "--dry-run"])

    assert result.exit_code != 0
    assert "writes none" in str(result.exception)


# ----------------------------------------------------------------- the failures


def test_a_failure_is_reported_as_one_json_object(monkeypatch, capsys) -> None:
    """CliRunner bypasses run(), which is where expected failures are formatted."""
    from craig_stt import cli

    def fail() -> None:
        report.use_json(True)
        raise AudioError("no track could be decoded")

    monkeypatch.setattr(cli, "app", fail)

    with pytest.raises(SystemExit) as caught:
        cli.run()

    assert caught.value.code == 1
    assert json.loads(capsys.readouterr().out) == {
        "error": {"type": "AudioError", "message": "no track could be decoded"}
    }


def test_an_interrupt_is_reported_as_one_json_object(monkeypatch, capsys) -> None:
    from craig_stt import cli

    def interrupt() -> None:
        report.use_json(True)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "app", interrupt)

    with pytest.raises(SystemExit) as caught:
        cli.run()

    assert caught.value.code == 130
    assert json.loads(capsys.readouterr().out)["error"]["type"] == "KeyboardInterrupt"


def test_a_source_info_cannot_use_is_an_object_under_the_flag_and_a_usage_error_without_it() -> None:
    """One refusal cannot be a click banner on stderr for one of its two callers."""
    download_url = "https://craig.example.com/dl/job00000000000000000000000001.flac.zip"
    machine = runner.invoke(app, ["info", download_url, "--json"])
    human = runner.invoke(app, ["info", download_url])

    # Click prints a usage banner on stderr and exits 2, which is right for a person
    # and unreadable for a caller expecting one object; run() turns the other into it.
    assert human.exit_code == 2 and "/rec URL" in human.stderr
    assert isinstance(machine.exception, SourceError) and machine.stdout == ""


def test_a_failure_stays_a_human_line_without_the_flag(monkeypatch, capsys) -> None:
    from craig_stt import cli

    def fail() -> None:
        raise AudioError("no track could be decoded")

    monkeypatch.setattr(cli, "app", fail)

    with pytest.raises(SystemExit):
        cli.run()

    assert "error:" in capsys.readouterr().out
