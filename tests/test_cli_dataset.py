"""The dataset CLI commands: ``manifest`` and ``prune``.

``prune`` deletes files in a project whose working data includes irreplaceable
audio, so its refusals matter more than its happy path.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from craig_stt_dataset.errors import DatasetError
from craig_stt_dataset.manifest import manifest_path, read_manifest
from typer.testing import CliRunner

from craig_stt.cli import app
from craig_stt.errors import ConfigError

runner = CliRunner()


@pytest.fixture
def dataset_dir(dataset) -> Path:
    """A dataset with the bulky, regenerable parts present."""
    root = dataset([{"i": 0, "t0": 0.0, "t1": 1.0, "track": 1, "text": "hi", "username": "alice"}])
    (root / "pcm").mkdir(exist_ok=True)
    (root / "pcm" / "01.s16").write_bytes(b"\x00" * 2048)
    (root / "source" / "extracted").mkdir(parents=True, exist_ok=True)
    (root / "source" / "extracted" / "1-alice.flac").write_bytes(b"\x00" * 64)
    (root / "source" / "job00000000000000000000000001.flac.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    (root / "stt").mkdir(exist_ok=True)
    (root / "stt" / "01.json").write_text("{}", encoding="utf-8")
    manifest_path(root).unlink()
    assert runner.invoke(app, ["manifest", str(root)]).exit_code == 0
    return root


# -------------------------------------------------------------------- manifest


def test_manifest_backfills_a_dataset_that_has_none(dataset) -> None:
    root = dataset([{"i": 0, "t0": 0.0, "t1": 1.0, "track": 1, "text": "hi"}])
    manifest_path(root).unlink()

    result = runner.invoke(app, ["manifest", str(root)])

    assert result.exit_code == 0
    assert read_manifest(root).segments_digest


def test_manifest_refuses_to_overwrite_without_force(dataset_dir: Path) -> None:
    result = runner.invoke(app, ["manifest", str(dataset_dir)])

    assert result.exit_code == 1
    assert "--force" in result.output


def test_manifest_force_re_describes_changed_segments(dataset_dir: Path) -> None:
    before = read_manifest(dataset_dir).segments_digest
    (dataset_dir / "segments.jsonl").write_text(
        json.dumps({"i": 0, "t0": 0.0, "t1": 1.0, "track": 1, "text": "rewritten"}) + "\n", encoding="utf-8"
    )

    assert runner.invoke(app, ["manifest", "--force", str(dataset_dir)]).exit_code == 0
    assert read_manifest(dataset_dir).segments_digest != before


def test_manifest_rejects_a_directory_that_is_not_a_dataset(tmp_path: Path) -> None:
    result = runner.invoke(app, ["manifest", str(tmp_path)])

    assert result.exit_code == 1
    assert "meta.json" in result.output


def test_manifest_describes_the_newest_archive(dataset_dir: Path) -> None:
    """A re-cook leaves the previous zip behind; lexicographic order picks the wrong one."""
    older = dataset_dir / "source" / "job00000000000000000000000001.flac.zip"
    newer = dataset_dir / "source" / "aaa-recooked.flac.zip"
    newer.write_bytes(b"PK\x05\x06" + b"\x00" * 40)
    import os

    os.utime(older, (1, 1))

    runner.invoke(app, ["manifest", "--force", str(dataset_dir)])

    entry = read_manifest(dataset_dir).file("audio_archive")
    assert entry is not None
    assert entry.path.endswith("aaa-recooked.flac.zip")


# ------------------------------------------------------------------- transcribe


def test_out_dir_is_refused_before_anything_is_downloaded() -> None:
    """The guard used to live past acquire(), so -o cooked the export first."""
    result = runner.invoke(app, ["transcribe", "https://craig.example.com/rec/x?key=y", "-o", "/tmp/elsewhere"])

    assert result.exit_code != 0
    assert isinstance(result.exception, ConfigError)
    assert "one directory" in str(result.exception)


# ----------------------------------------------------------------------- prune


def test_prune_dry_run_deletes_nothing(dataset_dir: Path) -> None:
    result = runner.invoke(app, ["prune", str(dataset_dir), "--dry-run"])

    assert result.exit_code == 0
    assert "would free" in result.output
    assert (dataset_dir / "pcm" / "01.s16").exists()


def test_prune_removes_regenerable_roles_and_keeps_the_recording(dataset_dir: Path) -> None:
    result = runner.invoke(app, ["prune", str(dataset_dir)])

    assert result.exit_code == 0
    assert not (dataset_dir / "pcm").exists()
    assert not (dataset_dir / "source" / "extracted").exists()
    assert (dataset_dir / "source" / "job00000000000000000000000001.flac.zip").exists()


def test_prune_leaves_the_transcription_cache_alone_by_default(dataset_dir: Path) -> None:
    """It regenerates, but only by running the GPU over the whole session again."""
    runner.invoke(app, ["prune", str(dataset_dir)])

    assert (dataset_dir / "stt" / "01.json").exists()


def test_prune_takes_the_cache_when_named(dataset_dir: Path) -> None:
    assert runner.invoke(app, ["prune", str(dataset_dir), "--role", "stt_cache"]).exit_code == 0
    assert not (dataset_dir / "stt").exists()


def test_prune_refuses_the_archive(dataset_dir: Path) -> None:
    result = runner.invoke(app, ["prune", str(dataset_dir), "--role", "audio_archive"])

    assert result.exit_code != 0
    assert isinstance(result.exception, DatasetError)
    assert "not prunable" in str(result.exception)
    assert (dataset_dir / "source" / "job00000000000000000000000001.flac.zip").exists()


def test_prune_reports_an_unknown_role(dataset_dir: Path) -> None:
    result = runner.invoke(app, ["prune", str(dataset_dir), "--role", "nonsense"])

    assert result.exit_code != 0
    assert isinstance(result.exception, DatasetError)
    assert "no role" in str(result.exception)


def test_a_dataset_error_reaches_the_user_as_one_line_not_a_traceback(monkeypatch, capsys) -> None:
    """CliRunner bypasses run(), which is where expected failures are formatted.

    Without this, a DatasetError — every refusal prune can raise — would reach the
    terminal as a Rich traceback, because DatasetError is not a CraigSttError.
    """
    from craig_stt import cli

    monkeypatch.setattr(cli, "app", _raise_dataset_error)

    with pytest.raises(SystemExit) as caught:
        cli.run()

    assert caught.value.code == 1
    assert "role 'pcm' is not prunable" in capsys.readouterr().out


def _raise_dataset_error() -> None:
    raise DatasetError("role 'pcm' is not prunable")


def test_prune_refuses_extracted_audio_when_the_dataset_has_no_archive(dataset) -> None:
    """Nothing left in the dataset could regenerate the tracks."""
    root = dataset([{"i": 0, "t0": 0.0, "t1": 1.0, "track": 1, "text": "hi"}])
    (root / "source" / "extracted").mkdir(parents=True, exist_ok=True)
    (root / "source" / "extracted" / "1-alice.flac").write_bytes(b"\x00" * 64)
    manifest_path(root).unlink()
    runner.invoke(app, ["manifest", str(root)])

    result = runner.invoke(app, ["prune", str(root)])

    assert result.exit_code == 1
    assert "no archive of its own" in " ".join(result.output.split())
    assert (root / "source" / "extracted" / "1-alice.flac").exists()
