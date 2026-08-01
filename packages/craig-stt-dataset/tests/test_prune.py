"""Pruning: the one write a consumer may make inside a dataset directory."""

from __future__ import annotations

import pytest
from craig_stt_dataset import open_dataset
from craig_stt_dataset.errors import DatasetError
from craig_stt_dataset.manifest import read_manifest
from craig_stt_dataset.prune import prunable_roles, prune


def test_prune_removes_the_role_and_frees_bytes(make_dataset) -> None:
    root = make_dataset(with_pcm=True)

    report = prune(root, ["pcm"])

    assert not (root / "pcm").exists()
    assert report.roles == ["pcm"]
    assert report.bytes_freed == 64


def test_prune_rewrites_the_manifest_so_verify_still_passes(make_dataset) -> None:
    """Deleting with rm would leave the manifest describing files that are gone."""
    root = make_dataset(with_pcm=True)

    prune(root, ["pcm"])

    entry = read_manifest(root).file("pcm")
    assert entry is not None
    assert entry.pruned is True
    assert entry.sha256 is None
    assert open_dataset(root, verify=True).status == "complete"


def test_a_pruned_entry_keeps_its_history(make_dataset) -> None:
    root = make_dataset(with_pcm=True)

    prune(root, ["pcm"])

    entry = read_manifest(root).file("pcm")
    assert entry is not None
    assert entry.path == "pcm", "the dataset should still be able to say what it once held"


def test_the_archive_cannot_be_pruned(make_dataset) -> None:
    """It is the recording. Nothing regenerates it."""
    root = make_dataset(with_archive=True)

    with pytest.raises(DatasetError, match="not prunable"):
        prune(root, ["audio_archive"])

    assert (root / "source").exists()


def test_segments_cannot_be_pruned(make_dataset) -> None:
    root = make_dataset()

    with pytest.raises(DatasetError, match="not prunable"):
        prune(root, ["segments"])


def test_an_unknown_role_is_refused_before_anything_is_deleted(make_dataset) -> None:
    """All-or-nothing: a typo must not half-delete a dataset."""
    root = make_dataset(with_pcm=True)

    with pytest.raises(DatasetError, match="no role 'pcmm'"):
        prune(root, ["pcm", "pcmm"])

    assert (root / "pcm").exists()


def test_dry_run_reports_without_deleting(make_dataset) -> None:
    root = make_dataset(with_pcm=True)

    report = prune(root, ["pcm"], dry_run=True)

    assert report.dry_run is True
    assert report.bytes_freed == 64
    assert (root / "pcm").exists()
    entry = read_manifest(root).file("pcm")
    assert entry is not None
    assert entry.pruned is False


def test_pruning_an_already_pruned_role_is_a_no_op(make_dataset) -> None:
    root = make_dataset(with_pcm=True)
    prune(root, ["pcm"])

    report = prune(root, ["pcm"])

    assert report.empty


def test_prunable_roles_lists_what_is_actually_there(make_dataset) -> None:
    root = make_dataset(with_pcm=True, with_archive=True)

    assert set(prunable_roles(root)) == {"pcm", "audio_extracted"}

    prune(root, ["pcm"])

    assert prunable_roles(root) == ["audio_extracted"]


def test_a_manifest_path_escaping_the_dataset_is_refused(make_dataset, tmp_path) -> None:
    """``prune`` runs rmtree over a path read from JSON. It must not leave the dataset.

    ``Path("/data") / "../outside"`` and ``Path("/data") / "/etc"`` both resolve
    outside; the second silently discards the base entirely. Either would let a
    hand-edited or corrupted manifest delete arbitrary directories.
    """
    import json

    from craig_stt_dataset.manifest import manifest_path

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious.txt").write_text("do not delete", encoding="utf-8")

    root = make_dataset(with_pcm=True)
    payload = json.loads(manifest_path(root).read_text(encoding="utf-8"))
    payload["files"].append({"role": "escape", "path": "../outside", "prunable": True})
    manifest_path(root).write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(DatasetError, match="stay inside the dataset"):
        prune(root, ["escape"])

    assert (outside / "precious.txt").exists()


@pytest.mark.parametrize("escape", ["../outside", "/etc", "a/../../b", "sub\\dir", "  ", ""])
def test_escaping_paths_are_rejected_when_the_manifest_is_read(make_dataset, escape: str) -> None:
    """Rejected at the reader, so every caller is protected, not only prune."""
    import json

    from craig_stt_dataset.manifest import manifest_path, read_manifest

    root = make_dataset()
    payload = json.loads(manifest_path(root).read_text(encoding="utf-8"))
    payload["files"].append({"role": "escape", "path": escape, "prunable": True})
    manifest_path(root).write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(DatasetError):
        read_manifest(root)


def test_the_dataset_still_reads_after_pruning(make_dataset) -> None:
    root = make_dataset(with_pcm=True, with_archive=True)

    prune(root, ["pcm", "audio_extracted"])

    ds = open_dataset(root, verify=True)
    assert len(list(ds.iter_segments())) == 2
