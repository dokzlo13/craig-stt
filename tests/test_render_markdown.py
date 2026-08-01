"""The Markdown renderer script.

It is the reference consumer of the dataset, so it doubles as a check that reading
one through ``craig_stt_dataset`` is actually pleasant. Loaded by path because
``scripts/`` is not a package.

Turn-merging rules are *not* tested here any more — the script no longer implements
them. They belong to ``packages/craig-stt-dataset/tests/test_turns.py``, which is
the point of having one implementation.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from craig_stt_dataset import open_dataset

from tests.conftest import PROVENANCE

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "render_markdown.py"

RENDER_DEFAULTS = {
    "merge_gap": 1.5,
    "show_overlap": False,
    "show_bleed": True,
    "skip_bleed": False,
    "show_notes": True,
    "show_stats": True,
}


def segment(i: int, t0: float, t1: float, track: int, text: str, **extra) -> dict:
    return {"i": i, "t0": t0, "t1": t1, "track": track, "text": text, "username": extra.pop("username", None), **extra}


def render(renderer, root: Path, **overrides) -> str:
    return renderer.render(open_dataset(root), **{**RENDER_DEFAULTS, **overrides})


# ---------------------------------------------------------------------- helpers


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "00:00:00"), (61, "00:01:01"), (3661, "01:01:01"), (86399, "23:59:59")],
)
def test_timestamps_are_hms(renderer, seconds, expected):
    assert renderer.hms(seconds) == expected


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(None, "-"), (0, "-"), (65, "1:05"), (3725, "1:02:05")],
)
def test_durations_are_compact(renderer, seconds, expected):
    assert renderer.short_duration(seconds) == expected


def test_speaker_names_prefer_track_stats(renderer, dataset):
    root = dataset([segment(0, 0.0, 1.0, 1, "hi", username="someone-else")])
    ds = open_dataset(root)

    names = renderer.speaker_names(ds, list(ds.turns()))

    assert names[1] == "alice", "meta.tracks is authoritative for who a track belongs to"


def test_an_unnamed_track_is_never_given_a_name(renderer, dataset):
    meta = {"recording": {"id": "x"}, "provenance": dict(PROVENANCE)}
    root = dataset([segment(0, 0.0, 1.0, 7, "hi")], meta=meta)

    assert "track 7" in render(renderer, root)


# ---------------------------------------------------------------------- rendering


def test_renders_speakers_notes_and_header(renderer, dataset):
    root = dataset(
        [segment(0, 5.0, 6.0, 1, "hello there", username="alice")],
        notes=[{"t": 4.0, "text": "scene one"}],
    )

    document = render(renderer, root)

    assert "# Example Guild — example-voice" in document
    assert "**[00:00:05] alice**" in document
    assert "hello there" in document
    assert "> **note [00:00:04]** scene one" in document
    assert "| Track | Nickname |" in document


def test_notes_are_placed_in_time_order(renderer, dataset):
    root = dataset(
        [segment(0, 10.0, 11.0, 1, "spoken", username="alice")],
        notes=[{"t": 5.0, "text": "before"}, {"t": 50.0, "text": "after"}],
    )

    document = render(renderer, root, show_stats=False)

    assert document.index("before") < document.index("spoken") < document.index("after")


def test_overlap_is_opt_in(renderer, dataset):
    root = dataset([segment(0, 0.0, 1.0, 1, "hi", username="alice", overlap=[2])])

    assert "with bob" not in render(renderer, root, show_stats=False)
    assert "with bob" in render(renderer, root, show_stats=False, show_overlap=True)


def test_bleed_can_be_marked_or_skipped(renderer, dataset):
    root = dataset(
        [
            segment(0, 0.0, 1.0, 1, "real", username="alice"),
            segment(1, 5.0, 6.0, 2, "echo", username="bob", bleed={"suspect": True}),
        ]
    )

    marked = render(renderer, root, show_stats=False)
    skipped = render(renderer, root, show_stats=False, skip_bleed=True)

    assert "possible bleed" in marked
    assert "echo" in marked
    assert "echo" not in skipped
    assert "real" in skipped


def test_merge_gap_reaches_the_reader(renderer, dataset):
    """The script no longer merges; it must still pass the knob through."""
    root = dataset(
        [
            segment(0, 0.0, 1.0, 1, "first", username="alice"),
            segment(1, 1.2, 2.0, 1, "second", username="alice"),
        ]
    )

    assert "first second" in render(renderer, root, show_stats=False)
    assert "first second" not in render(renderer, root, show_stats=False, merge_gap=0)


def test_no_stats_omits_the_header(renderer, dataset):
    root = dataset([segment(0, 0.0, 1.0, 1, "hi", username="alice")])

    document = render(renderer, root, show_stats=False)

    assert document.startswith("## Transcript")
    assert "| Track |" not in document


def test_a_partial_capture_is_called_out(renderer, dataset):
    """A live capture is truncated by definition; a reader must not assume otherwise."""
    meta = {
        "recording": {"id": "x", "live_at_capture": True},
        "counts": {"tracks": 1, "tracks_transcribed": 1, "segments": 1},
        "provenance": dict(PROVENANCE),
    }
    root = dataset([segment(0, 0.0, 1.0, 1, "hi", username="alice")], meta=meta)

    assert "partial" in render(renderer, root)


# ------------------------------------------------------------------------ errors


def test_a_dataset_without_a_manifest_names_the_backfill(renderer, dataset):
    root = dataset([segment(0, 0.0, 1.0, 1, "hi", username="alice")], manifest=False)

    with pytest.raises(SystemExit, match="craig-stt manifest"):
        renderer.main([str(root)])


def test_a_missing_dataset_exits_with_a_message(renderer, tmp_path):
    with pytest.raises(SystemExit, match="no such dataset directory"):
        renderer.main([str(tmp_path / "absent")])


def test_writes_to_a_file_when_asked(renderer, dataset, tmp_path):
    root = dataset([segment(0, 0.0, 1.0, 1, "hi", username="alice")])
    out = tmp_path / "rendered" / "session.md"

    assert renderer.main([str(root), "-o", str(out)]) == 0
    assert "hi" in out.read_text(encoding="utf-8")
