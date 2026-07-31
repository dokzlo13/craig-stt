"""The Markdown renderer script.

It is the reference consumer of the dataset, so it doubles as a check that the output
contract is actually usable. Loaded by path because ``scripts/`` is not a package.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "render_markdown.py"


@pytest.fixture(scope="module")
def renderer():
    spec = importlib.util.spec_from_file_location("render_markdown", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered before exec: the module's dataclasses use string annotations, and
    # dataclasses resolves them through sys.modules[cls.__module__].
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def segment(i: int, t0: float, t1: float, track: int, text: str, **extra) -> dict:
    return {"i": i, "t0": t0, "t1": t1, "track": track, "text": text, "username": extra.pop("username", None), **extra}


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


# ------------------------------------------------------------------ turn merging


def test_consecutive_same_speaker_segments_merge(renderer):
    segments = [
        segment(0, 0.0, 1.0, 1, "first part", username="alice"),
        segment(1, 1.5, 2.5, 1, "second part", username="alice"),
    ]

    turns = renderer.build_turns(segments, {1: "alice"}, merge_gap=1.5)

    assert len(turns) == 1
    assert turns[0].text == "first part second part"
    assert turns[0].t1 == 2.5


def test_a_large_gap_breaks_a_turn(renderer):
    segments = [
        segment(0, 0.0, 1.0, 1, "before", username="alice"),
        segment(1, 30.0, 31.0, 1, "after", username="alice"),
    ]

    turns = renderer.build_turns(segments, {1: "alice"}, merge_gap=1.5)

    assert [t.text for t in turns] == ["before", "after"]


def test_a_different_speaker_breaks_a_turn(renderer):
    segments = [
        segment(0, 0.0, 1.0, 1, "alice speaks", username="alice"),
        segment(1, 1.1, 2.0, 2, "bob speaks", username="bob"),
    ]

    turns = renderer.build_turns(segments, {1: "alice", 2: "bob"}, merge_gap=1.5)

    assert [t.speaker for t in turns] == ["alice", "bob"]


def test_merge_gap_zero_keeps_every_segment(renderer):
    segments = [segment(0, 0.0, 1.0, 1, "a"), segment(1, 1.1, 2.0, 1, "b")]

    assert len(renderer.build_turns(segments, {1: "alice"}, merge_gap=0)) == 2


def test_bleed_segments_do_not_merge_into_clean_ones(renderer):
    """Merging them would hide which text is suspect."""
    segments = [
        segment(0, 0.0, 1.0, 1, "clean"),
        segment(1, 1.1, 2.0, 1, "suspect", bleed={"suspect": True}),
    ]

    turns = renderer.build_turns(segments, {1: "alice"}, merge_gap=1.5)

    assert len(turns) == 2
    assert turns[1].bleed is True


def test_segments_are_ordered_by_time_regardless_of_input_order(renderer):
    segments = [segment(1, 10.0, 11.0, 1, "later"), segment(0, 0.0, 1.0, 2, "earlier")]

    turns = renderer.build_turns(segments, {1: "alice", 2: "bob"}, merge_gap=1.5)

    assert [t.text for t in turns] == ["earlier", "later"]


def test_unknown_track_falls_back_to_a_track_label(renderer):
    """Never invent a nickname."""
    turns = renderer.build_turns([segment(0, 0.0, 1.0, 7, "hi")], {}, merge_gap=1.5)

    assert turns[0].speaker == "track 7"


# ---------------------------------------------------------------------- rendering


def test_renders_speakers_notes_and_header(renderer, dataset):
    root = dataset(
        [segment(0, 5.0, 6.0, 1, "hello there", username="alice")],
        notes=[{"t": 4.0, "text": "scene one"}],
    )
    meta, segments = renderer.load_dataset(root)

    document = renderer.render(
        meta,
        segments,
        merge_gap=1.5,
        show_overlap=False,
        show_bleed=True,
        skip_bleed=False,
        show_notes=True,
        show_stats=True,
    )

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
    meta, segments = renderer.load_dataset(root)

    document = renderer.render(
        meta,
        segments,
        merge_gap=1.5,
        show_overlap=False,
        show_bleed=True,
        skip_bleed=False,
        show_notes=True,
        show_stats=False,
    )

    assert document.index("before") < document.index("spoken") < document.index("after")


def test_overlap_is_opt_in(renderer, dataset):
    root = dataset([segment(0, 0.0, 1.0, 1, "hi", username="alice", overlap=[2])])
    meta, segments = renderer.load_dataset(root)

    common = {"merge_gap": 1.5, "show_bleed": True, "skip_bleed": False, "show_notes": True, "show_stats": False}
    without = renderer.render(meta, segments, show_overlap=False, **common)
    with_overlap = renderer.render(meta, segments, show_overlap=True, **common)

    assert "with bob" not in without
    assert "with bob" in with_overlap


def test_bleed_can_be_marked_or_skipped(renderer, dataset):
    root = dataset(
        [
            segment(0, 0.0, 1.0, 1, "real", username="alice"),
            segment(1, 5.0, 6.0, 2, "echo", username="bob", bleed={"suspect": True}),
        ]
    )
    meta, segments = renderer.load_dataset(root)

    common = {"merge_gap": 1.5, "show_overlap": False, "show_notes": True, "show_stats": False}
    marked = renderer.render(meta, segments, show_bleed=True, skip_bleed=False, **common)
    skipped = renderer.render(meta, segments, show_bleed=True, skip_bleed=True, **common)

    assert "possible bleed" in marked
    assert "echo" in marked
    assert "echo" not in skipped
    assert "real" in skipped


def test_no_stats_omits_the_header(renderer, dataset):
    root = dataset([segment(0, 0.0, 1.0, 1, "hi", username="alice")])
    meta, segments = renderer.load_dataset(root)

    document = renderer.render(
        meta,
        segments,
        merge_gap=1.5,
        show_overlap=False,
        show_bleed=True,
        skip_bleed=False,
        show_notes=True,
        show_stats=False,
    )

    assert document.startswith("## Transcript")
    assert "| Track |" not in document


def test_renders_without_any_metadata(renderer, tmp_path):
    """A segments.jsonl on its own must still render."""
    path = tmp_path / "segments.jsonl"
    path.write_text('{"i":0,"t0":0.0,"t1":1.0,"track":1,"text":"hi","username":"alice"}\n', encoding="utf-8")

    meta, segments = renderer.load_dataset(path)
    document = renderer.render(
        meta,
        segments,
        merge_gap=1.5,
        show_overlap=False,
        show_bleed=True,
        skip_bleed=False,
        show_notes=True,
        show_stats=True,
    )

    assert "**[00:00:00] alice**" in document
    assert "hi" in document


def test_missing_dataset_exits_with_a_message(renderer, tmp_path):
    with pytest.raises(SystemExit, match=r"no segments\.jsonl"):
        renderer.load_dataset(tmp_path / "absent")


def test_main_writes_a_file(renderer, dataset, tmp_path):
    root = dataset([segment(0, 0.0, 1.0, 1, "hi", username="alice")])
    out = tmp_path / "out" / "session.md"

    assert renderer.main([str(root), "-o", str(out)]) == 0
    assert "hi" in out.read_text(encoding="utf-8")
