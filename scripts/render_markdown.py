#!/usr/bin/env python3
"""Render a craig-stt dataset as one plain Markdown document.

Deliberately dumb and deliberately separate from the pipeline: it reads
``meta.json`` + ``segments.jsonl`` and writes Markdown. No LLM, no name mapping, no
summarisation — this exists so a transcript can be read and judged by eye.

Stdlib only, so it runs without the project's virtualenv::

    python3 scripts/render_markdown.py data/<recording-id> -o session.md
    python3 scripts/render_markdown.py data/<recording-id> --overlap --merge-gap 2.5
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# ----------------------------------------------------------------------- loading


def load_dataset(target: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Accept a dataset directory or a segments.jsonl path."""
    if target.is_dir():
        meta_path, segments_path = target / "meta.json", target / "segments.jsonl"
    else:
        segments_path = target
        meta_path = target.with_name("meta.json")

    if not segments_path.is_file():
        raise SystemExit(f"error: no segments.jsonl at {segments_path}")

    meta: dict[str, Any] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        print(f"warning: no meta.json at {meta_path}; header will be minimal", file=sys.stderr)

    segments = [json.loads(line) for line in segments_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return meta, segments


# ------------------------------------------------------------------- formatting


def hms(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def short_duration(seconds: float | None) -> str:
    if not seconds:
        return "-"
    total = int(seconds)
    if total >= 3600:
        return f"{total // 3600}:{total % 3600 // 60:02d}:{total % 60:02d}"
    return f"{total // 60}:{total % 60:02d}"


def iso_to_human(value: str | None) -> str:
    if not value:
        return "-"
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).strftime("%Y-%m-%d %H:%M:%S %Z") or value
    except ValueError:
        return value


# ------------------------------------------------------------------------ turns


@dataclass
class Turn:
    """Consecutive segments from one speaker, collapsed into a readable block."""

    track: int
    speaker: str
    t0: float
    t1: float
    texts: list[str] = field(default_factory=list)
    overlap: set[int] = field(default_factory=set)
    bleed: bool = False

    @property
    def text(self) -> str:
        return " ".join(t.strip() for t in self.texts if t.strip())


def speaker_names(meta: dict[str, Any], segments: list[dict[str, Any]]) -> dict[int, str]:
    """Track number -> original Discord nickname, never invented."""
    names: dict[int, str] = {}
    for track in meta.get("tracks", []):
        if name := track.get("username"):
            names[track["track"]] = name
    for segment in segments:
        track = segment.get("track")
        if track is not None and track not in names and (name := segment.get("username")):
            names[track] = name
    return names


def build_turns(segments: list[dict[str, Any]], names: dict[int, str], merge_gap: float) -> list[Turn]:
    """Group segments into turns, merging same-speaker runs separated by small gaps.

    Turn-level output is what makes a 3 h transcript readable: it cuts the line count
    several-fold versus one block per ASR segment.
    """
    turns: list[Turn] = []
    for segment in sorted(segments, key=lambda s: (s.get("t0", 0.0), s.get("track", 0))):
        track = segment.get("track", 0)
        bleed = bool((segment.get("bleed") or {}).get("suspect"))
        current = turns[-1] if turns else None

        mergeable = (
            current is not None
            and current.track == track
            and current.bleed == bleed
            and merge_gap > 0
            and segment.get("t0", 0.0) - current.t1 <= merge_gap
        )
        if mergeable and current is not None:
            current.t1 = max(current.t1, segment.get("t1", current.t1))
            current.texts.append(segment.get("text", ""))
            current.overlap.update(segment.get("overlap") or [])
            continue

        turns.append(
            Turn(
                track=track,
                speaker=names.get(track, f"track {track}"),
                t0=segment.get("t0", 0.0),
                t1=segment.get("t1", 0.0),
                texts=[segment.get("text", "")],
                overlap=set(segment.get("overlap") or []),
                bleed=bleed,
            )
        )
    return [turn for turn in turns if turn.text]


# ----------------------------------------------------------------------- render


def render_header(meta: dict[str, Any], names: dict[int, str], turns: list[Turn]) -> list[str]:
    recording = meta.get("recording", {})
    counts = meta.get("counts", {})
    tracks = meta.get("tracks", [])

    title = " — ".join(p for p in (recording.get("guild"), recording.get("channel")) if p) or "Craig recording"
    lines = [f"# {title}", ""]

    facts = [
        ("Recording", recording.get("id", "-")),
        ("Started", iso_to_human(recording.get("start_time"))),
        ("Duration", short_duration(recording.get("duration_s"))),
        ("Requester", recording.get("requester", "-")),
    ]
    if counts:
        transcribed = counts.get("tracks_transcribed", len(names))
        total_tracks = counts.get("tracks", len(tracks))
        facts.append(("Speakers", f"{transcribed} of {total_tracks} tracks with speech"))
        facts.append(
            ("Speech", f"{short_duration(counts.get('speech_s'))} across {counts.get('segments', 0)} segments")
        )
    lines += [f"- **{label}:** {value}" for label, value in facts]
    lines.append("")

    if tracks:
        lines += [
            "| Track | Nickname | Speech | Share of track | Turns |",
            "| --- | --- | --- | --- | --- |",
        ]
        turn_counts: dict[int, int] = {}
        for turn in turns:
            turn_counts[turn.track] = turn_counts.get(turn.track, 0) + 1
        for track in tracks:
            number = track.get("track")
            nickname = track.get("username") or f"track {number}"
            if track.get("skipped"):
                nickname += " *(no speech)*"
            share = track.get("speech_ratio")
            lines.append(
                f"| {number} | {nickname} | {short_duration(track.get('speech_s'))} "
                f"| {f'{share * 100:.1f}%' if share else '-'} | {turn_counts.get(number, 0)} |"
            )
        lines.append("")

    provenance = meta.get("provenance", {})
    if provenance:
        lines += [
            "> Transcribed with {model} ({compute_type}), language {language}, Craig export {fmt}.".format(
                model=provenance.get("model", "?"),
                compute_type=provenance.get("compute_type", "?"),
                language=provenance.get("language", "auto"),
                fmt=provenance.get("craig_format", "?"),
            ),
            "> Verbatim ASR output — no punctuation repair, no name mapping.",
            "",
        ]
    return lines


def render(
    meta: dict[str, Any],
    segments: list[dict[str, Any]],
    *,
    merge_gap: float,
    show_overlap: bool,
    show_bleed: bool,
    skip_bleed: bool,
    show_notes: bool,
    show_stats: bool,
) -> str:
    names = speaker_names(meta, segments)
    turns = build_turns(segments, names, merge_gap)
    if skip_bleed:
        turns = [t for t in turns if not t.bleed]

    lines: list[str] = []
    if show_stats:
        lines += render_header(meta, names, turns)

    lines += ["## Transcript", ""]

    notes = list(meta.get("recording", {}).get("notes", [])) if show_notes else []
    notes.sort(key=lambda n: n.get("t", 0.0))
    note_index = 0

    for turn in turns:
        # Craig's in-session markers are the cheapest scene-boundary signal there is,
        # so drop them into the timeline at the point they were recorded.
        while note_index < len(notes) and notes[note_index].get("t", 0.0) <= turn.t0:
            note = notes[note_index]
            lines += [f"> **note [{hms(note.get('t', 0.0))}]** {note.get('text', '')}".rstrip(), ""]
            note_index += 1

        marks = []
        if show_overlap and turn.overlap:
            others = ", ".join(sorted(names.get(t, f"track {t}") for t in turn.overlap))
            marks.append(f"with {others}")
        if show_bleed and turn.bleed:
            marks.append("possible bleed")
        suffix = f" *({'; '.join(marks)})*" if marks else ""

        lines += [f"**[{hms(turn.t0)}] {turn.speaker}**{suffix}", turn.text, ""]

    for note in notes[note_index:]:
        lines += [f"> **note [{hms(note.get('t', 0.0))}]** {note.get('text', '')}".rstrip(), ""]

    return "\n".join(lines).rstrip() + "\n"


# -------------------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render a craig-stt dataset as one plain Markdown document.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("dataset", type=Path, help="Dataset directory, or a segments.jsonl path")
    parser.add_argument("-o", "--out", type=Path, help="Write here instead of stdout")
    parser.add_argument(
        "--merge-gap",
        type=float,
        default=1.5,
        metavar="SECONDS",
        help="Merge same-speaker segments separated by less than this; 0 keeps every segment separate",
    )
    parser.add_argument("--overlap", action="store_true", help="Note who else was speaking during each turn")
    parser.add_argument("--no-bleed", action="store_true", help="Do not mark turns suspected of microphone bleed")
    parser.add_argument("--skip-bleed", action="store_true", help="Omit turns suspected of microphone bleed entirely")
    parser.add_argument("--no-notes", action="store_true", help="Do not interleave Craig's in-session notes")
    parser.add_argument("--no-stats", action="store_true", help="Transcript only, no header or track table")
    args = parser.parse_args(argv)

    meta, segments = load_dataset(args.dataset)
    if not segments:
        print("warning: dataset contains no segments", file=sys.stderr)

    document = render(
        meta,
        segments,
        merge_gap=args.merge_gap,
        show_overlap=args.overlap,
        show_bleed=not args.no_bleed,
        skip_bleed=args.skip_bleed,
        show_notes=not args.no_notes,
        show_stats=not args.no_stats,
    )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(document, encoding="utf-8")
        print(f"wrote {args.out} ({len(document)} chars)", file=sys.stderr)
    else:
        sys.stdout.write(document)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
