#!/usr/bin/env python3
"""Render a craig-stt dataset as one plain Markdown document.

Deliberately dumb and deliberately separate from the pipeline: it turns a dataset
into Markdown. No LLM, no name mapping, no summarisation — this exists so a
transcript can be read and judged by eye.

It reads through ``craig_stt_dataset`` rather than parsing files itself, which is
what keeps it working when the dataset format moves and makes it the reference for
how a consumer should be written. That means it needs the project environment::

    uv run python scripts/render_markdown.py data/<recording-id> -o session.md
    uv run python scripts/render_markdown.py data/<recording-id> --overlap --merge-gap 2.5

Turn assembly comes from the package too, so the turns here are the same turns any
other consumer sees — including the IDs that generated documents cite as evidence.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from craig_stt_dataset import Dataset, Turn, open_dataset
from craig_stt_dataset.errors import DatasetError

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


def human_time(value: datetime | None) -> str:
    if value is None:
        return "-"
    return value.strftime("%Y-%m-%d %H:%M:%S %Z").strip()


# ---------------------------------------------------------------------- speakers


def speaker_names(dataset: Dataset, turns: list[Turn]) -> dict[int, str]:
    """Track number -> original Discord nickname, never invented.

    Track stats are authoritative; the turns are a fallback for a dataset whose
    metadata is thin. A track with no name anywhere renders as ``track N`` rather
    than acquiring one.
    """
    names: dict[int, str] = {}
    for speaker in dataset.speakers():
        if speaker.username:
            names[speaker.track] = speaker.username
    for turn in turns:
        if turn.track not in names and turn.username:
            names[turn.track] = turn.username
    return names


# ----------------------------------------------------------------------- render


def render_header(dataset: Dataset, turns: list[Turn]) -> list[str]:
    meta = dataset.meta
    recording = meta.recording
    counts = meta.counts

    title = " — ".join(p for p in (recording.guild, recording.channel) if p) or "Craig recording"
    lines = [f"# {title}", ""]

    facts = [
        ("Recording", recording.id or "-"),
        ("Started", human_time(recording.start_time)),
        ("Duration", short_duration(recording.duration_s)),
        ("Requester", recording.requester or "-"),
    ]
    if counts.tracks:
        facts.append(("Speakers", f"{counts.tracks_transcribed} of {counts.tracks} tracks with speech"))
        facts.append(("Speech", f"{short_duration(counts.speech_s)} across {counts.segments} segments"))
    if dataset.status == "partial":
        facts.append(("Capture", "**partial** — the recording was still in progress"))
    lines += [f"- **{label}:** {value}" for label, value in facts]
    lines.append("")

    if meta.tracks:
        lines += [
            "| Track | Nickname | Speech | Share of track | Turns |",
            "| --- | --- | --- | --- | --- |",
        ]
        turn_counts: dict[int, int] = {}
        for turn in turns:
            turn_counts[turn.track] = turn_counts.get(turn.track, 0) + 1
        for track in meta.tracks:
            nickname = track.username or f"track {track.track}"
            if track.skipped:
                nickname += " *(no speech)*"
            share = track.speech_ratio
            lines.append(
                f"| {track.track} | {nickname} | {short_duration(track.speech_s)} "
                f"| {f'{share * 100:.1f}%' if share else '-'} | {turn_counts.get(track.track, 0)} |"
            )
        lines.append("")

    provenance = meta.provenance
    lines += [
        "> Transcribed with {model} ({compute_type}), language {language}, Craig export {fmt}.".format(
            model=provenance.model or "?",
            compute_type=provenance.compute_type or "?",
            language=provenance.language or "auto",
            fmt=provenance.craig_format or "?",
        ),
        "> Verbatim ASR output — no punctuation repair, no name mapping.",
        "",
    ]
    return lines


def render(
    dataset: Dataset,
    *,
    merge_gap: float,
    show_overlap: bool,
    show_bleed: bool,
    skip_bleed: bool,
    show_notes: bool,
    show_stats: bool,
) -> str:
    # drop_bleed belongs to the reader, not to this script: suspect turns are the
    # same utterance heard on someone else's microphone, and which of the two you
    # want is a display choice.
    turns = list(dataset.turns(merge_gap_s=merge_gap, drop_bleed=skip_bleed))
    names = speaker_names(dataset, turns)

    lines: list[str] = []
    if show_stats:
        lines += render_header(dataset, turns)

    lines += ["## Transcript", ""]

    notes = sorted(dataset.meta.recording.notes, key=lambda n: n.t) if show_notes else []
    note_index = 0

    for turn in turns:
        # Craig's in-session markers are the cheapest scene-boundary signal there is,
        # so drop them into the timeline at the point they were recorded.
        while note_index < len(notes) and notes[note_index].t <= turn.t0:
            note = notes[note_index]
            lines += [f"> **note [{hms(note.t)}]** {note.text}".rstrip(), ""]
            note_index += 1

        marks = []
        if show_overlap and turn.overlap:
            others = ", ".join(sorted(names.get(t, f"track {t}") for t in turn.overlap))
            marks.append(f"with {others}")
        if show_bleed and turn.bleed_suspect:
            marks.append("possible bleed")
        suffix = f" *({'; '.join(marks)})*" if marks else ""

        speaker = names.get(turn.track, f"track {turn.track}")
        lines += [f"**[{hms(turn.t0)}] {speaker}**{suffix}", turn.text, ""]

    for note in notes[note_index:]:
        lines += [f"> **note [{hms(note.t)}]** {note.text}".rstrip(), ""]

    return "\n".join(lines).rstrip() + "\n"


# -------------------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render a craig-stt dataset as one plain Markdown document.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("dataset", type=Path, help="Dataset directory, or its dataset.json")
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

    try:
        dataset = open_dataset(args.dataset)
    except DatasetError as exc:
        # The reader's messages already name the fix — a missing manifest points at
        # `craig-stt manifest`, a too-new dataset at the upgrade command.
        raise SystemExit(f"error: {exc}") from exc

    document = render(
        dataset,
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
