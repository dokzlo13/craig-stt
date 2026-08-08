"""Command line interface.

    craig-stt transcribe 'https://craig.example.com/rec/<id>?key=<key>'

Global options come first (``craig-stt --log-format json transcribe ...``). Any
setting can also be supplied through the environment, e.g. ``CRAIG_STT_STT__MODEL``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import typer
from craig_stt_dataset.errors import DatasetError
from rich.table import Table

from . import __version__, report
from .config import FORMAT_NOTES, Settings, load_settings, nest_overrides
from .console import STDOUT as console
from .craig import CraigClient, RecordingSource, parse_source
from .errors import ConfigError, CraigSttError, SourceError
from .logging import close as close_logs
from .logging import configure, get_logger
from .paths import dir_size, expand, hf_dir, model_dir, pin_library_caches
from .progress import NullReporter, Reporter, RichReporter
from .roster import build_roster, resolve_ignored

app = typer.Typer(
    name="craig-stt",
    help="Turn Craig multi-track Discord recordings into machine-readable transcripts.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)
log = get_logger(__name__)


class Context:
    """Global options resolved once in the callback."""

    def __init__(self, config: Path | None, overrides: dict[str, Any]) -> None:
        self.config = config
        self.overrides = overrides
        self._settings: Settings | None = None

    @property
    def settings(self) -> Settings:
        if self._settings is None:
            settings = load_settings(self.config, nest_overrides(self.overrides))
            configure(settings.log_level, settings.log_format, settings.log_file)
            pin_library_caches(settings.cache_dir)
            self._settings = settings
        return self._settings

    def reporter(self) -> Reporter:
        # With logs in a file the terminal is free for the progress display. Raw JSON on
        # stderr is meant for machines, so no bar there.
        if self.settings.log_file is not None:
            return RichReporter()
        return NullReporter() if self.settings.log_format == "json" else RichReporter()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"craig-stt {__version__}")
        raise typer.Exit


@app.callback()
def main(
    ctx: typer.Context,
    config: Annotated[Path | None, typer.Option("--config", "-c", help="TOML config file")] = None,
    cache_dir: Annotated[Path | None, typer.Option(help="Where model weights are pinned")] = None,
    work_dir: Annotated[Path | None, typer.Option(help="Where intermediates and outputs live")] = None,
    log_level: Annotated[str | None, typer.Option(help="debug|info|warning|error")] = None,
    log_format: Annotated[str | None, typer.Option(help="console|json")] = None,
    log_file: Annotated[
        Path | None,
        typer.Option(help="Append logs here and leave the terminal showing only progress"),
    ] = None,
    _version: Annotated[
        bool | None,
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version and exit"),
    ] = None,
) -> None:
    # Reset before the subcommand runs: the flag lives on the subcommand, and a stale
    # True from a previous invocation in the same process would silently swallow the
    # next command's human output.
    report.use_json(False)
    ctx.obj = Context(
        config,
        {
            "cache_dir": cache_dir,
            "work_dir": work_dir,
            "log_level": log_level,
            "log_format": log_format,
            "log_file": log_file,
        },
    )


# ============================================================== transcribe


@app.command()
def transcribe(
    ctx: typer.Context,
    source: Annotated[str, typer.Argument(help="Craig /rec URL, /dl URL, local .zip, or extracted directory")],
    key: Annotated[str | None, typer.Option(help="Recording key, if not in the URL")] = None,
    out_dir: Annotated[
        Path | None,
        typer.Option("--out-dir", "-o", help="Deprecated: a dataset is one directory. Use --work-dir."),
    ] = None,
    model: Annotated[str | None, typer.Option(help="Whisper model (e.g. large-v3, medium)")] = None,
    language: Annotated[str | None, typer.Option(help="Spoken language code, e.g. ru")] = None,
    compute_type: Annotated[str | None, typer.Option(help="float16 (default), bfloat16, float32")] = None,
    batch_size: Annotated[int | None, typer.Option(help="Batched pipeline window count")] = None,
    workers: Annotated[int | None, typer.Option(help="Concurrent tracks on the GPU")] = None,
    initial_prompt: Annotated[str | None, typer.Option(help="Glossary text to bias recognition")] = None,
    initial_prompt_file: Annotated[Path | None, typer.Option(help="Read the glossary from a file")] = None,
    hotwords: Annotated[str | None, typer.Option(help="Terms biased in every window (see README)")] = None,
    hotwords_file: Annotated[Path | None, typer.Option(help="Read the hotword list from a file")] = None,
    craig_format: Annotated[
        str | None, typer.Option("--format", help="Craig export format (see `craig-stt formats`)")
    ] = None,
    ignore_user: Annotated[
        list[str] | None,
        typer.Option("--ignore-user", help="Exclude a participant by name or Discord ID; repeatable"),
    ] = None,
    ignore_track: Annotated[
        list[int] | None, typer.Option("--ignore-track", help="Exclude a track by number; repeatable")
    ] = None,
    ignore_bots: Annotated[
        bool | None,
        typer.Option("--ignore-bots/--no-ignore-bots", help="Exclude accounts Discord marks as bots"),
    ] = None,
    filters: Annotated[
        str | None, typer.Option(help="Comma-separated decode-time filters, or 'none' (see `craig-stt filters`)")
    ] = None,
    read_transforms: Annotated[str | None, typer.Option(help="Comma-separated read-time transforms, or 'none'")] = None,
    insecure: Annotated[
        bool | None, typer.Option("--insecure", help="Skip TLS verification (self-signed Craig)")
    ] = None,
    ca_bundle: Annotated[
        Path | None, typer.Option(help="PEM bundle for an internal CA; preferred over --insecure")
    ] = None,
    drop_bleed: Annotated[bool | None, typer.Option(help="Omit segments flagged as microphone bleed")] = None,
    force: Annotated[bool, typer.Option("--force", help="Redo extraction, decoding and transcription")] = False,
    recook: Annotated[bool, typer.Option("--recook", help="Ask Craig for a fresh export even if one exists")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Prepare and run VAD, then stop before the GPU")] = False,
    json_output: Annotated[
        bool, typer.Option("--json", help="Describe the written dataset as one JSON object on stdout")
    ] = False,
) -> None:
    """Fetch a recording and produce segments.jsonl + meta.json."""
    report.use_json(json_output)
    if dry_run and json_output:
        # --json reports what was persisted, and a dry run persists nothing. Emitting
        # an object with no digest and no status would describe a dataset that is not
        # there; refusing says so in the one shape the caller can read.
        raise ConfigError(
            "--json describes a dataset that was written, and --dry-run writes none. "
            "Drop one of the two: --dry-run for the human report, --json for the machine one."
        )
    if out_dir is not None:
        # Checked here rather than deep in the pipeline: the guard used to fire only
        # after acquire(), so a user passing -o cooked and downloaded the whole export
        # before being told it was unusable.
        raise ConfigError(
            "--out-dir is no longer supported: a dataset is exactly one directory, and splitting "
            "the JSON away from source/, pcm/ and stt/ produces a dataset its manifest cannot "
            "describe. Use --work-dir to choose where the recording directory is created."
        )

    context: Context = ctx.obj
    context.overrides.update(
        {
            "output_dir": out_dir,
            "craig.key": key,
            "craig.format": craig_format,
            "craig.ignore_users": ignore_user or None,
            "craig.ignore_tracks": ignore_track or None,
            "craig.ignore_bots": ignore_bots,
            "stt.model": model,
            "stt.language": language,
            "stt.compute_type": compute_type,
            "stt.batch_size": batch_size,
            "stt.workers": workers,
            "stt.initial_prompt": initial_prompt,
            "stt.initial_prompt_file": initial_prompt_file,
            "stt.hotwords": hotwords,
            "stt.hotwords_file": hotwords_file,
            "merge.drop_bleed": drop_bleed,
            "audio.filters": _parse_list(filters),
            "audio.read_transforms": _parse_list(read_transforms),
            "craig.verify_tls": False if insecure else None,
            "craig.ca_bundle": ca_bundle,
        }
    )
    settings = context.settings

    from .pipeline import Pipeline

    parsed = parse_source(source, default_base_url=settings.craig.base_url, default_key=settings.craig.key)
    reporter = context.reporter()
    try:
        result = Pipeline(settings, reporter).run(parsed, force=force, recook=recook, dry_run=dry_run)
    finally:
        reporter.close()

    if json_output:
        report.emit(report.describe_dataset(result.layout.output))
    else:
        _print_summary(result)


# ==================================================================== info


@app.command()
def info(
    ctx: typer.Context,
    source: Annotated[str, typer.Argument(help="Craig /rec URL or recording ID")],
    key: Annotated[str | None, typer.Option(help="Recording key, if not in the URL")] = None,
    ignore_user: Annotated[
        list[str] | None,
        typer.Option("--ignore-user", help="Try an exclusion pattern against this roster; repeatable"),
    ] = None,
    ignore_bots: Annotated[
        bool | None,
        typer.Option("--ignore-bots/--no-ignore-bots", help="Exclude accounts Discord marks as bots"),
    ] = None,
    insecure: Annotated[
        bool | None, typer.Option("--insecure", help="Skip TLS verification (self-signed Craig)")
    ] = None,
    ca_bundle: Annotated[
        Path | None, typer.Option(help="PEM bundle for an internal CA; preferred over --insecure")
    ] = None,
    json_output: Annotated[
        bool, typer.Option("--json", help="Describe the recording as one JSON object on stdout")
    ] = False,
) -> None:
    """Show what a recording contains. Never cooks and never downloads."""
    report.use_json(json_output)
    context: Context = ctx.obj
    context.overrides.update(
        {
            "craig.key": key,
            "craig.ignore_users": ignore_user or None,
            "craig.ignore_bots": ignore_bots,
            "craig.verify_tls": False if insecure else None,
            "craig.ca_bundle": ca_bundle,
        }
    )
    settings = context.settings

    def refuse(message: str) -> Exception:
        # Typer's own usage error is what a person expects, exit code and all. A caller
        # reading stdout expects an object, and one branch of the same refusal cannot
        # be a click banner on stderr.
        return SourceError(message) if json_output else typer.BadParameter(message)

    parsed = parse_source(source, default_base_url=settings.craig.base_url, default_key=settings.craig.key)
    if not isinstance(parsed, RecordingSource):
        raise refuse("info needs a /rec URL or a recording ID")
    if not parsed.key:
        raise refuse("a recording key is required")

    with CraigClient(
        parsed.base_url,
        parsed.key,
        verify_tls=settings.craig.verify_tls,
        ca_bundle=settings.craig.ca_bundle,
        timeout_s=settings.craig.timeout_s,
    ) as client:
        recording = client.get_recording(parsed.recording_id)
        job = client.get_job(parsed.recording_id)

    # Resolving the exclusion here is the cheap way to check an ignore list: getting it
    # wrong is otherwise only visible after a multi-hour cook.
    roster = build_roster(api=recording)
    decision = resolve_ignored(
        roster,
        settings.craig.ignore_users,
        ignore_bots=settings.craig.ignore_bots,
        ignore_tracks=settings.craig.ignore_tracks,
    )
    if json_output:
        report.emit(report.describe_recording(parsed.recording_id, recording, roster, decision, job))
        return

    rec = recording.recording
    table = Table(title=f"Recording {parsed.recording_id}", show_header=False, box=None)
    table.add_row("Guild", rec.guild_name or "-")
    table.add_row("Channel", rec.channel_name or "-")
    table.add_row("Requester", rec.requester_name or "-")
    table.add_row("Started", rec.start_time or "-")
    table.add_row("Duration", f"{recording.duration:.1f}s" if recording.duration else "unknown")
    table.add_row("Live", "yes" if recording.live else "no")
    table.add_row("Tracks", str(len(recording.users)))
    table.add_row("Features", ", ".join(rec.feature_names) or "-")
    if job:
        table.add_row("Latest job", f"{job.status} ({job.options.format or '?'}) {job.output_file_name or ''}".strip())
    console.print(table)

    users = Table("Track", "User", "ID", "Excluded", title="Tracks")
    for participant in roster:
        users.add_row(
            str(participant.track),
            participant.display,
            participant.user_id or "",
            decision.tracks.get(participant.track, "").removeprefix("ignored: ") or "-",
        )
    console.print(users)
    for pattern in decision.unmatched:
        console.print(f"[yellow]nobody in this recording matches {pattern!r}[/yellow]")

    if recording.duration:
        _print_cost_estimate(recording.duration, len(recording.users) - len(decision.tracks))


# =================================================================== setup


@app.command()
def setup(
    ctx: typer.Context,
    model: Annotated[str | None, typer.Option(help="Model to fetch (defaults to the configured one)")] = None,
) -> None:
    """Pre-download model weights into the pinned cache and check the runtime."""
    context: Context = ctx.obj
    context.overrides["stt.model"] = model
    settings = context.settings

    from .audio import ffmpeg_version
    from .cuda import cuda_report
    from .stt import prepare_engine

    version = ffmpeg_version()
    if version is None:
        console.print("[red]ffmpeg not found on PATH[/red] — install it before transcribing")
        raise typer.Exit(1)
    console.print(f"ffmpeg {version}")

    report = cuda_report()
    console.print(f"CUDA devices: {report.cuda_device_count}")
    if not report.cuda_device_count and settings.stt.device != "cpu":
        console.print(
            "[yellow]no CUDA device visible; transcription will fall back to the CPU and be very slow[/yellow]"
        )

    described = prepare_engine(settings.stt, settings.cache_dir)
    console.print(f"model ready: [green]{described['model']}[/green]")
    console.print(f"  path: {described['path']}")
    console.print(f"cache: {expand(settings.cache_dir)} ({_human(dir_size(expand(settings.cache_dir)))})")


# ================================================================== doctor


@app.command()
def doctor(ctx: typer.Context) -> None:
    """Report the runtime environment and resolved configuration."""
    context: Context = ctx.obj
    settings = context.settings

    from .audio import ffmpeg_version
    from .cuda import cuda_report

    cache = expand(settings.cache_dir)
    table = Table("Item", "Value", title="craig-stt doctor", show_lines=False)
    table.add_row("version", __version__)
    table.add_row("config file", str(settings.config_file) if settings.config_file else "(none)")
    table.add_row("cache dir", f"{cache} ({_human(dir_size(cache))})")
    table.add_row("  models", f"{model_dir(cache)} ({_human(dir_size(model_dir(cache)))})")
    table.add_row("  huggingface", f"{hf_dir(cache)} ({_human(dir_size(hf_dir(cache)))})")
    table.add_row("work dir", str(expand(settings.work_dir)))
    table.add_row("ffmpeg", ffmpeg_version() or "[red]missing[/red]")

    report = cuda_report()
    table.add_row("ctranslate2", report.ctranslate2_version or "?")
    table.add_row("cuda devices", str(report.cuda_device_count))
    table.add_row("compute types", ", ".join(report.supported_compute_types) or "?")
    table.add_row("cudnn resolvable", str(report.loader_resolves_cudnn))
    table.add_row("nvidia wheels", f"{len(report.nvidia_lib_dirs)} dir(s)")
    if report.error:
        table.add_row("cuda error", f"[red]{report.error}[/red]")

    table.add_row("craig base_url", settings.craig.base_url or "(from source URL)")
    table.add_row("craig format", settings.craig.format)
    table.add_row("model", settings.stt.model)
    table.add_row("device / compute", f"{settings.stt.device} / {settings.stt.compute_type}")
    table.add_row("language", settings.stt.language or "auto")
    table.add_row("batch size / workers", f"{settings.stt.batch_size} / {settings.stt.workers}")
    table.add_row("audio filters", ", ".join(settings.audio.filters) or "none")
    table.add_row("normalize", settings.audio.normalize)
    table.add_row("vad", "on" if settings.vad.enabled else "off")
    console.print(table)

    if settings.stt.compute_type.startswith("int8"):
        console.print("[yellow]int8 compute types are broken on Blackwell (sm_120); prefer float16[/yellow]")


# ================================================================= reference


@app.command()
def manifest(
    dataset_dir: Annotated[Path, typer.Argument(help="A dataset directory written by transcribe")],
    force: Annotated[bool, typer.Option("--force", help="Overwrite an existing manifest")] = False,
) -> None:
    """Describe an existing dataset with a ``dataset.json`` manifest.

    Datasets written before manifests existed are still perfectly good datasets, and
    re-transcribing one to obtain a manifest would cost GPU hours to produce bytes
    that are already on disk. This reads what is there and writes the description.
    """
    import json

    from craig_stt_dataset.manifest import build_manifest, manifest_path, write_manifest

    target = expand(dataset_dir)
    if manifest_path(target).exists() and not force:
        console.print(f"[yellow]{manifest_path(target)} already exists; pass --force to overwrite[/yellow]")
        raise typer.Exit(1)

    meta_file = target / "meta.json"
    if not meta_file.exists():
        console.print(f"[red]{target} does not look like a dataset: no meta.json[/red]")
        raise typer.Exit(1)

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    recording = meta.get("recording", {})
    recording_id = recording.get("id") or target.name
    produced_by = {"tool": "craig-stt", "version": meta.get("provenance", {}).get("craig_stt_version", __version__)}

    # Newest, not first: a re-cook leaves the previous <jobid>.zip in place, and
    # lexicographic order would describe the superseded export.
    archives = sorted((target / "source").glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    archives = archives if (target / "source").is_dir() else []

    built = build_manifest(
        target,
        recording_id=recording_id,
        produced_by=produced_by,
        status="partial" if recording.get("live_at_capture") else "complete",
        archive=archives[0] if archives else None,
    )
    path = write_manifest(target, built)

    table = Table("Role", "Path", "Size", "Records", title=f"manifest {built.schema_version}")
    for entry in built.files:
        table.add_row(
            entry.role,
            entry.path,
            f"{entry.bytes:,}" if entry.bytes is not None else "-",
            str(entry.records) if entry.records is not None else "-",
        )
    console.print(table)
    console.print(f"recording [bold]{recording_id}[/bold], status [bold]{built.status}[/bold]")
    console.print(f"wrote {path}")


@app.command()
def prune(
    dataset_dir: Annotated[Path, typer.Argument(help="A dataset directory written by transcribe")],
    role: Annotated[
        list[str] | None,
        typer.Option("--role", help="Role to remove; repeatable. Default: pcm and extracted tracks."),
    ] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Report what would be freed and stop")] = False,
) -> None:
    """Delete the regenerable parts of a dataset and re-describe what is left.

    Decoded PCM dominates a dataset's size and rebuilds from the archive in minutes,
    so it is the obvious thing to reclaim once a recording is transcribed. The
    archive itself is never prunable — nothing regenerates the recording — and the
    transcription cache is left alone unless named with ``--role stt_cache``,
    because rebuilding that one means running the GPU over the session again.
    """
    from craig_stt_dataset.prune import prunable_roles
    from craig_stt_dataset.prune import prune as prune_dataset

    target = expand(dataset_dir)
    available = prunable_roles(target)
    # stt_cache is prunable — it rebuilds — but rebuilding it means running the GPU
    # over the whole recording again, where pcm/ is minutes of ffmpeg. Deleting it
    # has to be asked for by name.
    roles = role or [name for name in available if name != "stt_cache"]

    # "Regenerable from the archive" is the premise of pruning extracted tracks. When
    # the source was a local zip elsewhere on disk, the dataset has no archive of its
    # own and that premise silently fails.
    from craig_stt_dataset.manifest import read_manifest

    if "audio_extracted" in roles and read_manifest(target).file("audio_archive") is None:
        console.print(
            "[yellow]this dataset has no archive of its own, so extracted tracks cannot be regenerated from it[/yellow]"
        )
        raise typer.Exit(1)
    if not roles:
        console.print("[yellow]nothing to prune[/yellow]")
        return

    report = prune_dataset(target, roles, dry_run=dry_run)
    if report.empty:
        console.print("[yellow]nothing to prune[/yellow]")
        return

    freed = f"{report.bytes_freed / 1e9:.2f} GB" if report.bytes_freed > 1e9 else f"{report.bytes_freed / 1e6:.1f} MB"
    verb = "would free" if dry_run else "freed"
    console.print(f"{verb} [bold]{freed}[/bold] from {', '.join(report.roles)}")
    if not dry_run:
        console.print("re-running transcribe will re-decode; the transcription cache is untouched unless pruned")


@app.command()
def formats() -> None:
    """Craig export formats, and what each costs the recording node."""
    table = Table("Format", "Notes", title="Craig export formats (container=zip)")
    for name, note in FORMAT_NOTES.items():
        table.add_row(name, note)
    console.print(table)
    console.print(
        "\nCooking is [bold]sequential per track[/bold] on a self-hosted Craig: ferret only enables\n"
        "parallel cooking in dev mode. Export time therefore scales with speaker count.\n"
        "The zero-transcode 'copy' format is not available — the next-branch kitchen does\n"
        "not implement it and the API rejects it."
    )


@app.command()
def filters() -> None:
    """Available audio processing: decode-time filters and read-time transforms."""
    from .audio import describe_decode_filters, describe_read_transforms

    decode = Table("Filter", "ffmpeg", "Notes", title="Decode-time filters (audio.filters)")
    for f in describe_decode_filters():
        label = f"{f.name} [green](default)[/green]" if f.recommended else f.name
        decode.add_row(label, f.expression, f.description)
    console.print(decode)
    console.print(
        "Baked into the cached PCM: changing these invalidates it, so re-run with --force.\n"
        "The default chain is intentionally minimal — denoising can lower ASR accuracy. A/B test first.\n"
    )

    read = Table("Transform", "Notes", title="Read-time transforms (audio.read_transforms)")
    for name, description in describe_read_transforms():
        read.add_row(name, description)
    console.print(read)
    console.print(
        "Applied to samples on load and never written to disk, so they are re-tunable without\n"
        "re-decoding and leave the recorded level intact for cross-track bleed detection."
    )


# =================================================================== helpers


def _parse_list(value: str | None) -> list[str] | None:
    if value is None:
        return None
    if value.strip().lower() in ("none", ""):
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def _human(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TiB"


def _print_cost_estimate(duration_s: float, speakers: int) -> None:
    track_hours = duration_s * speakers / 3600
    console.print(
        f"\n{duration_s / 3600:.2f} h x {speakers} tracks = {track_hours:.1f} track-hours to cook and download.\n"
        "VAD drops the silent majority before the GPU sees it."
    )


def _print_summary(result: Any) -> None:  # PipelineResult, imported lazily
    meta = result.meta
    counts = meta.counts
    table = Table("Metric", "Value", title=f"Recording {meta.recording.id}", show_header=False, box=None)
    table.add_row("tracks", f"{counts.tracks_transcribed}/{counts.tracks} transcribed")
    table.add_row("audio", f"{counts.audio_s / 3600:.2f} h across all tracks")
    table.add_row("speech", f"{counts.speech_s / 3600:.2f} h detected")
    table.add_row("segments", str(counts.segments))
    table.add_row("words", str(counts.words))
    table.add_row("with overlap", str(counts.overlapping_segments))
    table.add_row("bleed suspects", str(counts.bleed_suspect_segments))
    table.add_row("wall time", f"{result.wall_s:.1f}s")
    if meta.provenance.rtf_speech:
        table.add_row("speed", f"{meta.provenance.rtf_audio:.1f}x audio, {meta.provenance.rtf_speech:.1f}x speech")
    console.print(table)
    console.print(f"\n{result.layout.segments_file}\n{result.layout.meta_file}")


def run() -> None:
    """Entry point wrapper that turns expected failures into one clean line.

    Under ``--json`` the same failures become the same one object a success would
    be, because a caller that has to distinguish "no output" from "output I could
    not parse" is back to scraping the terminal.
    """
    try:
        app()
    except (CraigSttError, DatasetError) as exc:
        if report.json_enabled():
            report.emit_error(exc)
        else:
            console.print(f"[red]error:[/red] {exc}")
        raise SystemExit(1) from exc
    except KeyboardInterrupt as exc:
        if report.json_enabled():
            report.emit_error(exc, "interrupted; finished tracks are cached, re-run to continue")
        else:
            console.print("[yellow]interrupted[/yellow] (finished tracks are cached; re-run to continue)")
        raise SystemExit(130) from None
    finally:
        close_logs()


if __name__ == "__main__":
    run()
