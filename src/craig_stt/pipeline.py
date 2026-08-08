"""End-to-end orchestration: Craig URL in, dataset out.

Stages
------
1. **acquire** — resolve the source, cook if needed, download, extract
2. **prepare** — decode each track to 16 kHz mono PCM, normalise (parallel: tracks are
   independent ffmpeg subprocesses, so this scales with cores)
3. **detect** — VAD per track; silent tracks are dropped here and never reach the GPU
4. **transcribe** — batched Whisper per track (sequential by default; batching already
   saturates one GPU)
5. **merge** — sort into one stream, annotate overlap and bleed
6. **write** — ``segments.jsonl``, ``meta.json``, optional ``speech.jsonl``

Every stage is skip-if-done, so re-running a 3 h session after a parameter change only
repeats the work that actually changed.
"""

from __future__ import annotations

import hashlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from craig_stt_dataset.manifest import build_manifest, remove_manifest, write_manifest
from craig_stt_dataset.models import (
    Counts,
    Provenance,
    RecordingMeta,
    Segment,
    SkipCategory,
    SpeechRegion,
    TrackStats,
    TranscriptMeta,
)

from . import __version__, acquisition
from .archive import InfoTxt, TrackFile, discover_tracks, extract_archive, parse_info_txt, peek_recording_id
from .audio import (
    build_filter_expression,
    decode_to_pcm,
    detect_speech,
    ffmpeg_version,
    fit_read_chain,
    preload_vad,
    probe_duration,
    total_speech_s,
)
from .audio.pcm import PcmTrack
from .config import Settings
from .craig import CraigClient, DirectSource, LocalSource, RecordingResponse, RecordingSource, Source
from .errors import ArchiveError, AudioError, ConfigError, JobFailedError, RecordingLiveError, SourceError
from .logging import get_logger
from .merge import TrackResult, merge_tracks
from .output import write_meta, write_segments, write_speech_regions
from .paths import WorkLayout, expand
from .progress import NullReporter, Reporter
from .roster import (
    IgnoreDecision,
    IgnoredTrack,
    Participant,
    build_roster,
    describe_roster,
    resolve_ignored,
)
from .stt import cache as stt_cache
from .stt import create_engine
from .stt.base import EngineInfo, EngineSegment

log = get_logger(__name__)


@dataclass(slots=True)
class Acquired:
    """A local, extracted Craig export plus whatever metadata we could gather."""

    recording_id: str
    directory: Path
    info: InfoTxt
    api: RecordingResponse | None = None
    archive: Path | None = None
    base_url: str | None = None
    craig_format: str | None = None
    craig_container: str | None = None
    dynaudnorm: bool | None = None
    live: bool = False
    stale_cache: bool = False
    roster: list[Participant] = field(default_factory=list)
    #: Tracks excluded before cooking. ``prepare`` resolves the exclusion again against
    #: the roster the archive actually contains and replaces this with the union, because
    #: a reused cook job may predate the exclusion and a local archive never saw one.
    ignored: list[IgnoredTrack] = field(default_factory=list)
    #: Tracks that would not decode. Filled by ``prepare``; recorded in ``meta.json``
    #: rather than dropped, so a lost speaker is visible instead of simply absent.
    failed: list[FailedTrack] = field(default_factory=list)


@dataclass(slots=True)
class FailedTrack:
    """A track the pipeline could not decode.

    The counterpart of :class:`craig_stt.roster.IgnoredTrack`, and kept for the same
    reason: a consumer seeing tracks 1..3 and 5 has no way to tell a participant who
    was deliberately left out from one whose audio was lost. Both are reported as
    skipped, and ``skip_category`` says which.
    """

    track: int
    reason: str
    filename: str
    user_id: str | None = None
    username: str | None = None


@dataclass(slots=True)
class PreparedTrack:
    track: int
    source: Path
    pcm: PcmTrack
    user_id: str | None = None
    username: str | None = None
    source_duration_s: float | None = None
    gain_db: float = 0.0
    measured_dbfs: float | None = None
    regions: list[tuple[float, float]] = field(default_factory=list)
    speech_s: float = 0.0
    skipped: bool = False
    skip_category: SkipCategory | None = None
    skip_reason: str | None = None


@dataclass(slots=True)
class PipelineResult:
    meta: TranscriptMeta
    segments: list[Segment]
    layout: WorkLayout
    wall_s: float


class Pipeline:
    def __init__(self, settings: Settings, reporter: Reporter | None = None) -> None:
        self.settings = settings
        self.reporter: Reporter = reporter or NullReporter()

    # ============================================================== entry point

    def run(
        self,
        source: Source,
        *,
        force: bool = False,
        recook: bool = False,
        dry_run: bool = False,
    ) -> PipelineResult:
        started = datetime.now(UTC)
        clock = time.monotonic()

        acquired = self.acquire(source, force=force, recook=recook)
        layout = WorkLayout(self.settings.work_dir, acquired.recording_id, self.settings.output_dir)
        _require_single_directory_dataset(layout)
        layout.ensure()

        # acquire may discover that cached intermediates describe different audio
        # (a live recording that grew, or a re-cooked export).
        force = force or acquired.stale_cache
        prepared = self.prepare(acquired, layout, force=force)
        self.detect(prepared)

        if dry_run:
            log.info(
                "dry run complete, skipping transcription",
                tracks=len(prepared),
                transcribable=sum(1 for p in prepared if not p.skipped),
                speech_s=round(sum(p.speech_s for p in prepared), 1),
            )
            results = [self._empty_result(p) for p in prepared]
        else:
            results = self.transcribe(prepared, layout, force=force)

        segments = merge_tracks(results, self.settings.merge)
        wall = time.monotonic() - clock
        meta = self._build_meta(acquired, prepared, segments, started=started, wall_s=wall)

        # A dry run writes nothing: meta.json describes a transcript, and emitting one
        # with zero segments next to a real segments.jsonl would misreport the dataset.
        if not dry_run:
            self._write_outputs(layout, acquired, meta, segments, prepared)

        return PipelineResult(meta=meta, segments=segments, layout=layout, wall_s=wall)

    def _write_outputs(
        self,
        layout: WorkLayout,
        acquired: Acquired,
        meta: TranscriptMeta,
        segments: list[Segment],
        prepared: list[PreparedTrack],
    ) -> None:
        """Write the dataset: manifest gone first, manifest written last.

        The ordering is the point, and it is not obvious. Re-running overwrites
        ``segments.jsonl`` before anything else, so a failure part-way through would
        leave new segments beside a manifest still advertising the *previous*
        digest — and a consumer keying on that digest reports "nothing changed" and
        serves a stale transcript. Removing it first turns that silent staleness into
        an observable absence.
        """
        remove_manifest(layout.output)
        write_segments(layout.segments_file, segments)
        if self.settings.emit_speech_regions:
            write_speech_regions(layout.speech_file, _speech_records(prepared))
        else:
            # Turning the setting off must not leave the previous run's regions behind:
            # build_manifest describes whatever exists, so a stale speech.jsonl would be
            # digested afresh and published as an artifact of *this* run.
            layout.speech_file.unlink(missing_ok=True)
        write_meta(layout.meta_file, meta)

        manifest = build_manifest(
            layout.output,
            recording_id=meta.recording.id,
            produced_by={"tool": "craig-stt", "version": __version__},
            status="partial" if meta.recording.live_at_capture else "complete",
            archive=acquired.archive,
        )
        path = write_manifest(layout.output, manifest)
        log.info("wrote manifest", path=str(path), schema_version=manifest.schema_version, status=manifest.status)

    # ================================================================= acquire

    def acquire(self, source: Source, *, force: bool = False, recook: bool = False) -> Acquired:
        match source:
            case LocalSource():
                return self._acquire_local(source, force=force)
            case DirectSource():
                return self._acquire_direct(source, force=force)
            case RecordingSource():
                return self._acquire_recording(source, force=force, recook=recook)
        raise SourceError(f"unsupported source: {source!r}")

    def _acquire_local(self, source: LocalSource, *, force: bool) -> Acquired:
        path = source.path
        if path.is_dir():
            info = _read_info(path)
            recording_id = source.recording_id or info.recording_id or path.parent.parent.name
            return Acquired(recording_id=recording_id, directory=path, info=info)

        recording_id = source.recording_id or peek_recording_id(path) or _recording_id_from_archive(path)
        layout = WorkLayout(self.settings.work_dir, recording_id, self.settings.output_dir)
        layout.ensure()
        directory = extract_archive(path, layout.extracted, force=force)
        info = _read_info(directory)
        return Acquired(
            recording_id=info.recording_id or recording_id,
            directory=directory,
            info=info,
            archive=path,
        )

    def _acquire_direct(self, source: DirectSource, *, force: bool) -> Acquired:
        # /dl/<file> needs no key and no job: the artifact already exists. Its name is
        # the job id, so the recording id has to come out of the archive itself.
        # The artifact may already sit under a previous run's recording directory. The
        # recording id is not known yet, so look for it before re-fetching gigabytes.
        found = sorted(expand(self.settings.work_dir).glob(f"*/source/{source.filename}"))
        if found and not force:
            staged = found[0]
            log.info("artifact already downloaded", path=str(staged))
        else:
            incoming = expand(self.settings.work_dir) / ".incoming"
            incoming.mkdir(parents=True, exist_ok=True)
            staged = incoming / source.filename
            with self._client(source.base_url, None) as client:
                self._download(client, source.filename, staged, expected_size=None, force=force)

        recording_id = source.recording_id or peek_recording_id(staged) or Path(source.filename).stem.split(".")[0]
        layout = WorkLayout(self.settings.work_dir, recording_id, self.settings.output_dir)
        layout.ensure()
        dest = layout.source / source.filename
        if staged != dest:
            staged.replace(dest)

        directory = extract_archive(dest, layout.extracted, force=force)
        info = _read_info(directory)
        return Acquired(
            recording_id=info.recording_id or recording_id,
            directory=directory,
            info=info,
            archive=dest,
            base_url=source.base_url,
        )

    def _acquire_recording(self, source: RecordingSource, *, force: bool, recook: bool) -> Acquired:
        cfg = self.settings.craig
        if not source.key:
            raise SourceError("a recording key is required (append ?key=... to the URL or set craig.key)")

        with self._client(source.base_url, source.key) as client:
            recording = client.get_recording(source.recording_id)
            if recording.live and not cfg.allow_live:
                raise RecordingLiveError(
                    f"recording {source.recording_id} is still in progress; stop it first or set craig.allow_live=true"
                )

            layout = WorkLayout(self.settings.work_dir, source.recording_id, self.settings.output_dir)
            layout.ensure()
            previous = acquisition.read(layout.acquisition_file)

            # A recording that is still growing invalidates any earlier capture of it,
            # and a completed job for it is stale by construction — always cook again.
            if recording.live:
                log.warning(
                    "recording is still in progress; this export will be a partial capture",
                    recording=source.recording_id,
                )
            if previous is not None and previous.live and not recook:
                log.info("previous capture was live, requesting a fresh export")
            recook = recook or recording.live or bool(previous and previous.live)

            # Resolve exclusions before cooking: a track dropped here is a track the
            # Craig node never encodes and we never download.
            roster = build_roster(api=recording)
            decision = self._resolve_ignored(roster)
            ignored = set(decision.numbers)

            # The kitchen only reports tracks it has already started, so the true total
            # for progress has to come from the recording's user list.
            expected_tracks = sum(1 for user in recording.users if user.track not in ignored) or None
            job = self._resolve_job(
                client,
                source.recording_id,
                recook=recook,
                live=recording.live,
                total_tracks=expected_tracks,
                ignore=ignored,
            )
            if not job.output_file_name:
                raise JobFailedError(f"cook job {job.id} completed without an output file")

            current = acquisition.Acquisition(
                job_id=job.id,
                output_file_name=job.output_file_name,
                output_size=job.output_size,
                duration_s=recording.duration,
                live=recording.live,
            )
            stale, reason = acquisition.is_stale(previous, current)
            if stale:
                log.warning("discarding cached intermediates", reason=reason)
                force = True

            dest = layout.source / job.output_file_name
            self._download(client, job.output_file_name, dest, expected_size=job.output_size, force=force)

            try:
                info_text = client.get_info_text(source.recording_id)
            except Exception as exc:
                log.warning("could not fetch info.txt from the API", error=str(exc))
                info_text = None

        directory = extract_archive(dest, layout.extracted, force=force)
        info = parse_info_txt(info_text) if info_text else _read_info(directory)
        acquisition.write(layout.acquisition_file, current)
        return Acquired(
            recording_id=source.recording_id,
            directory=directory,
            info=info,
            api=recording,
            archive=dest,
            base_url=source.base_url,
            craig_format=job.options.format or cfg.format,
            craig_container=job.options.container or cfg.container,
            dynaudnorm=job.options.dynaudnorm,
            live=recording.live,
            stale_cache=stale,
            roster=roster,
            ignored=_ignored_tracks(roster, decision.tracks, {}),
        )

    def _resolve_ignored(self, roster: list[Participant], *, warn: bool = True) -> IgnoreDecision:
        cfg = self.settings.craig
        decision = resolve_ignored(
            roster,
            cfg.ignore_users,
            ignore_bots=cfg.ignore_bots,
            ignore_tracks=cfg.ignore_tracks,
        )
        if warn and decision.unmatched:
            # Not an error: a configured ignore list is shared across sessions, and a
            # participant simply not being in this one is normal. Print the roster so a
            # misspelt name is visible rather than looking like an absent user.
            log.warning(
                "ignore list named nobody in this recording",
                patterns=decision.unmatched,
                roster=describe_roster(roster),
            )
        return decision

    def _resolve_job(
        self,
        client: CraigClient,
        recording_id: str,
        *,
        recook: bool,
        live: bool = False,
        total_tracks: int | None = None,
        ignore: set[int] | None = None,
    ):
        cfg = self.settings.craig
        ignore = ignore or set()
        existing = client.get_job(recording_id)

        if existing is not None and not recook:
            if existing.status == "complete" and cfg.reuse_completed_job and not live:
                # A completed export that dropped a track this run wants is missing a
                # speaker, and no local filter can bring one back: it has to be cooked
                # again. Dropping *fewer* tracks than we want is fine — prepare()
                # filters the rest out locally, which is far cheaper than a re-cook.
                already = set(existing.options.ignored_tracks or ())
                if already <= ignore:
                    if existing.options.format and existing.options.format != cfg.format:
                        log.warning(
                            "reusing a completed job in a different format",
                            have=existing.options.format,
                            configured=cfg.format,
                        )
                    if ignore - already:
                        log.info(
                            "completed job carries tracks this run excludes; filtering them locally",
                            tracks=sorted(ignore - already),
                        )
                    log.info("reusing completed cook job", job_id=existing.id, file=existing.output_file_name)
                    return existing
                log.info(
                    "re-cooking: the completed job excludes a track this run needs",
                    job_id=existing.id,
                    job_ignored=sorted(already),
                    configured=sorted(ignore),
                )
            elif existing.active:
                log.info("waiting on the cook job already running", job_id=existing.id, status=existing.status)
                return self._wait_for_job(client, recording_id, total_tracks=total_tracks)

        if existing is not None:
            # Ferret refuses a second job while one exists, so anything we are not going to
            # reuse or wait for must be cleared first — including an errored or cancelled
            # job, which otherwise causes a `job_exists` hard stop only --recook clears.
            log.info("cancelling existing cook job", job_id=existing.id, status=existing.status)
            client.cancel_job(recording_id)

        client.create_job(
            recording_id,
            fmt=cfg.format,
            container=cfg.container,
            dynaudnorm=cfg.dynaudnorm,
            ignore_tracks=sorted(ignore) or None,
        )
        return self._wait_for_job(client, recording_id, total_tracks=total_tracks)

    def _wait_for_job(self, client: CraigClient, recording_id: str, *, total_tracks: int | None = None):
        cfg = self.settings.craig
        self.reporter.start_stage("cooking on Craig", total=total_tracks)
        last = ""
        job = None
        try:
            for job in client.poll_job(
                recording_id,
                interval_s=cfg.job_poll_interval_s,
                timeout_s=cfg.job_timeout_s,
            ):
                summary = job.describe_progress(total_tracks)
                if summary != last:
                    self.reporter.set_progress(job.track_progress(total_tracks)[0], total_tracks)
                    self.reporter.note(f"cooking: {summary}")
                    log.info("cook progress", status=job.status, detail=summary)
                    last = summary
        except KeyboardInterrupt:
            log.warning("interrupted, cancelling cook job", recording=recording_id)
            client.cancel_job(recording_id)
            raise
        finally:
            self.reporter.end_stage()

        if job is None:
            raise JobFailedError("no cook job state was returned")
        if job.status != "complete":
            raise JobFailedError(f"cook job finished as {job.status}")
        return job

    def _download(
        self,
        client: CraigClient,
        filename: str,
        dest: Path,
        *,
        expected_size: int | None,
        force: bool,
    ) -> None:
        self.reporter.start_stage(f"downloading {filename}", total=expected_size, bytes_mode=True)

        def on_progress(done: int, total: int | None) -> None:
            self.reporter.set_progress(done, total)

        try:
            client.download(filename, dest, expected_size=expected_size, on_progress=on_progress, force=force)
        finally:
            self.reporter.end_stage()

    def _client(self, base_url: str, key: str | None) -> CraigClient:
        cfg = self.settings.craig
        return CraigClient(
            base_url,
            key or cfg.key,
            verify_tls=cfg.verify_tls,
            ca_bundle=cfg.ca_bundle,
            timeout_s=cfg.timeout_s,
            download_timeout_s=cfg.download_timeout_s,
        )

    # ================================================================= prepare

    def _drop_ignored(self, acquired: Acquired, layout: WorkLayout, tracks: list[TrackFile]) -> list[TrackFile]:
        """Remove excluded tracks before anything expensive touches them.

        Resolved again here, against the roster the archive actually contains, because
        the cook-time exclusion covers only ``RecordingSource``: a local zip, a ``/dl``
        URL and a reused cook job all arrive carrying every track.
        """
        acquired.roster = build_roster(acquired.info, acquired.api, tracks)
        # The API path already warned while resolving before the cook; warning again
        # here would double every message for the same unmatched pattern.
        decision = self._resolve_ignored(acquired.roster, warn=acquired.api is None)
        reasons = {ignored.track: ignored.reason for ignored in acquired.ignored} | decision.tracks
        acquired.ignored = _ignored_tracks(acquired.roster, reasons, {t.track: t.path.name for t in tracks})
        if not reasons:
            return tracks

        kept = [track for track in tracks if track.track not in reasons]
        if not kept:
            raise ConfigError(
                "every track in this recording is excluded; check craig.ignore_users, "
                "craig.ignore_tracks and craig.ignore_bots"
            )
        for ignored in acquired.ignored:
            log.info("excluding track", track=ignored.track, username=ignored.username, reason=ignored.reason)
            # An earlier run may have decoded and transcribed this track. build_manifest
            # digests the pcm/ and stt/ directories whole, so leftovers would be
            # published as artifacts of *this* run — the trap emit_speech_regions guards
            # against, one directory over. The glob is what matters: both writers leave
            # sidecars (`.recipe`, `.part`) that unlinking the named file alone keeps.
            for path in (layout.pcm_file(ignored.track), layout.stt_file(ignored.track)):
                for stale in path.parent.glob(f"{path.name}*"):
                    stale.unlink(missing_ok=True)
        return kept

    def prepare(self, acquired: Acquired, layout: WorkLayout, *, force: bool = False) -> list[PreparedTrack]:
        tracks = self._drop_ignored(acquired, layout, discover_tracks(acquired.directory))
        identities = {p.track: (p.username, p.user_id) for p in acquired.roster}
        audio = self.settings.audio
        expression = build_filter_expression(audio.filters)
        log.info(
            "preparing tracks",
            count=len(tracks),
            sample_rate=audio.sample_rate,
            decode_filters=audio.filters or ["none"],
            read_transforms=audio.read_transforms or ["none"],
            normalize=audio.normalize,
        )

        self.reporter.start_stage("decoding tracks", total=len(tracks))
        workers = max(1, min(audio.decode_workers, len(tracks)))

        def prepare_one(track_file: TrackFile) -> PreparedTrack:
            dest = layout.pcm_file(track_file.track)
            decode_to_pcm(
                track_file.path,
                dest,
                sample_rate=audio.sample_rate,
                filter_expression=expression,
                force=force,
            )
            pcm = PcmTrack(track=track_file.track, path=dest, sample_rate=audio.sample_rate)
            pcm.read_chain = fit_read_chain(pcm, audio)
            gain_transform = pcm.read_chain.get("gain")
            identity = identities.get(track_file.track, (track_file.username, None))
            return PreparedTrack(
                track=track_file.track,
                source=track_file.path,
                pcm=pcm,
                username=identity[0] or track_file.username,
                user_id=identity[1],
                source_duration_s=probe_duration(track_file.path),
                gain_db=pcm.gain_db,
                measured_dbfs=getattr(gain_transform, "measured_dbfs", None),
            )

        def prepare_or_skip(track_file: TrackFile) -> PreparedTrack | FailedTrack:
            # A partial cook or interrupted unzip can leave one member unreadable. Losing
            # five good tracks along with it is worse than transcribing what did decode.
            try:
                return prepare_one(track_file)
            except AudioError as exc:
                log.error("skipping track: could not decode it", track=track_file.track, error=str(exc))
                identity = identities.get(track_file.track, (track_file.username, None))
                return FailedTrack(
                    track=track_file.track,
                    reason=f"could not decode the track: {exc}",
                    filename=track_file.path.name,
                    user_id=identity[1],
                    username=identity[0] or track_file.username,
                )

        failed: list[FailedTrack] = []
        try:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="decode") as pool:
                prepared = []
                for result in pool.map(prepare_or_skip, tracks):
                    if isinstance(result, FailedTrack):
                        failed.append(result)
                        continue
                    prepared.append(result)
                    self.reporter.advance(1, f"decoded track {result.track}")
        finally:
            self.reporter.end_stage()

        acquired.failed = sorted(failed, key=lambda f: f.track)
        if not prepared:
            raise AudioError("no track could be decoded")

        prepared.sort(key=lambda p: p.track)
        return prepared

    # ================================================================== detect

    def detect(self, prepared: list[PreparedTrack]) -> None:
        vad = self.settings.vad
        if not vad.enabled:
            log.warning("vad disabled: every track will be transcribed in full, which is far slower")
            for track in prepared:
                track.regions = [(0.0, track.pcm.duration_s)]
                track.speech_s = track.pcm.duration_s
            return

        options = vad.to_options()
        # Before the live display opens: importing onnxruntime prints to stderr, and a
        # writer that does not go through console.py tears the progress bar apart.
        preload_vad()
        self.reporter.start_stage("detecting speech", total=len(prepared))
        # Deliberately not decode_workers: each VAD worker holds the float32 track plus the
        # model's own padded copy and feature matrix — roughly 3x the track — whereas a
        # decode worker is an ffmpeg subprocess holding almost nothing.
        workers = max(1, min(vad.workers, len(prepared)))

        def detect_one(track: PreparedTrack) -> PreparedTrack:
            samples = track.pcm.load_float32()
            track.regions = detect_speech(samples, sample_rate=track.pcm.sample_rate, options=options)
            track.speech_s = total_speech_s(track.regions)
            if track.speech_s < vad.min_track_speech_s:
                track.skipped = True
                # A decision, not a failure: the track decoded and VAD ran: it simply
                # holds less speech than vad.min_track_speech_s asks for. Reporting it
                # as "failed" would have every quiet participant look like a lost one.
                track.skip_category = "ignored"
                track.skip_reason = f"no speech detected ({track.speech_s:.2f}s < {vad.min_track_speech_s}s)"
            return track

        try:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="vad") as pool:
                for track in pool.map(detect_one, prepared):
                    self.reporter.advance(1, f"vad track {track.track}")
        finally:
            self.reporter.end_stage()

        for track in prepared:
            log.info(
                "track speech",
                track=track.track,
                username=track.username,
                duration_s=round(track.pcm.duration_s, 1),
                speech_s=round(track.speech_s, 1),
                regions=len(track.regions),
                gain_db=round(track.gain_db, 1),
                skipped=track.skipped,
            )

    # ============================================================== transcribe

    def transcribe(
        self,
        prepared: list[PreparedTrack],
        layout: WorkLayout,
        *,
        force: bool = False,
    ) -> list[TrackResult]:
        todo = [t for t in prepared if not t.skipped]
        skipped = [t for t in prepared if t.skipped]
        for track in skipped:
            log.info("skipping track", track=track.track, reason=track.skip_reason)

        results: dict[int, TrackResult] = {t.track: self._empty_result(t) for t in skipped}
        if not todo:
            log.warning("no track contained speech; nothing to transcribe")
            return [results[t.track] for t in prepared]

        stt = self.settings.stt
        vad_options = self.settings.vad.to_options() if self.settings.vad.enabled else None
        prints = {track.track: self._fingerprint(track, vad_options) for track in todo}

        # Resolve the cache before loading the model: an entirely cached session should
        # not pay for a 3 GB checkpoint load.
        cached: dict[int, tuple[list[EngineSegment], EngineInfo]] = {}
        if not force:
            for track in todo:
                hit = stt_cache.load(layout.stt_file(track.track), prints[track.track])
                if hit is not None:
                    cached[track.track] = hit

        pending = [t for t in todo if t.track not in cached]
        for track in todo:
            if track.track in cached:
                segments = cached[track.track][0]
                results[track.track] = self._result_for(track, segments)
                log.info("reusing cached transcription", track=track.track, segments=len(segments))

        if not pending:
            log.info("all tracks already transcribed with these settings", tracks=len(todo))
            return [results[t.track] for t in prepared]

        engine = create_engine(stt, self.settings.cache_dir)
        speech_total = sum(t.speech_s for t in pending)
        workers = max(1, min(stt.workers, len(pending)))
        log.info(
            "transcribing",
            tracks=len(pending),
            cached=len(cached),
            speech_s=round(speech_total, 1),
            workers=workers,
            batch_size=stt.batch_size,
        )

        self.reporter.start_stage("transcribing", total=speech_total or None)

        def transcribe_one(track: PreparedTrack) -> TrackResult:
            samples = track.pcm.load_float32()
            # With VAD off the engine has no windows to work from and refuses anything
            # over 30 s, so supply them: whole-track coverage in encoder-sized clips.
            clips = None if vad_options else _full_coverage_clips(track.pcm.duration_s)
            segments, info = engine.transcribe(samples, vad_options=vad_options, clip_timestamps=clips)
            # Persist per track, so an interrupt keeps whatever finished.
            stt_cache.store(layout.stt_file(track.track), prints[track.track], segments, info)
            log.info(
                "track transcribed",
                track=track.track,
                username=track.username,
                segments=len(segments),
                language=info.language,
            )
            return self._result_for(track, segments)

        try:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="stt") as pool:
                for result in pool.map(transcribe_one, pending):
                    results[result.track] = result
                    done = next(t for t in pending if t.track == result.track)
                    self.reporter.advance(done.speech_s, f"transcribed track {result.track}")
        finally:
            self.reporter.end_stage()
            engine.close()

        return [results[t.track] for t in prepared]

    def _fingerprint(self, track: PreparedTrack, vad_options: dict[str, object] | None) -> str:
        audio = self.settings.audio
        return stt_cache.fingerprint(
            self.settings.stt,
            audio_digest=track.pcm.content_digest(),
            sample_rate=audio.sample_rate,
            filter_expression=build_filter_expression(audio.filters),
            read_transforms=list(audio.read_transforms),
            gain_db=track.gain_db,
            vad_options=vad_options,
        )

    def _result_for(self, track: PreparedTrack, segments: list[EngineSegment]) -> TrackResult:
        return TrackResult(
            track=track.track,
            user_id=track.user_id,
            username=track.username,
            segments=segments,
            regions=track.regions,
            pcm=track.pcm,
            gain_db=track.gain_db,
        )

    def _empty_result(self, track: PreparedTrack) -> TrackResult:
        return TrackResult(
            track=track.track,
            user_id=track.user_id,
            username=track.username,
            segments=[],
            regions=track.regions,
            pcm=track.pcm,
            gain_db=track.gain_db,
        )

    # =================================================================== output

    def _build_meta(
        self,
        acquired: Acquired,
        prepared: list[PreparedTrack],
        segments: list[Segment],
        *,
        started: datetime,
        wall_s: float,
    ) -> TranscriptMeta:
        settings = self.settings
        info = acquired.info
        api_info = acquired.api.recording if acquired.api else None

        per_track_segments: dict[int, int] = {}
        per_track_words: dict[int, int] = {}
        for segment in segments:
            per_track_segments[segment.track] = per_track_segments.get(segment.track, 0) + 1
            per_track_words[segment.track] = per_track_words.get(segment.track, 0) + len(segment.words or [])

        stats = [
            TrackStats(
                track=track.track,
                filename=track.source.name,
                user_id=track.user_id,
                username=track.username,
                source_duration_s=_round(track.source_duration_s),
                pcm_duration_s=_round(track.pcm.duration_s),
                gain_db=round(track.gain_db, 2),
                measured_dbfs=_round(track.measured_dbfs, 2),
                speech_s=round(track.speech_s, 2),
                speech_ratio=round(track.speech_s / track.pcm.duration_s, 4) if track.pcm.duration_s else 0.0,
                speech_regions=len(track.regions),
                segments=per_track_segments.get(track.track, 0),
                words=per_track_words.get(track.track, 0),
                skipped=track.skipped,
                skip_category=track.skip_category,
                skip_reason=track.skip_reason,
            )
            for track in prepared
        ]
        # An excluded track is recorded, not omitted: a consumer seeing tracks 2..7 has
        # otherwise no way to tell a deliberate exclusion from a lost participant. It
        # carries no durations because nothing decoded it, and no filename at all when
        # it was excluded before cooking and never reached the disk.
        stats += [
            TrackStats(
                track=ignored.track,
                filename=ignored.filename or "",
                user_id=ignored.user_id,
                username=ignored.username,
                skipped=True,
                skip_category="ignored",
                skip_reason=ignored.reason,
            )
            for ignored in acquired.ignored
        ]
        # The other half of the same argument: a track that would not decode is a
        # participant this dataset has lost, and saying so is the only way a consumer
        # can tell it apart from one nobody asked for.
        stats += [
            TrackStats(
                track=failure.track,
                filename=failure.filename,
                user_id=failure.user_id,
                username=failure.username,
                skipped=True,
                skip_category="failed",
                skip_reason=failure.reason,
            )
            for failure in acquired.failed
        ]
        stats.sort(key=lambda t: t.track)

        audio_s = sum(t.pcm.duration_s for t in prepared)
        speech_s = sum(t.speech_s for t in prepared)
        duration = (
            acquired.api.duration
            if acquired.api and acquired.api.duration
            else (max((t.pcm.duration_s for t in prepared), default=None))
        )

        recording = RecordingMeta(
            id=acquired.recording_id,
            base_url=acquired.base_url,
            guild=info.guild or (api_info.guild_name if api_info else None),
            guild_id=info.guild_id or (api_info.guild_id if api_info else None),
            channel=info.channel or (api_info.channel_name if api_info else None),
            channel_id=info.channel_id or (api_info.channel_id if api_info else None),
            requester=info.requester or (api_info.requester_name if api_info else None),
            requester_id=info.requester_id or (api_info.requester_user_id if api_info else None),
            start_time=info.start_time,
            duration_s=_round(duration),
            live_at_capture=acquired.live,
            notes=info.notes,
        )

        stt = settings.stt
        prompt = stt.resolved_initial_prompt()
        provenance = Provenance(
            craig_stt_version=__version__,
            python_version=sys.version.split()[0],
            craig_format=acquired.craig_format,
            craig_container=acquired.craig_container,
            dynaudnorm=acquired.dynaudnorm,
            sample_rate=settings.audio.sample_rate,
            decode_filters=list(settings.audio.filters),
            decode_filter_expression=build_filter_expression(settings.audio.filters),
            read_transforms=list(settings.audio.read_transforms),
            normalize=settings.audio.normalize,
            vad={"enabled": settings.vad.enabled, **settings.vad.to_options()},
            engine=stt.engine,
            model=stt.model,
            device=stt.device,
            device_index=stt.device_index,
            compute_type=stt.compute_type,
            language=stt.language,
            task=stt.task,
            beam_size=stt.beam_size,
            batch_size=stt.batch_size,
            temperature=list(stt.temperature),
            condition_on_previous_text=stt.condition_on_previous_text,
            word_timestamps=stt.word_timestamps,
            stt_workers=max(1, stt.workers),
            initial_prompt_chars=len(prompt) if prompt else None,
            initial_prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest() if prompt else None,
            hotwords=stt.resolved_hotwords(),
            ffmpeg_version=ffmpeg_version(),
            faster_whisper_version=_module_version("faster_whisper"),
            ctranslate2_version=_module_version("ctranslate2"),
            started_at=started,
            finished_at=datetime.now(UTC),
            wall_s=round(wall_s, 2),
            rtf_audio=round(audio_s / wall_s, 2) if wall_s > 0 else None,
            rtf_speech=round(speech_s / wall_s, 2) if wall_s > 0 else None,
            ignore_bots=settings.craig.ignore_bots,
            ignore_users=list(settings.craig.ignore_users) or None,
            ignored_tracks=[ignored.track for ignored in acquired.ignored] or None,
        )

        counts = Counts(
            tracks=len(stats),
            tracks_transcribed=sum(1 for t in prepared if not t.skipped),
            segments=len(segments),
            words=sum(len(s.words or []) for s in segments),
            speech_s=round(speech_s, 2),
            audio_s=round(audio_s, 2),
            overlapping_segments=sum(1 for s in segments if s.overlap),
            bleed_suspect_segments=sum(1 for s in segments if s.bleed and s.bleed.suspect),
        )

        return TranscriptMeta(recording=recording, tracks=stats, counts=counts, provenance=provenance)


def _full_coverage_clips(duration_s: float, window_s: float = 30.0) -> list[dict[str, float]]:
    """Whole-track coverage as encoder-sized windows, in seconds.

    faster-whisper encodes each supplied clip as exactly one 30 s window, so the clips
    must be window-sized — a single long clip would be truncated to its first 30 s.
    """
    if duration_s <= 0:
        return []
    starts = [round(index * window_s, 3) for index in range(int(duration_s // window_s) + 1)]
    return [
        {"start": start, "end": round(min(start + window_s, duration_s), 3)} for start in starts if start < duration_s
    ]


def _module_version(name: str) -> str | None:
    """Record a dependency's version without importing the whole engine stack."""
    try:
        return version(name)
    except PackageNotFoundError:  # pragma: no cover - both are hard dependencies
        return None


def _require_single_directory_dataset(layout: WorkLayout) -> None:
    """A dataset is exactly one directory.

    ``--out-dir`` would put meta.json/segments.jsonl somewhere other than the work
    root while ``source/``, ``pcm/`` and ``stt/`` stay behind — a split the manifest
    has no way to describe, and a consumer no way to detect. Refuse it rather than
    write a dataset that lies about where its own files are.
    """
    if layout.output != layout.root:
        raise ConfigError(
            "output_dir must match the work directory: a dataset is one directory, and "
            f"splitting outputs ({layout.output}) from intermediates ({layout.root}) "
            "produces a dataset whose manifest cannot describe it"
        )


def _speech_records(prepared: list[PreparedTrack]) -> list[SpeechRegion]:
    return [
        SpeechRegion(track=track.track, t0=round(t0, 3), t1=round(t1, 3))
        for track in prepared
        for t0, t1 in track.regions
    ]


def _ignored_tracks(
    roster: list[Participant],
    reasons: dict[int, str],
    filenames: dict[int, str],
) -> list[IgnoredTrack]:
    """Describe each excluded track well enough for ``meta.json`` to name the speaker."""
    known = {p.track: p for p in roster}
    ignored = []
    for track in sorted(reasons):
        participant = known.get(track)
        ignored.append(
            IgnoredTrack(
                track=track,
                reason=reasons[track],
                user_id=participant.user_id if participant else None,
                username=participant.username if participant else None,
                filename=filenames.get(track),
            )
        )
    return ignored


def _read_info(directory: Path) -> InfoTxt:
    candidate = directory / "info.txt"
    if candidate.is_file():
        return parse_info_txt(candidate.read_text(encoding="utf-8", errors="replace"))
    for nested in sorted(p for p in directory.iterdir() if p.is_dir()):
        nested_info = nested / "info.txt"
        if nested_info.is_file():
            return parse_info_txt(nested_info.read_text(encoding="utf-8", errors="replace"))
    raise ArchiveError(f"info.txt not found in {directory}")


def _recording_id_from_archive(path: Path) -> str:
    """``craig-<recordingId>-<token>.flac.zip`` -> ``<recordingId>``."""
    stem = path.name.split(".")[0]
    parts = stem.split("-")
    if parts and parts[0] == "craig" and len(parts) > 1:
        return parts[1]
    return stem


def _round(value: float | None, digits: int = 3) -> float | None:
    return round(value, digits) if value is not None else None
