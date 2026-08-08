# craig-stt

Turn a [Craig](https://craig.chat) multi-track Discord recording into a
**machine-readable, speaker-attributed transcript dataset**.

Craig records one audio track per participant. `craig-stt` fetches an export from a
self-hosted Craig instance, transcribes each track locally with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper), and emits one
time-ordered JSONL stream of segments with exact speaker attribution.

It is a **data producer**, not a document generator: no Markdown, no name mapping, no
summarisation. A small reference renderer is included for reading transcripts by eye,
and anything richer belongs in a separate tool that consumes the dataset.

> [!WARNING]
> **This project was written largely by AI coding agents.** Code quality, consistency
> and long-term maintainability are not guaranteed. It is a working proof of concept
> that has been exercised end to end, not a hardened tool. Read the
> code before trusting it with anything that matters. Test coverage is deliberately
> partial and focused on the pieces most likely to break.

## Why per-track recording changes the problem

Craig writes each participant to their own track, all padded with silence to a common
`t = 0` (its cook pipeline ends in `wavduration <exact-duration>`). That means:

- **No diarization.** Speaker attribution is exact rather than inferred.
- **Overlapping speech is separable** — the thing that ruins single-mix transcripts
  becomes a first-class annotation.
- **Sample index `n` is the same instant on every track**, so merging is a sort.

The cost is volume: a 3-hour recording with six speakers is 18 track-hours of audio.
Voice activity detection discards the silent majority before the GPU sees any of it,
and tracks with no speech at all — common in real exports — are never transcribed.

## Requirements

- Python 3.13+ (3.14 tested)
- `ffmpeg` and `ffprobe` on `PATH`
- An NVIDIA GPU for anything beyond small experiments. CPU works but is very slow.
- A reachable Craig instance running the `next` branch (the SvelteKit "ferret" web app)
  — or just a downloaded export, which needs no server at all.

## Install

```bash
git clone https://github.com/dokzlo13/craig-stt
cd craig-stt
uv sync --extra cuda     # `cuda` adds the cuBLAS/cuDNN wheels CTranslate2 needs
uv run craig-stt setup   # pre-download model weights into the pinned cache
uv run craig-stt doctor  # verify ffmpeg, GPU, compute types, cache locations
```

`--extra cuda` is only needed when the host does not already provide cuDNN 9 and
cuBLAS 12. Those libraries are `dlopen`ed with `RTLD_GLOBAL` at first GPU use, so no
`LD_LIBRARY_PATH` juggling is required.

## Quick start

```bash
# From a Craig share link — cooks the export if needed, downloads, transcribes
craig-stt transcribe 'https://craig.example.com/rec/<id>?key=<key>'

# From a pre-cooked artifact, skipping job orchestration
craig-stt transcribe 'https://craig.example.com/dl/<file>.flac.zip'

# From a local archive or an already-extracted directory
craig-stt transcribe ./export.flac.zip

# Inspect a recording without cooking or downloading anything
craig-stt info 'https://craig.example.com/rec/<id>?key=<key>'

# Prepare and run VAD only, then stop before the GPU — checks levels and speech time
craig-stt transcribe <source> --dry-run

# Bias recognition towards names the model will not guess
craig-stt transcribe <source> --initial-prompt-file ./glossary.txt
craig-stt transcribe <source> --hotwords-file ./hotwords.txt

craig-stt formats   # Craig export formats and what each costs the recording node
craig-stt filters   # decode-time filters and read-time transforms
```

Every stage is skip-if-done, including transcription: re-running after a parameter
change repeats only the work that actually changed, and each cache keys on the identity
of its inputs rather than mere existence — change the decode filters and the PCM is
re-decoded; change the model and only transcription repeats. `--force` redoes everything;
`--recook` asks Craig for a fresh export.

`--dry-run` writes nothing, so it is safe to run over a completed dataset.

### Self-signed certificates

A self-hosted instance usually serves a private or internal-CA certificate. Trust the
CA (preferred) or skip verification:

```bash
craig-stt transcribe <source> --ca-bundle /etc/ssl/certs/internal-ca.pem
craig-stt transcribe <source> --insecure   # logs a warning on every request
```

A certificate failure reports the fix rather than a bare `CERTIFICATE_VERIFY_FAILED`.

### Logs and progress

For a long unattended run, send logs to a file and leave the terminal showing only
progress:

```bash
craig-stt --log-file run.log transcribe <source>          # tail -f run.log elsewhere
craig-stt --log-format json --log-file run.jsonl transcribe <source>
```

Without `--log-file`, log lines are written through the same console as the progress
bar so the two cannot interleave.

### Machine-readable output

`transcribe --json` replaces the summary table with exactly one JSON object on stdout
and nothing else. Logs and the progress bar are on stderr either way, so the stream
can be piped straight into another program:

```bash
craig-stt transcribe <source> --json | jq -r .segments_digest
```

```json
{"recording_id": "<id>", "dataset_dir": "/abs/path/to/<id>", "status": "complete",
 "segments_digest": "<sha256>", "schema_version": 1,
 "counts": {"tracks": 4, "tracks_transcribed": 3, "segments": 812, "words": 9134,
            "speech_s": 4210.5, "audio_s": 32000.0,
            "overlapping_segments": 41, "bleed_suspect_segments": 3},
 "tracks": [{"track": 1, "username": "alice", "user_id": "<snowflake>",
             "transcribed": true, "skipped": false,
             "skip_category": null, "skip_reason": null}],
 "provenance_summary": {"model": "large-v3", "language": "ru", "task": "transcribe",
                        "compute_type": "float16", "wall_s": 1830.4, "rtf_speech": 2.3}}
```

Every value is read back out of the dataset that was written rather than reported
from the run, so a fully cached re-run — which recomputes nothing — describes exactly
what the first one did. `status` and `segments_digest` come from the manifest, and
`skip_category` is `"ignored"`, `"failed"` or `null` (see
[Leaving participants out](#leaving-participants-out)).

A failure prints `{"error": {"type": ..., "message": ...}}` and exits non-zero, so a
caller never has to tell "no output" from "output I could not parse". `--json` and
`--dry-run` are refused together: a dry run writes no dataset to describe.

`info --json` does the same for the pre-flight check, so a caller can decide whether
a recording is worth cooking without parsing a table:

```json
{"recording_id": "<id>", "guild": "…", "guild_id": "…", "channel": "…",
 "channel_id": "…", "requester": "…", "requester_id": "…",
 "start_time": "2020-01-02T03:04:05.000Z", "duration_s": 9000.0, "live": false,
 "features": ["mix"], "job": {"id": "…", "status": "complete", "format": "flac",
                              "output_file_name": "….flac.zip"},
 "tracks": [{"track": 4, "user_id": "<snowflake>", "username": "jukebox",
             "display": "jukebox#4242", "bot": true, "excluded": true,
             "exclude_reason": "ignored: bot account"}],
 "unmatched_ignore_patterns": [],
 "cost_estimate": {"duration_h": 2.5, "tracks": 3, "track_hours": 7.5}}
```

`excluded` is what the *current* configuration would leave out, resolved by the same
matching the run itself uses — which is the whole reason to run `info` before a
multi-hour cook. `job` and `cost_estimate` are `null` when there is no cook job and no
known duration.

## Output

```
<work_dir>/<recording_id>/
├── dataset.json             manifest: schema version, file roles, digests
├── source/                  downloaded archive, extracted tracks, acquisition record
├── pcm/                     decoded 16 kHz mono PCM (~115 MB per track-hour)
├── stt/                     per-track transcription cache
├── segments.jsonl           the transcript
├── speech.jsonl             VAD speech regions per track
└── meta.json                recording metadata, per-track stats, provenance
```

`segments.jsonl` — one JSON object per line, globally ordered by time:

```json
{"i":142,"t0":4512.34,"t1":4519.87,"track":3,"user_id":"200000000000000003",
 "username":"carol","text":"and then we turn left","avg_logprob":-0.21,
 "no_speech_prob":0.01,"compression_ratio":1.4,"temperature":0.0,
 "overlap":[1],"bleed":{"suspect":false,"louder_track":1,"delta_db":6.2},
 "words":[{"t0":4512.34,"t1":4512.61,"w":" and","p":0.98}]}
```

Null fields are omitted: a missing key means null, never "unknown".

Text is **verbatim ASR output**. Punctuation repair, disfluency removal, speaker→person
mapping and topic segmentation are all deliberately out of scope.

### The dataset contract

Datasets are archival — a recording cannot be re-made — so the format is versioned
and comes with a reader rather than leaving every consumer to parse JSONL and hope.

`dataset.json` describes the dataset: schema version, what each file is, its digest,
and whether it can be regenerated. Two things fall out of that. A consumer keys its
caches on the **segments digest**, so "has this transcript changed?" is one small
read rather than a re-hash of everything. And a cleanup tool knows which files are
disposable without knowing anything about craig-stt's layout.

The manifest is removed before any file it describes is rewritten and written last,
once they are all final. A failed run therefore leaves *no* manifest rather than one
that describes the previous run's contents — absence is a signal a consumer can act
on; a stale manifest is a lie it cannot detect.

Read a dataset through [`craig-stt-dataset`](packages/craig-stt-dataset), a
pydantic-only package with no dependency on the transcription stack:

```python
from craig_stt_dataset import open_dataset

ds = open_dataset("data/<recording_id>")
for turn in ds.turns(merge_gap_s=1.5):
    print(turn.id, turn.username, turn.text)
```

```toml
# pin it by tag; it releases independently of craig-stt itself
"craig-stt-dataset @ git+https://github.com/dokzlo13/craig-stt@dataset-v1.0.0#subdirectory=packages/craig-stt-dataset"
```

**The version is a plain integer** and increments only on a *breaking* change — a
rename, a removal, a retype. Adding an optional field does not bump it, because
readers are tolerant: they ignore what they do not know. A bump **cannot ship
without a migration and a golden fixture**, and migrations run in memory at read
time — a dataset on disk is never rewritten.

The promise: **any dataset written by craig-stt version X is readable by
`craig-stt-dataset` ≥ X, indefinitely.** Consumers are expected to be tolerant
readers — ignore unknown fields, never fail on a field they do not use.

Two commands support this:

```bash
craig-stt manifest <dataset-dir>   # backfill a manifest for a pre-manifest dataset
craig-stt prune <dataset-dir>      # drop regenerable files, re-describe what is left
```

`prune` reclaims the decoded PCM and extracted tracks — about 1.7 GB of a 2.5 h
six-track session — and leaves the archive and the transcription cache alone. The
archive is never prunable: nothing regenerates the recording.

### Overlap and bleed

`overlap` lists other tracks whose VAD says they were speaking during this segment.

`bleed` flags the same utterance captured on several tracks, which happens when a
participant uses speakers instead of headphones. `delta_db` is this track's speech
energy minus the loudest overlapping track's; strongly negative means the segment is
probably a copy of someone else's voice. It is **annotated, not dropped** — a wrong
guess would silently delete real dialogue. `--drop-bleed` opts into removal.

## Rendering a transcript

`scripts/render_markdown.py` turns a dataset into one plain Markdown document for
reading. It is separate from the pipeline on purpose, and it reads through
`craig-stt-dataset` rather than parsing files itself — so it doubles as the reference
for how a consumer should be written:

```bash
uv run python scripts/render_markdown.py <work_dir>/<recording_id> -o transcript.md
uv run python scripts/render_markdown.py <work_dir>/<recording_id> --overlap --merge-gap 2.5
```

It keeps the original participant nicknames, interleaves any in-session notes at their
timestamps, and merges consecutive same-speaker segments into turns (`--merge-gap`,
default 1.5 s) so a long recording stays readable. Other flags: `--overlap`,
`--no-bleed`, `--skip-bleed`, `--no-notes`, `--no-stats`.

The merging is the package's, not the script's, so these turns are the same turns any
other consumer sees. A dataset with no `dataset.json` is refused with a pointer to
`craig-stt manifest` rather than being parsed on a guess.

## Configuration

Precedence: **CLI flag > environment > `.env` > TOML > defaults.**

```bash
cp configs/config-example.toml ./configs/config.toml   # auto-discovered, gitignored
cp configs/.env.example ./.env                         # keep the recording key here
```

Config files are searched at `./craig-stt.toml`, `./config.toml`,
`./configs/config.toml` and `~/.config/craig-stt/config.toml`, or pass `--config`.

Every setting has an environment equivalent using the `CRAIG_STT_` prefix and `__` for
nesting:

```bash
CRAIG_STT_STT__MODEL=large-v3
CRAIG_STT_CRAIG__FORMAT=aac
CRAIG_STT_AUDIO__FILTERS='["highpass","afftdn"]'
```

Model weights and other large downloads are pinned to one cache directory
(`~/.cache/craig-stt` by default; set `CRAIG_STT_CACHE_DIR` to relocate, e.g. `./.cache`
for project-local pinning). Nothing lands in a per-library default location.

## Audio processing: two subsystems

They apply at different stages and have deliberately different interfaces.

| | `audio.filters` (decode-time) | `audio.read_transforms` (read-time) |
|---|---|---|
| Where | ffmpeg `-af` during decode | numpy, on every load |
| Written to disk | yes — baked into the cached PCM | no |
| Changing it | invalidates the PCM cache, needs `--force` | free, just re-run |
| Affects measured levels | yes | no |
| Interface | `DecodeFilter` (name → ffmpeg fragment) | `ReadTransform` (fit per track, then `apply`) |
| Available | `highpass`, `lowpass`, `afftdn`, … | `gain` |

The split is not cosmetic. Baking gain into the PCM would break two things at once:
re-running would measure an already-normalised track and compute a gain of 0, and
bleed detection would lose the recorded relative loudness it compares across tracks.
So anything that must not perturb measured levels belongs in the read stage, and
anything that is a fixed property of how the audio should be decoded belongs in the
decode stage.

## Resuming, and live recordings

Each track's transcription is cached under `<work_dir>/<id>/stt/`, keyed by a
fingerprint of everything that affects the result: a content digest of the decoded
audio, the decode filters, the read-time gain, and every engine and VAD parameter.
Interrupt a six-track run after four tracks and the next run does the last two; a fully
cached recording re-merges in well under a second without loading the model.

Setting `vad.enabled = false` transcribes every track in full instead of just its
speech. It is much slower and rarely what you want, but it works: whole-track coverage is
handed to the engine as explicit encoder-sized windows.

`craig.allow_live` permits working on a recording that is still in progress, but such a
capture is partial by definition, so caches must not be trusted across runs. Each
acquisition records what it fetched (job id, output file, size, duration, live flag) and
the next run invalidates everything downstream when:

- the previous capture was live — the audio has grown since
- the export changed (a new job, or a different size)
- the recording's duration grew

A live recording also never reuses a completed cook job, since that job describes audio
that has been superseded. `meta.json` records `live_at_capture` so consumers know the
transcript may be truncated.

## Leaving participants out

Not everything in a voice channel is a speaker. A music bot is recorded on its own
track like anybody else, and cooking, downloading and transcribing it costs a full
track's worth of work to produce transcribed music.

```toml
[craig]
ignore_bots = true                              # the default
ignore_users = ["Jukebox#4242", "10000000000000042"]
```

```bash
craig-stt info <url>                            # shows what would be excluded, cooks nothing
craig-stt transcribe <url> --ignore-user "Jukebox"
craig-stt transcribe <url> --no-ignore-bots
```

A pattern matches a participant's Discord ID, username, global name, or
`username#discriminator`, case-insensitively — any of the spellings the recording page
might show. Track numbers are assigned per recording by join order, so `ignore_tracks`
is still there but only sensibly names a track within one session.

Where the exclusion happens depends on the source. Cooking a fresh export sends
`ignoreTracks`, so the Craig node never encodes those tracks and nothing downloads
them. A local archive, a `/dl` URL, or a completed cook job being reused all arrive
carrying every track, so they are filtered on the way in instead — before decoding,
VAD or the GPU. Re-cooking happens only when a completed export is missing a track this
run wants, since nothing local can bring that one back.

An excluded participant is recorded in `meta.json` as a track with `skipped: true`,
`skip_category: "ignored"` and a human-readable reason, so a consumer can tell a
deliberate omission from a lost participant without reading English. A track that
would not decode is recorded the same way with `skip_category: "failed"`, and a track
with no speech is `"ignored"` — nothing went wrong, the participant was quiet. A
pattern that matches nobody warns and prints the roster rather than failing: a
configured list is shared across sessions, and a participant not being in this one is
normal.

## Notes on Craig

Findings from reading Craig's `next` branch. They are constraints, not choices, and they
explain several defaults.

**Cooking is sequential per track on a self-hosted instance.** Ferret only sets
`parallel`/`concurrency` on cook jobs in dev mode and strips the option from API bodies,
so export time scales with participant count. The export format is therefore the main
lever on cook cost — see `craig-stt formats`. `craig.ignore_tracks` cuts it further.

**There is no zero-transcode export.** The legacy `cook.sh` has a `copy` format that
muxes the original Opus without re-encoding, but the `next` kitchen's
`getEncodeOptions` has no `copy` case and the API's allow-list rejects it. Every format
re-decodes and re-encodes per track. `flac` is the default: lossless, sample-exact, and
only moderately more expensive than the cheap options. `aac` is worth measuring if cook
time hurts, at the cost of a ~45 ms constant offset (ADTS carries no gapless metadata).

**Ferret's responses do not match its own published types.** `cleanInfo` returns
`guild`, `channel` and `requester` as objects and `features` as a list, where
`@craig/types` declares strings and a dict. The models here accept both, tolerate unknown
fields, and keep job status open rather than a closed enum, because a shape change
upstream must not abort a multi-hour run. A body that genuinely cannot be parsed is
reported as an API-changed error rather than a traceback, and a few consecutive transient
failures while waiting on a cook are retried instead of discarding the wait.

**Artifacts are named after the job, not the recording** (`<jobId>.flac.zip`), so the
recording ID is read out of the archive's `info.txt` before the work directory is
chosen.

## Notes on transcription

**`int8` is broken on Blackwell.** CTranslate2's int8 kernels fail on `sm_120`
(RTX 50-series) with `CUBLAS_STATUS_NOT_SUPPORTED`, so `float16` is the default.

**Engine segment boundaries cannot be trusted as returned.** faster-whisper's VAD
concatenates speech regions before inference, so a single returned segment can span
every gap it was built from — 10 s of scattered speech comes back as one 200 s segment,
which would then appear to overlap everyone. Word timestamps are unaffected, so
segments are re-cut at word-level silences (`merge.split_word_gap_s`) before overlap or
bleed is computed. The difference is large: sparse, scattered speech goes from a handful
of track-spanning segments to a usable turn-level stream.

**Caller-supplied `clip_timestamps` are a trap.** faster-whisper treats them as
*seconds* and skips chunk packing, so each clip becomes its own 30 s encoder window.
Handing it VAD regions directly would turn 40 minutes of speech into hours of encoder
work. Transcription therefore uses the engine's own VAD; the separate VAD pass here
exists for statistics, skipping silent tracks, and bleed detection.

**Denoising is not free accuracy.** Whisper is trained on noisy audio, and aggressive
filtering measurably lowers accuracy on conversational speech. The default decode chain
is a single high-pass; everything else is opt-in and worth A/B testing against a
hand-corrected excerpt first.

**A glossary biases the whole recording here, not just the first 30 seconds.** The
common advice — that `initial_prompt` only affects the first window — is true of
faster-whisper's *sequential* path with `condition_on_previous_text=False`, which is
this project's default. Transcription runs through `BatchedInferencePipeline`, whose
`generate_segment_batched` rebuilds the prompt for **every** batch window from both
`initial_prompt` and `hotwords`. So both apply throughout.

Two practical consequences:

- Each is truncated to `max_length // 2 - 1` ≈ 223 tokens, and they share the
  448-token decoder context *with the output*. Keep the combined text near 150–200
  tokens (~400–500 Cyrillic characters); a warning fires past 400 characters.
- The truncation runs in **opposite directions**. `hotwords` keeps its *first* 223
  tokens; `initial_prompt`, which arrives as previous-context, keeps its *last* 223.
  If a list might overflow, put the terms that matter most at the start of
  `--hotwords-file` and at the end of `--initial-prompt-file`.

Both are part of the transcription cache fingerprint by content, not by path — a
regenerated glossary file invalidates the cache even if its name never changes.

**Quiet participants are the practical audio problem.** A track sitting 30 dB down still
contains speech but under-triggers VAD, and exports commonly contain a mix of loud and
very quiet participants. Per-track percentile-based gain (not peak — one cough must not
define the level) lifts it into range, and both the measured level and the applied gain
are recorded per track.

## Parallelism

Only where it measurably pays:

- **Decode runs concurrently across tracks** (`audio.decode_workers`) — each worker is
  an ffmpeg subprocess holding almost nothing.
- **VAD has its own, smaller pool** (`vad.workers`, default 2). Each VAD worker holds the
  decoded track as float32 plus the model's padded copy and feature matrix — roughly
  three times the track, so ~2 GB for a 3 h track. Sizing it like the decode pool is how
  you run a machine out of memory.
- **Transcription is sequential by default.** Batching already saturates one GPU.
  `stt.workers > 1` uses CTranslate2's own `num_workers` with one pipeline per thread;
  weights are shared so extra workers cost no VRAM, but each concurrent track holds its
  own float32 copy of the audio (~690 MB per 3 h track). Raise it only after measuring.

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run ty check
uv run pytest
```

Three gates: `ruff` (lint + format), `ty` (types), `pytest` (with a 50% coverage floor).

Coverage is intentionally partial and aimed at what is most likely to break: the Craig
API contract, `info.txt` parsing, cache invalidation, the merge logic, and the audio
subsystems. Log and console plumbing, CUDA discovery and the GPU engine path are
excluded — they change often or need real hardware.

## License

MIT. See [LICENSE](LICENSE).
