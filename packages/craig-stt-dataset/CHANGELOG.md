# Changelog — craig-stt-dataset

Every entry states **reader impact**: what a consumer has to do, if anything.

Two version lines:

- **Package** (this file's headings) is SemVer. MINOR adds version support or API;
  PATCH fixes; MAJOR breaks the Python API.
- **Dataset schema** is a plain integer, bumped only for a breaking change to the
  bytes on disk. It outlives any package release.

## 1.0.0 — dataset schema version 1

First release. Reader impact: none, it is the baseline.

- `dataset.json` manifest: schema version, producer, per-role file entries with
  digests, record counts and a `prunable` flag.
- `open_dataset()` with streaming segment access, `segments_between`, `by_track`,
  `speakers()`, `speech_regions()` and optional digest verification.
- `turns()` — the turn-assembly algorithm, shared so that turn IDs cited by
  generated documents mean the same thing on both sides.
- `prune()` — the only sanctioned write into a dataset directory: deletes
  regenerable roles and rewrites the manifest in one operation.
- Migration harness with an empty chain, plus a golden fixture for version 1.

Datasets produced before this release have no manifest. `craig-stt manifest <dir>`
backfills one without re-transcribing.

Nothing has shipped against version 1 yet, so until the first consumer is in use the
format may still change without a bump.
