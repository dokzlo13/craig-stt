# craig-stt-dataset

Reader and schema contract for [craig-stt](https://github.com/dokzlo13/craig-stt)
transcript datasets.

craig-stt writes a dataset directory per recording: a `dataset.json` manifest,
`segments.jsonl`, `meta.json` and an optional `speech.jsonl`. This package is how
anything else reads one. It depends on pydantic and nothing else, so a consumer
never has to install the transcription stack.

```python
from craig_stt_dataset import open_dataset

ds = open_dataset("data/<recording_id>")

ds.digest  # segments sha256 — the cache key
ds.status  # "complete" | "partial"
ds.meta.recording.start_time

for segment in ds.iter_segments():
    ...

for turn in ds.turns(merge_gap_s=1.5, drop_bleed=True):
    print(turn.id, turn.username, turn.text)
```

## Why go through this package

- **The format is versioned and will change.** Datasets are archival; one written
  today must still be readable years later. `open_dataset` detects the on-disk
  schema version and migrates it in memory. Nothing on disk is rewritten.
- **Unknown fields are preserved, absent optional fields have documented defaults.**
  A newer producer never breaks an older reader.
- **The identity of a dataset is the segments digest**, published in the manifest,
  so a consumer can key its own caches without reading a megabyte of JSONL.

## Versioning

The *dataset schema* is a plain integer, bumped only for a **breaking** change —
a rename, a removal, a retype. Adding an optional field or a new file role does not
bump it: readers ignore what they do not know. A bump ships with a migration
(applied automatically on read) and a golden fixture of the previous version.

The *package* uses SemVer and is tagged independently of craig-stt releases as
`dataset-vX.Y.Z`. It reads every version ever shipped and writes only the newest.

## Installing

```toml
dependencies = [
  "craig-stt-dataset @ git+https://github.com/dokzlo13/craig-stt@dataset-v1.0.0#subdirectory=packages/craig-stt-dataset",
]
```

Pin an exact tag. Upgrading should be a deliberate act with a test run behind it.

## Datasets written before manifests existed

`open_dataset` refuses a directory without `dataset.json` rather than guessing.
Backfill one — no re-transcription needed:

```bash
craig-stt manifest <dataset-dir>
```

## Scope

This package reports facts about a dataset. It does not summarise, punctuate, map
speakers to people, render Markdown or build search indexes. The only mechanical
helpers it provides are the ones two implementations would otherwise have to keep
byte-identical: `turns()` and `prune()`.
