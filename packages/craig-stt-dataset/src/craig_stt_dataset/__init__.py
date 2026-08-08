"""Reader and schema contract for craig-stt transcript datasets.

See ``README.md`` for the usage shape and the versioning policy.
"""

from __future__ import annotations

from .dataset import Dataset, SpeakerInfo, dataset_exists, known_datasets, open_dataset
from .errors import DatasetError, DatasetIntegrityError, DatasetVersionError
from .manifest import (
    DATASET_NAME,
    MANIFEST_FILENAME,
    DatasetManifest,
    FileEntry,
    build_manifest,
    manifest_path,
    read_manifest,
    remove_manifest,
    write_manifest,
)
from .models import (
    SCHEMA_VERSION,
    Bleed,
    Counts,
    DatasetModel,
    Note,
    Provenance,
    RecordingMeta,
    Segment,
    SkipCategory,
    SpeechRegion,
    TrackStats,
    TranscriptMeta,
    WordSpan,
)
from .prune import PruneReport, prunable_roles, prune
from .turns import DEFAULT_MERGE_GAP_S, Turn, assemble_turns, turn_id

__all__ = [
    "DATASET_NAME",
    "DEFAULT_MERGE_GAP_S",
    "MANIFEST_FILENAME",
    "SCHEMA_VERSION",
    "Bleed",
    "Counts",
    "Dataset",
    "DatasetError",
    "DatasetIntegrityError",
    "DatasetManifest",
    "DatasetModel",
    "DatasetVersionError",
    "FileEntry",
    "Note",
    "Provenance",
    "PruneReport",
    "RecordingMeta",
    "Segment",
    "SkipCategory",
    "SpeakerInfo",
    "SpeechRegion",
    "TrackStats",
    "TranscriptMeta",
    "Turn",
    "WordSpan",
    "assemble_turns",
    "build_manifest",
    "dataset_exists",
    "known_datasets",
    "manifest_path",
    "open_dataset",
    "prunable_roles",
    "prune",
    "read_manifest",
    "remove_manifest",
    "turn_id",
    "write_manifest",
]
