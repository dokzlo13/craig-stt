"""Read-time migration between schema versions.

The chain is empty — there has only ever been version 1, and no consumer has shipped
against it yet, so nothing on disk needs preserving. The harness exists so that when
the first breaking change lands it is one module and one fixture rather than a design
discussion held under pressure.

**Shape.** Each migration converts *one* version to the next, as pure
``dict -> dict`` functions over the raw JSON. Chaining N-1 small steps rather than
writing N² pairwise converters keeps the cost of a new version constant.

**Direction.** Only forwards. The package reads every version ever shipped and writes
only the newest, so there is no case for a downgrade path.

**Never in place.** Migration produces objects, not files. A dataset directory is an
archival record; rewriting it would lose the provenance of what was actually produced
and break re-verification against the manifest's own digests.

Only *breaking* changes bump the version. Adding an optional field needs no migration
and no bump: readers accept unknown fields and fall back to documented defaults.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..errors import DatasetError
from ..models import SCHEMA_VERSION

#: The newest version this package writes.
CURRENT_VERSION = SCHEMA_VERSION

RecordMigration = Callable[[dict[str, Any]], dict[str, Any]]


class VersionMigration:
    """One step: version ``n`` to version ``n + 1``.

    A migration supplies a function per record kind it changes — manifest, meta,
    segment or speech; every file the dataset carries. Omitting one means
    "unchanged at this step", which is the common case — most breaking changes touch
    a single record type.
    """

    def __init__(
        self,
        from_version: int,
        *,
        manifest: RecordMigration | None = None,
        meta: RecordMigration | None = None,
        segment: RecordMigration | None = None,
        speech: RecordMigration | None = None,
    ) -> None:
        self.from_version = from_version
        self.to_version = from_version + 1
        self.manifest = manifest
        self.meta = meta
        self.segment = segment
        self.speech = speech


#: Ordered by ``from_version``. Append here when a breaking change lands; shipping one
#: without both a migration and a golden fixture is what the fixture suite prevents.
MIGRATIONS: list[VersionMigration] = []


def supported_versions() -> frozenset[int]:
    """Every version this package can read: the oldest migratable one through current."""
    return frozenset(range(1, CURRENT_VERSION + 1))


def resolve_chain(from_version: int, to_version: int | None = None) -> list[VersionMigration]:
    """Migrations to get from ``from_version`` to ``to_version`` (default: current).

    Raises on a gap rather than skipping it: a missing link means a version shipped
    without its migration, and quietly handing back the record unchanged would
    corrupt data instead of failing.

    The default is resolved on each call rather than bound at import: a module-level
    constant captured in a default argument cannot be overridden, which makes the
    chain untestable and hides the coupling.
    """
    to_version = CURRENT_VERSION if to_version is None else to_version
    if from_version == to_version:
        return []
    if from_version > to_version:
        raise DatasetError(f"cannot migrate backwards, from version {from_version} to {to_version}")

    by_source = {migration.from_version: migration for migration in MIGRATIONS}
    chain: list[VersionMigration] = []
    current = from_version
    while current < to_version:
        step = by_source.get(current)
        if step is None:
            raise DatasetError(
                f"no migration from version {current} to {current + 1}; "
                f"cannot read a version {from_version} dataset with this package"
            )
        chain.append(step)
        current = step.to_version
    return chain


def _apply(kind: str, record: dict[str, Any], from_version: int) -> dict[str, Any]:
    for step in resolve_chain(from_version):
        func: RecordMigration | None = getattr(step, kind)
        if func is not None:
            record = func(record)
    return record


def migrate_manifest(record: dict[str, Any], from_version: int) -> dict[str, Any]:
    return _apply("manifest", record, from_version)


def migrate_meta(record: dict[str, Any], from_version: int) -> dict[str, Any]:
    return _apply("meta", record, from_version)


def migrate_segment(record: dict[str, Any], from_version: int) -> dict[str, Any]:
    return _apply("segment", record, from_version)


def migrate_speech(record: dict[str, Any], from_version: int) -> dict[str, Any]:
    return _apply("speech", record, from_version)
