"""Reclaiming disk without breaking the dataset.

A campaign's worth of recordings is mostly decoded PCM: roughly 1.4 GB per 2.5-hour
session against a 225 MB archive and ~1 MB of JSON. Deleting the regenerable parts
is routine, and doing it with ``rm`` is not — the manifest would go on declaring
files and digests that are no longer there, and the next ``verify=True`` would call
an intentional state corruption.

So pruning lives here, on the producer side, and is the **only** write a consumer is
allowed to make inside a dataset directory. It deletes and re-describes in one
operation, and it refuses anything the manifest does not mark ``prunable`` — which
is every path that cannot be rebuilt from what remains. The archive is never
prunable: it is the recording, and nothing regenerates it.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .errors import DatasetError
from .manifest import read_manifest, write_manifest


@dataclass(slots=True)
class PruneReport:
    """What was removed, or would have been."""

    dataset: Path
    roles: list[str] = field(default_factory=list)
    paths: list[str] = field(default_factory=list)
    bytes_freed: int = 0
    dry_run: bool = False

    @property
    def empty(self) -> bool:
        return not self.roles


def _measure(target: Path) -> int:
    if target.is_dir():
        return sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
    return target.stat().st_size


def prune(path: str | Path, roles: Sequence[str], *, dry_run: bool = False) -> PruneReport:
    """Delete regenerable roles and rewrite the manifest to match.

    Pruned entries stay in the manifest marked ``pruned``, rather than being removed
    from it: the dataset should still be able to say that it once had decoded PCM
    and where it lived. ``verify`` skips them.

    Raises :class:`DatasetError` if any requested role is unknown or not prunable —
    all-or-nothing, so a typo cannot half-delete a dataset.
    """
    dataset_dir = Path(path)
    manifest = read_manifest(dataset_dir)

    entries = []
    for role in roles:
        entry = manifest.file(role)
        if entry is None:
            known = ", ".join(sorted(item.role for item in manifest.files))
            raise DatasetError(f"{dataset_dir} has no role {role!r}; it declares: {known}")
        if not entry.prunable:
            raise DatasetError(
                f"role {role!r} is not prunable: it cannot be regenerated from what would remain. "
                "Only roles the manifest marks prunable may be removed."
            )
        entries.append(entry)

    report = PruneReport(dataset=dataset_dir, dry_run=dry_run)
    root = dataset_dir.resolve()
    for entry in entries:
        target = dataset_dir / entry.path
        # Belt and braces. FileEntry already rejects absolute and ``..`` paths, but
        # this is the call that runs rmtree, and a symlinked role would still resolve
        # outside. Nothing gets deleted without proving it lives in the dataset.
        if not target.resolve().is_relative_to(root):
            raise DatasetError(
                f"refusing to prune {entry.role!r}: {entry.path!r} resolves outside the dataset directory"
            )
        if not target.exists():
            continue
        report.roles.append(entry.role)
        report.paths.append(entry.path)
        report.bytes_freed += _measure(target)
        if dry_run:
            continue
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        entry.pruned = True
        entry.sha256 = None

    if not dry_run and report.roles:
        write_manifest(dataset_dir, manifest)

    return report


def prunable_roles(path: str | Path) -> list[str]:
    """Roles that are present, regenerable, and not already pruned."""
    manifest = read_manifest(Path(path))
    return [
        entry.role
        for entry in manifest.files
        if entry.prunable and not entry.pruned and (Path(path) / entry.path).exists()
    ]
