"""Errors a consumer can act on.

A dataset that cannot be read must say what is wrong and what to do about it. A
bare ``KeyError`` or ``ValidationError`` traceback from inside pydantic is not an
answer a caller can use, so every failure below carries the offending path and,
where one exists, the exact command that fixes it.
"""

from __future__ import annotations


class DatasetError(Exception):
    """Base class for every dataset failure."""


class DatasetVersionError(DatasetError):
    """The on-disk schema is newer than this package can read.

    Names the on-disk version, the supported range and the upgrade command, because
    the caller is almost always a pinned consumer in another repository.
    """


class DatasetIntegrityError(DatasetError):
    """A declared file is missing, or its digest does not match the manifest.

    Roles marked ``prunable`` are exempt: their absence is an intended state, not
    corruption.
    """
