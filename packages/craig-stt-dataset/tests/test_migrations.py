"""The migration chain.

There are no migrations yet — there has only ever been version 1. These tests are
about the harness: that a chain resolves, that a *gap* in one is refused rather than
silently skipped, and that a fabricated two-step chain composes in the right order.
Getting this wrong when the first real version bump lands would corrupt data instead
of failing.
"""

from __future__ import annotations

from typing import Any

import pytest
from craig_stt_dataset import migrations
from craig_stt_dataset.errors import DatasetError
from craig_stt_dataset.migrations import (
    CURRENT_VERSION,
    VersionMigration,
    migrate_segment,
    resolve_chain,
    supported_versions,
)


@pytest.fixture
def two_step_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend version 3 exists, reached through two renames."""

    def one_to_two(record: dict[str, Any]) -> dict[str, Any]:
        record = dict(record)
        record["text"] = record.pop("body", record.get("text"))
        return record

    def two_to_three(record: dict[str, Any]) -> dict[str, Any]:
        record = dict(record)
        record["text"] = record["text"].upper()
        return record

    monkeypatch.setattr(migrations, "CURRENT_VERSION", 3)
    monkeypatch.setattr(
        migrations,
        "MIGRATIONS",
        [VersionMigration(1, segment=one_to_two), VersionMigration(2, segment=two_to_three)],
    )


def test_no_migration_is_needed_for_the_current_version() -> None:
    assert resolve_chain(CURRENT_VERSION, CURRENT_VERSION) == []


def test_supported_versions_covers_one_through_current() -> None:
    assert supported_versions() == frozenset(range(1, CURRENT_VERSION + 1))


def test_a_missing_link_is_refused_not_skipped() -> None:
    """Silently returning the record unchanged would corrupt data instead of failing."""
    with pytest.raises(DatasetError, match="no migration from version"):
        resolve_chain(1, 5)


def test_migrating_backwards_is_refused() -> None:
    with pytest.raises(DatasetError, match="cannot migrate backwards"):
        resolve_chain(3, 1)


def test_a_chain_composes_in_order(two_step_chain: None) -> None:
    record = migrate_segment({"i": 0, "body": "hello"}, 1)

    assert record["text"] == "HELLO"
    assert "body" not in record


def test_a_partial_chain_runs_only_the_remaining_steps(two_step_chain: None) -> None:
    record = migrate_segment({"i": 0, "text": "hello"}, 2)

    assert record["text"] == "HELLO"


def test_chain_length_matches_the_version_distance(two_step_chain: None) -> None:
    assert len(resolve_chain(1, 3)) == 2
    assert len(resolve_chain(2, 3)) == 1
