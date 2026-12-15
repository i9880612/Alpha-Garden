"""Capacity inspection, conservative PnL pruning, and WAL-safe VACUUM maintenance."""
from __future__ import annotations

import sqlite3
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from execution.pnl import active_frontier_task_ids
from execution.process_lock import exclusive_run_process
from generation.combo_enhancement import MIN_COMPANION_ABS_SHARPE
from generation.ideas import COMBO_TEMPLATE_ID
from persistence.database import open_database, read_database
from persistence.storage import (
    PnlRetentionFacts,
    StorageMeasurements,
    delete_pnl_series_rows,
    iter_pnl_retention_facts,
    measure_storage,
    vacuum_database_file,
)


@dataclass(frozen=True, slots=True)
class StorageInspection:
    measurements: StorageMeasurements
    database_file_bytes: int
    wal_file_bytes: int


@dataclass(frozen=True, slots=True)
class PrunePreview:
    observed_at: str
    retention_days: int
    candidate_count: int
    candidate_payload_bytes: int
    retained_counts: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class PruneResult:
    observed_at: str
    retention_days: int
    deleted_count: int
    deleted_payload_bytes: int
    retained_counts: tuple[tuple[str, int], ...]
    vacuumed: bool
    database_bytes_before: int
    database_bytes_after: int


@dataclass(frozen=True, slots=True)
class VacuumResult:
    database_bytes_before: int
    database_bytes_after: int
    wal_bytes_before: int
    wal_bytes_after: int
    free_pages_before: int
    free_pages_after: int


def inspect_storage(database_path: str | Path) -> StorageInspection:
    path = Path(database_path)
    with read_database(path) as connection:
        measurements = measure_storage(connection)
        wal = Path(str(path) + "-wal")
        try:
            wal_bytes = wal.stat().st_size
        except FileNotFoundError:
            wal_bytes = 0
        return StorageInspection(measurements, path.stat().st_size, wal_bytes)


def preview_pnl_prune(
    database_path: str | Path, *, retention_days: int = 90, observed_at: datetime | None = None,
) -> PrunePreview:
    now, cutoff = _validate_retention_request(retention_days, observed_at)
    with read_database(database_path) as connection:
        candidates, payload_bytes, retained = _partition_pnl_retention(connection, cutoff)
    return PrunePreview(now.isoformat(), retention_days, len(candidates), payload_bytes, retained)


def prune_pnl_series(
    database_path: str | Path,
    *,
    retention_days: int = 90,
    observed_at: datetime | None = None,
    vacuum: bool = False,
) -> PruneResult:
    now, cutoff = _validate_retention_request(retention_days, observed_at)
    path = _require_existing_database(database_path)
    with exclusive_run_process(path):
        bytes_before = path.stat().st_size
        with open_database(path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            candidates, payload_bytes, retained = _partition_pnl_retention(connection, cutoff)
            deleted_count = delete_pnl_series_rows(connection, candidates)
            if deleted_count != len(candidates):
                raise ValueError("pnl_prune_row_count_mismatch")
        if vacuum:
            vacuum_database_file(path)
        bytes_after = path.stat().st_size
    return PruneResult(
        observed_at=now.isoformat(),
        retention_days=retention_days,
        deleted_count=deleted_count,
        deleted_payload_bytes=payload_bytes,
        retained_counts=retained,
        vacuumed=vacuum,
        database_bytes_before=bytes_before,
        database_bytes_after=bytes_after,
    )


def _partition_pnl_retention(
    connection: sqlite3.Connection,
    cutoff: datetime,
) -> tuple[list[tuple[str, str]], int, tuple[tuple[str, int], ...]]:
    retained = Counter()
    candidates: list[tuple[str, str]] = []
    payload_bytes = 0
    frontier_ids = sorted(active_frontier_task_ids(connection))
    for facts in iter_pnl_retention_facts(
        connection,
        combo_template_id=COMBO_TEMPLATE_ID,
        companion_min_abs_sharpe=MIN_COMPANION_ABS_SHARPE,
        active_frontier_task_ids=frontier_ids,
    ):
        reason = _retention_reason(facts, cutoff)
        if reason is not None:
            retained[reason] += 1
        else:
            candidates.append((facts.account_scope, facts.platform_alpha_id))
            payload_bytes += facts.payload_bytes or 0
    return candidates, payload_bytes, tuple(sorted(retained.items()))


def vacuum_storage(database_path: str | Path) -> VacuumResult:
    path = _require_existing_database(database_path)
    with exclusive_run_process(path):
        before = inspect_storage(path)
        vacuum_database_file(path)
        after = inspect_storage(path)
    return VacuumResult(
        database_bytes_before=before.database_file_bytes,
        database_bytes_after=after.database_file_bytes,
        wal_bytes_before=before.wal_file_bytes,
        wal_bytes_after=after.wal_file_bytes,
        free_pages_before=before.measurements.free_pages,
        free_pages_after=after.measurements.free_pages,
    )


def _validate_retention_request(
    retention_days: int,
    observed_at: datetime | None,
) -> tuple[datetime, datetime]:
    if type(retention_days) is not int or retention_days < 30:
        raise ValueError("pnl_retention_days_must_be_at_least_30")
    now = observed_at if observed_at is not None else datetime.now(timezone.utc)
    if now.utcoffset() is None:
        raise ValueError("storage_observation_timezone_required")
    return now, now - timedelta(days=retention_days)


def _require_existing_database(database_path: str | Path) -> Path:
    path = Path(database_path)
    if not path.is_file():
        raise sqlite3.OperationalError(f"unable to open database file: {path}")
    return path


def _retention_reason(facts: PnlRetentionFacts, cutoff: datetime) -> str | None:
    if facts.submitted:
        return "submitted_reference"
    if facts.recovery_reference:
        return "recovery_reference"
    if facts.protected_task_count:
        return "research_or_submission_dependency"
    if facts.payload_bytes is None:
        return "pending_evidence"
    if not facts.task_count:
        return "unlinked_evidence"
    if facts.completed_count != facts.task_count or facts.failed_check_count != facts.task_count:
        return "no_definite_rejection"
    if facts.unknown_task_time or facts.latest_task_observation is None:
        return "unknown_timestamp"
    try:
        timestamps = [datetime.fromisoformat(value) for value in (facts.observed_at, facts.latest_task_observation)]
    except ValueError:
        return "unknown_timestamp"
    if any(value.utcoffset() is None for value in timestamps):
        return "unknown_timestamp"
    if any(value >= cutoff for value in timestamps):
        return "retention_window"
    return None
