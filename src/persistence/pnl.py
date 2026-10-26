from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime

from worldquant.pnl import parse_pnl


@dataclass(frozen=True, slots=True)
class PnlSeriesRecord:
    account_scope: str
    platform_alpha_id: str
    observed_at: str
    points: tuple[tuple[str, float], ...] | None
    retry_not_before: str | None = None
    # Identifies the stored curve's content within this process (hash of its JSON), so
    # derived results such as pair correlations can be reused; never persisted.
    content_hash: int | None = field(default=None, compare=False)


def initialize_pnl_schema(connection: sqlite3.Connection) -> None:
    connection.execute("""CREATE TABLE IF NOT EXISTS platform_pnl_series (
        account_scope TEXT NOT NULL,
        platform_alpha_id TEXT NOT NULL,
        observed_at TEXT NOT NULL,
        points_json TEXT,
        retry_not_before TEXT,
        PRIMARY KEY (account_scope, platform_alpha_id)
    )""")


# One console read can list the same curves several times (frontiers, evolution,
# submission planning); decoding them is most of a read's cost. Within a shared read
# each stored row is decoded once, keyed by everything that identifies its content.
_shared_points: ContextVar[dict | None] = ContextVar("shared_pnl_points", default=None)


@contextmanager
def shared_pnl_reads():
    """Decode each stored curve once within one read-only operation."""
    if _shared_points.get() is not None:
        yield
        return
    token = _shared_points.set({})
    try:
        yield
    finally:
        _shared_points.reset(token)


def _decode_points(account_scope, platform_alpha_id, observed_at, points_json):
    if points_json is None:
        return None
    shared = _shared_points.get()
    key = (account_scope, platform_alpha_id, observed_at, len(points_json), hash(points_json))
    if shared is not None and key in shared:
        return shared[key]
    points = tuple(map(tuple, json.loads(points_json)))
    if shared is not None:
        shared[key] = points
    return points


def list_pnl_series(
    connection: sqlite3.Connection, *, platform_alpha_ids: frozenset[str] | None = None,
    account_scope: str | None = None,
) -> tuple[PnlSeriesRecord, ...]:
    if platform_alpha_ids is not None and not platform_alpha_ids:
        return ()
    clauses, parameters = [], []
    if platform_alpha_ids is not None:
        clauses.append("platform_alpha_id IN (SELECT value FROM json_each(?))")
        parameters.append(json.dumps(sorted(platform_alpha_ids)))
    if account_scope is not None:
        clauses.append("account_scope=?")
        parameters.append(account_scope)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    return tuple(
        PnlSeriesRecord(row[0], row[1], row[2], _decode_points(row[0], row[1], row[2], row[3]), row[4],
                        content_hash=hash(row[3]) if row[3] is not None else None)
        for row in connection.execute(
            "SELECT account_scope, platform_alpha_id, observed_at, points_json, retry_not_before FROM platform_pnl_series"
            + where, parameters,
        )
    )


def pnl_capture_states(
    connection: sqlite3.Connection, *, account_scope: str,
    platform_alpha_ids: frozenset[str] | None = None,
) -> dict[str, tuple[bool, str | None]]:
    """Return captured/retry facts without reading or decoding curve payloads."""
    if platform_alpha_ids is not None and not platform_alpha_ids:
        return {}
    parameters = [account_scope]
    selection = ""
    if platform_alpha_ids is not None:
        selection = " AND platform_alpha_id IN (SELECT value FROM json_each(?))"
        parameters.append(json.dumps(sorted(platform_alpha_ids)))
    return {row[0]: (bool(row[1]), row[2]) for row in connection.execute(
        "SELECT platform_alpha_id, points_json IS NOT NULL, retry_not_before "
        "FROM platform_pnl_series WHERE account_scope=?" + selection, parameters)}


def save_pnl_series(connection: sqlite3.Connection, record: PnlSeriesRecord) -> None:
    if (
        not record.account_scope.strip()
        or not record.platform_alpha_id.strip()
        or datetime.fromisoformat(record.observed_at).utcoffset() is None
    ):
        raise ValueError("pnl_series_identity_invalid")
    if record.points is not None:
        if record.retry_not_before is not None:
            raise ValueError("pnl_series_retry_conflict")
        parse_pnl(
            {
                "schema": {"properties": [{"name": "date"}, {"name": "pnl"}]},
                "records": [list(point) for point in record.points],
            }
        )
    elif (
        record.retry_not_before is None
        or datetime.fromisoformat(record.retry_not_before).utcoffset() is None
        or datetime.fromisoformat(record.retry_not_before)
        <= datetime.fromisoformat(record.observed_at)
    ):
        raise ValueError("pnl_series_pending_retry_missing")
    # Immutable captured facts; a conflicting capture must not silently replace it.
    values = (
        record.account_scope,
        record.platform_alpha_id,
        record.observed_at,
        json.dumps(record.points, separators=(",", ":"))
        if record.points is not None
        else None,
        record.retry_not_before,
    )
    existing = connection.execute(
        "SELECT points_json FROM platform_pnl_series WHERE account_scope=? AND platform_alpha_id=?",
        values[:2],
    ).fetchone()
    if existing is not None and existing[0] is not None:
        if existing[0] != values[3]:
            raise ValueError("pnl_series_capture_conflict")
        return
    connection.execute(
        """INSERT INTO platform_pnl_series VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(account_scope, platform_alpha_id) DO UPDATE SET
        observed_at=excluded.observed_at, points_json=excluded.points_json,
        retry_not_before=excluded.retry_not_before""",
        values,
    )
