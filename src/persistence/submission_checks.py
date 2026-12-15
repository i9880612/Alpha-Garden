from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class SubmissionCheckRecord:
    task_id: str
    observed_at: str
    payload_json: str | None
    error_code: str | None
    attempt_count: int = 1
    retry_not_before: str | None = None

    @property
    def local_payload(self) -> dict | None:
        payload = json.loads(self.payload_json) if self.payload_json else None
        return payload if isinstance(payload, dict) and payload.get("source") == "local" else None


def initialize_submission_check_schema(connection: sqlite3.Connection) -> None:
    connection.execute("""
        CREATE TABLE IF NOT EXISTS submission_checks (
            task_id TEXT PRIMARY KEY REFERENCES backtest_tasks(task_id),
            observed_at TEXT NOT NULL,
            payload_json TEXT,
            error_code TEXT,
            attempt_count INTEGER NOT NULL CHECK (attempt_count > 0),
            retry_not_before TEXT,
            CHECK ((payload_json IS NOT NULL AND error_code IS NULL)
                OR (payload_json IS NULL AND error_code IS NOT NULL))
        )
    """)


def get_submission_check(connection: sqlite3.Connection, task_id: str) -> SubmissionCheckRecord | None:
    row = connection.execute(
        "SELECT task_id, observed_at, payload_json, error_code, attempt_count, retry_not_before "
        "FROM submission_checks WHERE task_id = ?",
        (task_id,),
    ).fetchone()
    return SubmissionCheckRecord(*row) if row is not None else None


def list_submission_checks(
    connection: sqlite3.Connection, *, account_scope: str | None = None,
) -> tuple[SubmissionCheckRecord, ...]:
    scope = "" if account_scope is None else "WHERE task_id IN (SELECT task_id FROM backtest_tasks WHERE account_scope = ?)"
    rows = connection.execute(
        "SELECT task_id, observed_at, payload_json, error_code, attempt_count, retry_not_before "
        f"FROM submission_checks {scope} ORDER BY task_id",
        () if account_scope is None else (account_scope,),
    ).fetchall()
    return tuple(SubmissionCheckRecord(*row) for row in rows)


def list_deferred_checks(connection: sqlite3.Connection, *, account_scope: str,
                         platform_attempt_limit: int) -> tuple[SubmissionCheckRecord, ...]:
    """Fetch timers, local evidence waits and older exhausted platform observations."""
    rows = connection.execute("""
        SELECT c.task_id, c.observed_at, c.payload_json, c.error_code, c.attempt_count, c.retry_not_before
        FROM submission_checks c JOIN backtest_tasks t USING (task_id)
        LEFT JOIN automated_run_backtests b USING (task_id)
        LEFT JOIN automated_runs r ON r.run_id=b.run_id
        WHERE t.account_scope=? AND t.status='completed' AND r.self_correlation_plan_json IS NULL
          AND NOT EXISTS (SELECT 1 FROM formal_submission_attempts f WHERE f.task_id=c.task_id)
          AND (c.retry_not_before IS NOT NULL OR json_type(c.payload_json, '$.missing_curves')='array'
               OR (c.attempt_count>=? AND json_extract(c.payload_json, '$.source') IS NOT 'local'))
        ORDER BY c.observed_at, c.task_id
    """, (account_scope, platform_attempt_limit))
    return tuple(SubmissionCheckRecord(*row) for row in rows)


def save_submission_check(connection: sqlite3.Connection, record: SubmissionCheckRecord) -> None:
    if not record.task_id or datetime.fromisoformat(record.observed_at).utcoffset() is None:
        raise ValueError("submission_check_identity_invalid")
    if (record.payload_json is None) == (record.error_code is None):
        raise ValueError("submission_check_observation_invalid")
    if record.payload_json is not None:
        json.loads(record.payload_json)
    if record.attempt_count < 1:
        raise ValueError("submission_check_attempt_count_invalid")
    if record.retry_not_before is not None:
        retry_at = datetime.fromisoformat(record.retry_not_before)
        if retry_at.utcoffset() is None or retry_at <= datetime.fromisoformat(record.observed_at):
            raise ValueError("submission_check_retry_time_invalid")
    existing = get_submission_check(connection, record.task_id)
    if existing is not None:
        if existing == record:
            return
        # A local timer is advisory. Platform deadlines are never shortened.
        earliest = existing.observed_at
        if existing.retry_not_before and (existing.local_payload is None or record.local_payload is None):
            earliest = existing.retry_not_before
        if (record.attempt_count != existing.attempt_count + 1
                or datetime.fromisoformat(record.observed_at) < datetime.fromisoformat(earliest)):
            raise ValueError("submission_check_observation_conflict")
    elif record.attempt_count != 1:
        raise ValueError("submission_check_attempt_count_invalid")
    connection.execute(
        "INSERT INTO submission_checks "
        "(task_id, observed_at, payload_json, error_code, attempt_count, retry_not_before) "
        "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(task_id) DO UPDATE SET "
        "observed_at=excluded.observed_at, payload_json=excluded.payload_json, "
        "error_code=excluded.error_code, attempt_count=excluded.attempt_count, "
        "retry_not_before=excluded.retry_not_before",
        (record.task_id, record.observed_at, record.payload_json, record.error_code,
         record.attempt_count, record.retry_not_before),
    )
