"""User-authored research inputs, separate from the immutable backtest facts."""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path

from persistence.database import read_database


def library_path(database):
    return Path(database).with_suffix(".logic.sqlite3")


@contextmanager
def edit_library(database):
    # No changes to the research schema. Read paths never initialize this file.
    with closing(sqlite3.connect(library_path(database))) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS logic (
            scope TEXT NOT NULL, id TEXT NOT NULL, enabled INTEGER NOT NULL,
            definition TEXT, PRIMARY KEY(scope,id))""")
        db.execute("""CREATE TABLE IF NOT EXISTS imports (
            scope TEXT NOT NULL, digest TEXT NOT NULL, state TEXT NOT NULL,
            started REAL NOT NULL, PRIMARY KEY(scope,digest))""")
        yield db


def logic_entries(db, scope):
    return {key: (bool(enabled), json.loads(body) if body else None)
            for key, enabled, body in db.execute(
                "SELECT id,enabled,definition FROM logic WHERE scope=? ORDER BY rowid", (scope,))}


def read_library(database, scope):
    path = library_path(database)
    if not path.exists():
        return {}
    with read_database(path) as db:
        return logic_entries(db, scope)


def store_logic(db, scope, key, enabled, definition=None):
    body = json.dumps(definition, ensure_ascii=False, allow_nan=False) if definition else None
    db.execute("""INSERT INTO logic VALUES(?,?,?,?) ON CONFLICT(scope,id)
                  DO UPDATE SET enabled=excluded.enabled, definition=excluded.definition""",
               (scope, key, int(enabled), body))


def reserve_report(db, scope, digest, *, retry):
    previous = db.execute("SELECT state,started FROM imports WHERE scope=? AND digest=?",
                          (scope, digest)).fetchone()
    now = time.time()
    if previous:
        state, started = previous
        if state == "done":
            raise ValueError("console_report_duplicate")
        if state == "running" and now - started < 600:
            raise ValueError("console_report_busy")
        if not retry:
            raise ValueError("console_report_retry_required")
    db.execute("INSERT OR REPLACE INTO imports VALUES(?,?,?,?)", (scope, digest, "running", now))
    return now


def finish_report(db, scope, digest, started, state):
    updated = db.execute("UPDATE imports SET state=? WHERE scope=? AND digest=? AND started=? AND state='running'",
                         (state, scope, digest, started))
    if updated.rowcount != 1:
        raise ValueError("console_report_reservation_changed")
