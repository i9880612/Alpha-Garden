from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


DATABASE_LOCK_TIMEOUT_SECONDS = 30.0


@contextmanager
def read_database(path: str | Path) -> Iterator[sqlite3.Connection]:
    """Read a consistent transaction without creating or initializing a database."""
    connection = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro",
                                 uri=True, timeout=DATABASE_LOCK_TIMEOUT_SECONDS)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA query_only = ON")
        connection.execute("BEGIN")
        yield connection
    finally:
        connection.close()


@contextmanager
def open_database(path: str | Path) -> Iterator[sqlite3.Connection]:
    """Open one transaction; wait for brief lock contention without replaying work."""
    # Native busy handling waits on the blocked SQL/commit, never re-enters the
    # caller (which may already have sent an external request). Keep it bounded.
    connection = sqlite3.connect(Path(path), timeout=DATABASE_LOCK_TIMEOUT_SECONDS)
    connection.row_factory = sqlite3.Row

    try:
        connection.execute("PRAGMA foreign_keys = ON")
        _configure_wal_mode(connection, path)
        with connection:
            yield connection
    finally:
        connection.close()


def _configure_wal_mode(connection: sqlite3.Connection, path: str | Path) -> None:
    if str(path) == ":memory:":
        return
    current = connection.execute("PRAGMA journal_mode").fetchone()[0]
    if str(current).lower() != "wal":
        connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = NORMAL")
