"""One Micro-Zone batch at a time: a session advisory lock held for the whole run.

A lock around the writes alone is not enough: a run holding older reads could
write back rows that a newer run had already deleted.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import psycopg

log = logging.getLogger("micro_zone_batch")

LOCK_KEY = 722_000_001
# Supabase's transaction pooler hands each transaction to any server session, so
# a session lock neither stays with this run nor keeps another run out.
TRANSACTION_POOLER_PORT = 6543


def _ask(conn: Any, sql: str) -> bool:
    with conn.cursor() as cur:
        cur.execute(sql, (LOCK_KEY,))
        return cur.fetchone()[0]


@contextmanager
def run_lock(conn: Any) -> Iterator[None]:
    """Hold the lock across the run's commits; refuse to start without it."""
    if conn.info.port == TRANSACTION_POOLER_PORT:
        raise RuntimeError(
            "SUPABASE_DB_URL_SERVICE points at the transaction pooler (port 6543), which "
            "cannot hold a session advisory lock: use a direct or session-mode connection"
        )
    if not _ask(conn, "SELECT pg_try_advisory_lock(%s)"):
        raise RuntimeError("another micro-zone batch holds the run lock: nothing read or written")
    conn.commit()
    try:
        yield
    finally:
        try:
            conn.rollback()  # an aborted transaction would refuse the unlock
            _ask(conn, "SELECT pg_advisory_unlock(%s)")
            conn.commit()
        except psycopg.Error:
            # Do not hide the run's own error. Closing the session frees the lock.
            log.warning("could not release the run lock", exc_info=True)


def assert_held(conn: Any) -> None:
    """Call inside the write transaction: it proves the writing session has the lock."""
    held = _ask(
        conn,
        "SELECT EXISTS (SELECT 1 FROM pg_locks WHERE locktype = 'advisory' AND granted "
        "AND pid = pg_backend_pid() AND classid = 0 AND objid = %s AND objsubid = 1)",
    )
    if not held:
        raise RuntimeError("this session no longer holds the run lock: stats not written")
