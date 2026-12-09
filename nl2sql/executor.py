"""Read-only query execution with timeouts and row limits."""
from __future__ import annotations

import os
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.engine import make_url


@dataclass
class ExecutionResult:
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    truncated: bool = False
    error: str | None = None
    elapsed_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None


def _clean_value(value):
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{len(bytes(value))} bytes>"
    return value


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


class QueryExecutor:
    """Runs SQL against one database without letting it write or run forever.

    SQLite files are opened read-only and long queries are interrupted.
    PostgreSQL queries run in a READ ONLY transaction with a statement timeout.
    Other backends rely on the checks in guardrails.py.
    """

    def __init__(self, url: str, timeout_s: float = 5.0, row_limit: int | None = 200):
        self.url = url
        self.timeout_s = timeout_s
        self.row_limit = row_limit
        parsed = make_url(url)
        self.dialect = parsed.get_backend_name()

        if self.dialect == "sqlite":
            path = parsed.database
            if not path or path == ":memory:":
                raise ValueError("Give a path to a SQLite file, e.g. sqlite:///data/retail.sqlite")
            if not os.path.exists(path):
                raise FileNotFoundError(f"SQLite file not found: {path}")
            uri = Path(path).resolve().as_uri() + "?mode=ro"

            def connect():
                conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
                conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
                return conn

            self.engine = create_engine("sqlite://", creator=connect)
        else:
            self.engine = create_engine(url, pool_pre_ping=True)

    def execute(self, sql: str) -> ExecutionResult:
        start = time.perf_counter()
        try:
            with self.engine.connect() as conn:
                if self.dialect == "sqlite":
                    columns, rows = self._run_sqlite(conn, sql)
                else:
                    columns, rows = self._run_generic(conn, sql)
        except TimeoutError as e:
            return ExecutionResult(error=str(e), elapsed_ms=_ms(start))
        except Exception as e:  # surface the database's own message
            message = str(getattr(e, "orig", None) or e).splitlines()[0]
            return ExecutionResult(error=f"Database error: {message}", elapsed_ms=_ms(start))

        truncated = self.row_limit is not None and len(rows) > self.row_limit
        if truncated:
            rows = rows[: self.row_limit]
        clean = [tuple(_clean_value(v) for v in row) for row in rows]
        return ExecutionResult(columns, clean, truncated, None, _ms(start))

    def _fetch(self, cursor_or_result):
        if self.row_limit is None:
            return cursor_or_result.fetchall()
        return cursor_or_result.fetchmany(self.row_limit + 1)

    def _run_sqlite(self, conn, sql: str):
        raw = conn.connection.dbapi_connection
        deadline = time.monotonic() + self.timeout_s
        raw.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        try:
            cursor = raw.cursor()
            cursor.execute(sql)  # sqlite3 refuses to run more than one statement
            columns = [d[0] for d in cursor.description] if cursor.description else []
            return columns, self._fetch(cursor)
        except sqlite3.OperationalError as e:
            if "interrupted" in str(e):
                raise TimeoutError(f"The query took longer than {self.timeout_s:g}s and was stopped.") from e
            raise
        finally:
            raw.set_progress_handler(None, 0)

    def _run_generic(self, conn, sql: str):
        trans = conn.begin()
        try:
            if self.dialect == "postgresql":
                conn.exec_driver_sql("SET TRANSACTION READ ONLY")
                conn.exec_driver_sql(f"SET LOCAL statement_timeout = {int(self.timeout_s * 1000)}")
            if self.engine.dialect.paramstyle in ("format", "pyformat"):
                sql = sql.replace("%", "%%")  # keep LIKE '%x%' from being read as a parameter
            result = conn.exec_driver_sql(sql)
            columns = list(result.keys())
            return columns, self._fetch(result)
        finally:
            trans.rollback()
