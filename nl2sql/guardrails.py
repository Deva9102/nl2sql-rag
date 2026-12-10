"""Checks that run before any generated SQL touches a database."""
from __future__ import annotations

import re

import sqlglot
from sqlglot import exp


class UnsafeSQLError(ValueError):
    """Raised when generated SQL is not a single read-only query."""


_WRITE_NODE_NAMES = (
    "Insert", "Update", "Delete", "Merge", "Drop", "Create", "Alter", "AlterTable",
    "TruncateTable", "Command", "Grant", "Transaction", "Commit", "Rollback", "Pragma",
)
_WRITE_NODES = tuple(getattr(exp, n) for n in _WRITE_NODE_NAMES if hasattr(exp, n))
_READ_ROOTS = tuple(
    getattr(exp, n) for n in ("Select", "Union", "Intersect", "Except", "SetOperation") if hasattr(exp, n)
)

# sqlglot dialect names for SQLAlchemy backend names
DIALECTS = {
    "sqlite": "sqlite",
    "postgresql": "postgres",
    "mysql": "mysql",
    "mssql": "tsql",
    "snowflake": "snowflake",
    "bigquery": "bigquery",
    "duckdb": "duckdb",
}


def normalize_generated_sql(sql: str) -> str:
    """Tidy decoder output: collapse whitespace and rejoin split comparison operators."""
    sql = re.sub(r"\s+", " ", sql).strip()
    sql = re.sub(r"([<>!])\s+=", r"\1=", sql)
    sql = re.sub(r"<\s+>", "<>", sql)
    return sql.rstrip(";").strip()


def validate_sql(sql: str, dialect: str | None = "sqlite") -> str:
    """Return the SQL if it is exactly one read-only query, otherwise raise UnsafeSQLError."""
    sql = sql.strip().rstrip(";").strip()
    if not sql:
        raise UnsafeSQLError("The model returned an empty query.")
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except Exception as e:  # ParseError, TokenError (e.g. an unclosed quote), or anything else sqlglot raises
        message = (str(e).splitlines() or [type(e).__name__])[0]
        raise UnsafeSQLError(f"The query could not be parsed: {message}") from e
    if len(statements) != 1:
        raise UnsafeSQLError("Only one statement can run at a time.")
    tree = statements[0]
    if not isinstance(tree, _READ_ROOTS):
        raise UnsafeSQLError(f"Only SELECT queries can run; this is a {tree.key.upper()} statement.")
    blocked = tree.find(*_WRITE_NODES)
    if blocked is not None:
        raise UnsafeSQLError(f"The query contains a {blocked.key.upper()} operation, which is not allowed.")
    return sql
