"""Build SQLite databases from a dataset's SQL context and compare query results."""

from __future__ import annotations

import sqlite3
import time
from collections import Counter
from dataclasses import dataclass

QUERY_TIMEOUT_S = 5.0
FLOAT_DIGITS = 4


def split_statements(sql: str) -> list[str]:
    """Split a SQL script into complete statements, respecting quotes and comments."""
    statements: list[str] = []
    buf = ""
    for ch in sql:
        buf += ch
        if ch == ";" and sqlite3.complete_statement(buf):
            stmt = buf.strip()
            if stmt.rstrip(";").strip():
                statements.append(stmt)
            buf = ""
    tail = buf.strip()
    if tail.rstrip(";").strip():
        statements.append(tail)
    return statements


def is_schema_statement(stmt: str) -> bool:
    head = " ".join(stmt.split()[:3]).upper()
    return head.startswith("CREATE TABLE") or head.startswith("CREATE VIEW")


def schema_only(context: str) -> str:
    """The CREATE statements of a context, without the rows: what the model sees."""
    return "\n".join(s for s in split_statements(context) if is_schema_statement(s))


def build_database(context: str) -> sqlite3.Connection:
    """An in-memory database with the context's tables, views and rows. Raises on any error."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(context)
    return conn


@dataclass
class ExecResult:
    ok: bool
    rows: list[tuple] | None = None
    error: str | None = None


def execute(context: str, query: str, timeout_s: float = QUERY_TIMEOUT_S) -> ExecResult:
    """Run one query on a fresh database built from the context."""
    try:
        conn = build_database(context)
    except sqlite3.Error as exc:
        return ExecResult(ok=False, error=f"context: {exc}")
    deadline = time.monotonic() + timeout_s
    # Returning non-zero from the progress handler aborts the running statement.
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    try:
        rows = conn.execute(query).fetchall()
        return ExecResult(ok=True, rows=rows)
    except (sqlite3.Error, sqlite3.Warning, ValueError, OverflowError) as exc:
        return ExecResult(ok=False, error=str(exc))
    finally:
        conn.close()


def normalise_value(v):
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return round(float(v), FLOAT_DIGITS)
    if isinstance(v, bytes):
        return v.hex()
    return v


def normalise_rows(rows: list[tuple]) -> list[tuple]:
    return [tuple(normalise_value(v) for v in row) for row in rows]


def ends_with_order_by(query: str) -> bool:
    """True when the outermost query has an ORDER BY, so row order is part of the answer."""
    depth = 0
    in_quote: str | None = None
    tokens: list[str] = []
    word = ""
    for ch in query:
        if in_quote:
            if ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"', "`"):
            in_quote = ch
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch.isalnum() or ch == "_":
            word += ch
        else:
            if word and depth == 0:
                tokens.append(word.upper())
            word = ""
    if word and depth == 0:
        tokens.append(word.upper())
    return any(a == "ORDER" and b == "BY" for a, b in zip(tokens, tokens[1:], strict=False))


def results_match(reference: list[tuple], predicted: list[tuple], ordered: bool) -> bool:
    ref = normalise_rows(reference)
    pred = normalise_rows(predicted)
    if ordered:
        return ref == pred
    return Counter(ref) == Counter(pred)


def is_informative(rows: list[tuple]) -> bool:
    """A reference result that a wrong query is unlikely to reproduce by accident."""
    if not rows:
        return False
    return not all(v is None for row in rows for v in row)
