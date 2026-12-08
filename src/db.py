import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, Iterator

from src.config import get_settings


@contextmanager
def db_session() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(
        get_settings().database_file, timeout=10, check_same_thread=False
    )
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _ensure_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
    """Additive migration for databases created before a column existed."""
    existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
    for name, decl in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")


def init_db() -> None:
    get_settings().database_file.parent.mkdir(parents=True, exist_ok=True)
    with db_session() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS rag_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            route TEXT,
            used_web INTEGER DEFAULT 0,
            support_status TEXT,
            usefulness TEXT,
            trace_json TEXT,
            sources_json TEXT
        )""")
        _ensure_columns(conn, "rag_audit", {"thread_id": "TEXT", "latency_ms": "INTEGER"})
        conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_created ON rag_audit(created_at)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_route ON rag_audit(route)")

        conn.execute("""
        CREATE TABLE IF NOT EXISTS runbooks (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            filename TEXT NOT NULL,
            file_path TEXT NOT NULL,
            sha256 TEXT NOT NULL UNIQUE,
            size_bytes INTEGER NOT NULL,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            vector_ids_json TEXT NOT NULL DEFAULT '[]',
            status TEXT NOT NULL DEFAULT 'indexed',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )""")


def save_audit(question: str, result: dict[str, Any], thread_id: str, latency_ms: int) -> int:
    with db_session() as conn:
        cur = conn.execute(
            """INSERT INTO rag_audit
            (created_at, thread_id, question, answer, route, used_web,
             support_status, usefulness, latency_ms, trace_json, sources_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                _now(),
                thread_id,
                question,
                result.get("answer", ""),
                result.get("route", ""),
                int(bool(result.get("used_web_search"))),
                result.get("support_status", ""),
                result.get("usefulness", ""),
                latency_ms,
                json.dumps(result.get("trace", []), ensure_ascii=False),
                json.dumps(result.get("sources", []), ensure_ascii=False),
            ),
        )
        lastrowid = cur.lastrowid
        
        if lastrowid is None:
            raise RuntimeError("Failed to retrieve inserted audit record ID")

        return int(lastrowid)


_LIST_COLUMNS = (
    "id, created_at, thread_id, question, route, used_web, "
    "support_status, usefulness, latency_ms"
)


def list_audits(
    limit: int = 25,
    offset: int = 0,
    route: str | None = None,
    status: str | None = None,
    q: str | None = None,
) -> dict[str, Any]:
    clauses: list[str] = []
    params: list[Any] = []
    if route:
        clauses.append("route = ?")
        params.append(route)
    if status:
        clauses.append("support_status = ?")
        params.append(status)
    if q:
        clauses.append("(question LIKE ? OR answer LIKE ?)")
        params += [f"%{q}%", f"%{q}%"]
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""

    with db_session() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM rag_audit {where}", params).fetchone()[0]
        rows = conn.execute(
            f"SELECT {_LIST_COLUMNS} FROM rag_audit {where} ORDER BY id DESC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        ).fetchall()

    items = []
    for row in rows:
        item = dict(row)
        item["used_web"] = bool(item["used_web"])
        items.append(item)
    return {"items": items, "total": total}


def get_audit(audit_id: int) -> dict[str, Any] | None:
    with db_session() as conn:
        row = conn.execute("SELECT * FROM rag_audit WHERE id = ?", (audit_id,)).fetchone()
    if row is None:
        return None
    item = dict(row)
    item["used_web"] = bool(item["used_web"])
    item["trace"] = json.loads(item.pop("trace_json") or "[]")
    item["sources"] = json.loads(item.pop("sources_json") or "[]")
    return item


def audit_stats() -> dict[str, Any]:
    with db_session() as conn:
        row = conn.execute("""
            SELECT
                COUNT(*) AS total,
                AVG(latency_ms) AS avg_latency_ms,
                AVG(COALESCE(used_web, 0)) AS web_rate,
                AVG(CASE WHEN support_status = 'fully_supported' THEN 1.0 ELSE 0.0 END) AS supported_rate,
                COALESCE(SUM(CASE WHEN route = 'Error' THEN 1 ELSE 0 END), 0) AS errors
            FROM rag_audit
        """).fetchone()
    return dict(row)