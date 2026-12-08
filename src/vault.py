import hashlib
import json
import logging
import re
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config import ROOT
from src.db import db_session
from src.ingestion import SUPPORTED, index_file, namespace
from src.vectorstore import ensure_index

log = logging.getLogger("cloudops.vault")

VAULT_DIR = ROOT / "vault"
DOCUMENTS_DIR = ROOT / "documents"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

_ID_RE = re.compile(r"^[0-9a-f]{12}$")
_UNSAFE = re.compile(r"[^A-Za-z0-9._ -]+")
_HIDDEN = {"file_path", "sha256", "vector_ids_json"}


class VaultError(Exception):
    """Expected, user-facing failure such as a bad file or missing data."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _present(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k not in _HIDDEN}


def _safe_name(name: str) -> str:
    base = _UNSAFE.sub("-", Path(name).name).strip(" .-")
    return (base or "runbook")[:120]


def _title_for(path: Path) -> str:
    if path.suffix.lower() in {".md", ".txt"}:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                return stripped[2:].strip()[:160]
    title = path.stem.replace("-", " ").replace("_", " ").strip().title()
    return title[:160] or path.name


def _valid_id(runbook_id: str) -> bool:
    return bool(_ID_RE.match(runbook_id))


def _load_row(runbook_id: str) -> dict[str, Any] | None:
    with db_session() as conn:
        row = conn.execute("SELECT * FROM runbooks WHERE id = ?", (runbook_id,)).fetchone()
    return dict(row) if row else None


def _delete_vectors(ids: list[str]) -> None:
    if not ids:
        return
    index = ensure_index()
    for start in range(0, len(ids), 500):
        index.delete(ids=ids[start : start + 500], namespace=namespace())


def _set_index_state(runbook_id: str, vector_ids: list[str], status: str) -> None:
    with db_session() as conn:
        conn.execute(
            """UPDATE runbooks
               SET chunk_count = ?, vector_ids_json = ?, status = ?, updated_at = ?
               WHERE id = ?""",
            (len(vector_ids), json.dumps(vector_ids), status, _now(), runbook_id),
        )


def _rollback_partial(vector_ids: list[str], folder: Path) -> None:
    try:
        _delete_vectors(vector_ids)
    except Exception:
        log.exception("Could not remove vectors during rollback")
    shutil.rmtree(folder, ignore_errors=True)


def add_runbook(content: bytes, original_name: str) -> tuple[dict[str, Any], bool]:
    """Store, index, and register a runbook. Returns (runbook, already_existed)."""
    if Path(original_name).suffix.lower() not in SUPPORTED:
        raise VaultError("Supported formats: PDF, TXT, MD, DOCX")
    if not content:
        raise VaultError("The uploaded file is empty")
    if len(content) > MAX_UPLOAD_BYTES:
        raise VaultError("File exceeds the 10 MB limit")

    digest = hashlib.sha256(content).hexdigest()
    with db_session() as conn:
        existing = conn.execute("SELECT * FROM runbooks WHERE sha256 = ?", (digest,)).fetchone()
    if existing:
        return _present(dict(existing)), True

    runbook_id = uuid.uuid4().hex[:12]
    folder = VAULT_DIR / runbook_id
    stored = folder / _safe_name(original_name)
    vector_ids: list[str] = []
    try:
        folder.mkdir(parents=True)
        stored.write_bytes(content)
        vector_ids = index_file(stored)
        if not vector_ids:
            raise VaultError("No readable text found. Scanned PDFs need OCR first.")
        now = _now()
        with db_session() as conn:
            conn.execute(
                """INSERT INTO runbooks
                   (id, title, filename, file_path, sha256, size_bytes,
                    chunk_count, vector_ids_json, status, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'indexed', ?, ?)""",
                (
                    runbook_id,
                    _title_for(stored),
                    stored.name,
                    stored.relative_to(ROOT).as_posix(),
                    digest,
                    len(content),
                    len(vector_ids),
                    json.dumps(vector_ids),
                    now,
                    now,
                ),
            )
    except Exception:
        _rollback_partial(vector_ids, folder)
        raise
    row = _load_row(runbook_id)
    
    if row is None:
        raise RuntimeError(f"Failed to retrieve runbook: {runbook_id}")
    
    return _present(row), False


def list_runbooks() -> list[dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute("SELECT * FROM runbooks ORDER BY title COLLATE NOCASE").fetchall()
    return [_present(dict(r)) for r in rows]


def get_runbook(runbook_id: str) -> dict[str, Any] | None:
    if not _valid_id(runbook_id):
        return None
    row = _load_row(runbook_id)
    return _present(row) if row else None


def delete_runbook(runbook_id: str) -> bool:
    if not _valid_id(runbook_id):
        return False
    row = _load_row(runbook_id)
    if row is None:
        return False
    # Vectors go first: if this fails, the row and file remain and the user can retry.
    _delete_vectors(json.loads(row["vector_ids_json"]))
    with db_session() as conn:
        conn.execute("DELETE FROM runbooks WHERE id = ?", (runbook_id,))
    shutil.rmtree(VAULT_DIR / runbook_id, ignore_errors=True)
    return True


def reindex_runbook(runbook_id: str) -> dict[str, Any] | None:
    if not _valid_id(runbook_id):
        return None
    row = _load_row(runbook_id)
    if row is None:
        return None

    path = ROOT / row["file_path"]
    if not path.exists():
        raise VaultError("The stored file is missing from the vault")

    _delete_vectors(json.loads(row["vector_ids_json"]))
    try:
        vector_ids = index_file(path)
    except Exception:
        _set_index_state(runbook_id, [], "failed")
        raise
    if not vector_ids:
        _set_index_state(runbook_id, [], "failed")
        raise VaultError("No readable text found in the stored file")

    _set_index_state(runbook_id, vector_ids, "indexed")
    return get_runbook(runbook_id)


def sync_seed_documents() -> dict[str, list[str]]:
    """Register files in ./documents. Idempotent: content already in the vault is skipped."""
    added: list[str] = []
    skipped: list[str] = []
    if not DOCUMENTS_DIR.exists():
        return {"added": added, "skipped": skipped}
    for path in sorted(DOCUMENTS_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            _, duplicate = add_runbook(path.read_bytes(), path.name)
            (skipped if duplicate else added).append(path.name)
    return {"added": added, "skipped": skipped}