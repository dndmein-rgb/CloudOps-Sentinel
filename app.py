import logging
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from src.db import audit_stats, get_audit, init_db, list_audits, save_audit
from src.models import ChatRequest, ChatResponse
from src.self_rag import run_self_rag
from src.vault import (
    MAX_UPLOAD_BYTES,
    VaultError,
    add_runbook,
    delete_runbook,
    get_runbook,
    list_runbooks,
    reindex_runbook,
)

load_dotenv()  # Load environment variables from .env file

log = logging.getLogger("cloudops")
ROOT = Path(__file__).resolve().parent

app = FastAPI(
    title="CloudOps Sentinel - Enterprise Incident Response Self-RAG Copilot",
    version="2.1.0",
    description="Self-RAG copilot for cloud operations, production troubleshooting, and incident-response runbooks.",
)
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")
templates = Jinja2Templates(directory=str(ROOT / "templates"))


@app.on_event("startup")
def startup():
    init_db()


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _record(question: str, result: dict, thread_id: str, latency_ms: int) -> int | None:
    """Audit writes must never break the user's request."""
    try:
        return save_audit(question, result, thread_id, latency_ms)
    except Exception:
        log.exception("Failed to write audit record")
        return None


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={})


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "cloudops-sentinel-self-rag"}


# ---------------------------------------------------------------------------
# Copilot
# ---------------------------------------------------------------------------

@app.post("/api/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest):
    question = payload.question.strip()
    thread_id = payload.thread_id.strip()
    started = time.perf_counter()

    try:
        result = await run_in_threadpool(run_self_rag, question, thread_id)
    except Exception:
        log.exception("Self-RAG run failed")
        failed = {"answer": "", "route": "Error", "support_status": "error"}
        await run_in_threadpool(_record, question, failed, thread_id, _elapsed_ms(started))
        raise HTTPException(
            status_code=500,
            detail="The copilot could not complete this request. Check server logs.",
        )

    latency = _elapsed_ms(started)
    audit_id = await run_in_threadpool(_record, question, result, thread_id, latency)
    return ChatResponse(**result, latency_ms=latency, audit_id=audit_id)


# ---------------------------------------------------------------------------
# Runbook vault
# ---------------------------------------------------------------------------

@app.get("/api/runbooks")
def runbooks():
    return list_runbooks()


@app.post("/api/runbooks")
async def upload_runbook(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")
    # Read one byte past the limit so oversized files are detected without loading them whole.
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    try:
        runbook, duplicate = await run_in_threadpool(add_runbook, content, file.filename)
    except VaultError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        log.exception("Runbook indexing failed")
        raise HTTPException(status_code=500, detail="Indexing failed. Check server logs.")
    return {**runbook, "duplicate": duplicate}


@app.get("/api/runbooks/{runbook_id}")
def runbook_detail(runbook_id: str):
    runbook = get_runbook(runbook_id)
    if runbook is None:
        raise HTTPException(status_code=404, detail="Runbook not found")
    return runbook


@app.delete("/api/runbooks/{runbook_id}")
def runbook_delete(runbook_id: str):
    if not delete_runbook(runbook_id):
        raise HTTPException(status_code=404, detail="Runbook not found")
    return {"deleted": runbook_id}


@app.post("/api/runbooks/{runbook_id}/reindex")
async def runbook_reindex(runbook_id: str):
    try:
        runbook = await run_in_threadpool(reindex_runbook, runbook_id)
    except VaultError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        log.exception("Reindex failed")
        raise HTTPException(status_code=500, detail="Reindex failed. Check server logs.")
    if runbook is None:
        raise HTTPException(status_code=404, detail="Runbook not found")
    return runbook


# ---------------------------------------------------------------------------
# Audit trail
# Declared before /api/audits/{audit_id} so "stats" is not parsed as an id.
# ---------------------------------------------------------------------------

@app.get("/api/audits")
def audits(
    limit: int = Query(25, ge=1, le=100),
    offset: int = Query(0, ge=0),
    route: str | None = Query(None, max_length=64),
    status: str | None = Query(None, max_length=64),
    q: str | None = Query(None, max_length=200),
):
    return list_audits(limit=limit, offset=offset, route=route, status=status, q=q)


@app.get("/api/audits/stats")
def audits_stats():
    return audit_stats()


@app.get("/api/audits/{audit_id}")
def audit_detail(audit_id: int):
    record = get_audit(audit_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Audit record not found")
    return record


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8080, reload=True)