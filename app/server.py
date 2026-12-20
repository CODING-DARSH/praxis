"""FastAPI backend for the Praxis Agentic Sandbox Workbench."""

import io
import json
import re
import shutil
import subprocess
import sys
import uuid
import zipfile
from pathlib import Path
from typing import Any, Iterator

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import memory
from praxis.env.context import (
    apply_context_fold,
    compact_context_window,
    distill_structured_summary,
    estimate_tokens,
)
from praxis.env.tasks import build_system_prompt
from praxis.env.tools import _safe_resolve, build_default_registry
from praxis.serving.cpp_engine import cpp_available, extract_tool_call_fast

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
SESSIONS_ROOT = Path(__file__).resolve().parents[1] / "outputs" / "sessions"
SESSIONS_ROOT.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Praxis Sandbox Workbench", version="0.2.0")
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    assets_dir = STATIC_DIR / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")


def _session_dir(session_id: str) -> Path:
    if not session_id.replace("-", "").isalnum():
        raise HTTPException(status_code=400, detail="Invalid session_id")
    ws = (SESSIONS_ROOT / session_id).resolve()
    if SESSIONS_ROOT.resolve() not in ws.parents:
        raise HTTPException(status_code=400, detail="Invalid session path")
    ws.mkdir(parents=True, exist_ok=True)
    return ws


def _list_workspace_files(ws: Path) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    for p in sorted(ws.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ws).as_posix()
        if any(part in ("__pycache__", ".pytest_cache", ".git") for part in p.parts):
            continue
        files.append({"path": rel, "size": p.stat().st_size})
    return files


class RunRequest(BaseModel):
    session_id: str
    prompt: str = Field(..., min_length=1)
    backend: str = Field(default="local", description="'local' (vLLM/llama.cpp/Ollama/HF Router) or 'hf'")
    model_name: str = Field(default="darshvit20/praxis-grpo-7b")
    base_url: str = Field(default="http://localhost:8000/v1")
    api_key: str = Field(default="EMPTY")
    adapter_path: str | None = None
    max_turns: int = Field(default=8, ge=1, le=20)
    max_context_tokens: int = Field(default=1536, ge=256, le=32768)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class SaveFileRequest(BaseModel):
    path: str
    content: str


class VerifyRequest(BaseModel):
    command_mode: str = Field(default="auto", description="'auto' (pytest if tests exist else python file) or 'python'")
    entry_file: str | None = None


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _split_thinking(reply: str) -> tuple[str, str]:
    """Extract optional <think>...</think> reasoning block and return (thinking, visible_text)."""
    m = re.search(r"<think>(.*?)</think>", reply, flags=re.DOTALL)
    if not m:
        return "", reply.strip()
    thinking = m.group(1).strip()
    visible = (reply[: m.start()] + reply[m.end() :]).strip()
    return thinking, visible


def _tool_phase_label(name: str, args: dict[str, Any]) -> str:
    if name == "write_file":
        return f"Writing {args.get('path', 'file')}..."
    if name == "read_file":
        return f"Reading {args.get('path', 'file')}..."
    if name == "list_files":
        return "Listing workspace files..."
    if name == "execute_python":
        return "Running Python in sandbox..."
    if name == "run_cmd":
        return f"Running `{str(args.get('cmd', 'command'))[:40]}`..."
    if name == "fold_context":
        return "Folding context window..."
    return f"Running {name}..."


def _call_model(req: RunRequest, messages: list[dict[str, Any]]) -> str:
    if req.backend in ("local", "openai"):
        url = f"{req.base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {req.api_key or 'EMPTY'}"}
        payload = {
            "model": req.model_name,
            "messages": messages,
            "temperature": req.temperature,
            "max_tokens": 512,
        }
        resp = httpx.post(url, json=payload, headers=headers, timeout=120.0)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"].get("content") or ""

    from praxis.serving.client import ModelClient
    client = ModelClient(
        {
            "backend": "hf",
            "model_name": req.model_name,
            "adapter_path": req.adapter_path,
            "temperature": req.temperature,
            "max_new_tokens": 512,
        }
    )
    return client.generate(messages, tools=None)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    idx = STATIC_DIR / "index.html"
    if not idx.is_file():
        return HTMLResponse("<h3>Praxis Workbench UI not found.</h3>", status_code=404)
    return HTMLResponse(idx.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "cpp_engine": cpp_available()}


@app.post("/api/session")
def create_session() -> dict[str, str]:
    sid = uuid.uuid4().hex[:12]
    _session_dir(sid)
    sess = memory.ensure_session(sid)
    return {"session_id": sid, "title": sess["title"]}


@app.get("/api/sessions")
def list_sessions(q: str = Query(default="")) -> dict[str, Any]:
    sessions = memory.search_sessions(q) if q.strip() else memory.list_sessions()
    return {"sessions": sessions}


@app.get("/api/memories")
def list_or_recall_memories(q: str = Query(default="")) -> dict[str, Any]:
    if not q.strip():
        return {"memories": []}
    return {"memories": memory.recall_memories(q)}


@app.get("/api/session/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    ws = _session_dir(session_id)
    detail = memory.get_session_detail(session_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return {
        "session": detail["session"],
        "items": detail["items"],
        "files": _list_workspace_files(ws),
    }


@app.delete("/api/session/{session_id}")
def delete_session(session_id: str) -> dict[str, bool]:
    ws = _session_dir(session_id)
    deleted = memory.delete_session(session_id)
    if ws.is_dir():
        shutil.rmtree(ws, ignore_errors=True)
    return {"deleted": deleted}


@app.get("/api/files/{session_id}")
def list_files(session_id: str) -> dict[str, Any]:
    ws = _session_dir(session_id)
    return {"session_id": session_id, "files": _list_workspace_files(ws)}


@app.get("/api/file/{session_id}")
def read_file(session_id: str, path: str = Query(...)) -> dict[str, Any]:
    ws = _session_dir(session_id)
    try:
        target = _safe_resolve(ws, path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return {"path": path, "content": target.read_text(encoding="utf-8", errors="replace")}


@app.put("/api/file/{session_id}")
def save_file(session_id: str, body: SaveFileRequest) -> dict[str, Any]:
    ws = _session_dir(session_id)
    try:
        target = _safe_resolve(ws, body.path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(body.content, encoding="utf-8")
    return {"saved": body.path, "files": _list_workspace_files(ws)}


@app.post("/api/verify/{session_id}")
def verify_workspace(session_id: str, body: VerifyRequest) -> dict[str, Any]:
    ws = _session_dir(session_id)
    has_tests = any(p.name.startswith("test_") and p.suffix == ".py" for p in ws.rglob("*.py"))

    if body.command_mode == "auto" and has_tests:
        cmd = [sys.executable, "-m", "pytest", "-q"]
        label = "pytest -q"
    elif body.entry_file:
        try:
            target = _safe_resolve(ws, body.entry_file)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Entry file not found")
        cmd = [sys.executable, str(target)]
        label = f"python {body.entry_file}"
    else:
        py_files = [p for p in sorted(ws.glob("*.py")) if not p.name.startswith("test_")]
        if not py_files:
            return {"passed": False, "command": "none", "returncode": 1, "stdout": "", "stderr": "No Python files in workspace to verify."}
        cmd = [sys.executable, str(py_files[0])]
        label = f"python {py_files[0].name}"

    try:
        proc = subprocess.run(cmd, cwd=str(ws), capture_output=True, text=True, timeout=15)
        return {
            "passed": proc.returncode == 0,
            "command": label,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    except subprocess.TimeoutExpired:
        return {"passed": False, "command": label, "returncode": -1, "stdout": "", "stderr": "Execution timed out (15s)."}


@app.get("/api/download/{session_id}")
def download_workspace(session_id: str, path: str | None = Query(default=None)):
    ws = _session_dir(session_id)
    if path:
        try:
            target = _safe_resolve(ws, path)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        if not target.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(str(target), filename=target.name)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in _list_workspace_files(ws):
            zf.write(ws / f["path"], arcname=f["path"])
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename=praxis_{session_id}.zip"},
    )


def _build_system_with_state(
    base_sys: str,
    ws: Path,
    recalled: list[dict[str, Any]],
) -> str:
    parts = [base_sys]
    ws_files = _list_workspace_files(ws)
    if ws_files:
        listing = ", ".join(f"{f['path']} ({f['size']}B)" for f in ws_files[:25])
        parts.append(f"[Current Sandbox Files]: {listing}")
    if recalled:
        mem_lines = [
            f"- {m['title']}: {m['summary']} (files: {m['files_text'] or 'none'})"
            for m in recalled[:2]
        ]
        parts.append("[Recalled Past Session Memories]:\n" + "\n".join(mem_lines))
    return "\n\n".join(parts)


def _persist_session_memory(session_id: str, title: str, messages: list[dict[str, Any]], ws: Path) -> None:
    summary = distill_structured_summary(messages[1:])
    file_paths = [f["path"] for f in _list_workspace_files(ws)]
    memory.upsert_distilled_memory(session_id, title, summary, file_paths)


@app.post("/api/run")
def run_agent(req: RunRequest) -> StreamingResponse:
    ws = _session_dir(req.session_id)
    registry = build_default_registry(ws)
    base_sys = build_system_prompt(registry.schemas())
    existing = memory.load_model_context(req.session_id)
    recalled = memory.recall_memories(req.prompt, exclude_session_id=req.session_id, limit=2)
    sys_prompt = _build_system_with_state(base_sys, ws, recalled)

    if existing:
        messages: list[dict[str, Any]] = existing
        messages[0] = {"role": "system", "content": sys_prompt}
        messages.append({"role": "user", "content": req.prompt})
    else:
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": req.prompt},
        ]

    title = memory.maybe_set_title(req.session_id, req.prompt)
    memory.append_event(req.session_id, ui_kind="user", content=req.prompt)

    def _stream() -> Iterator[str]:
        yield _sse("session", {"session_id": req.session_id, "title": title})
        cur_tokens = estimate_tokens(messages)
        yield _sse("status", {"tokens": cur_tokens, "max_tokens": req.max_context_tokens, "cpp_engine": cpp_available()})

        for turn in range(1, req.max_turns + 1):
            messages[0] = {"role": "system", "content": _build_system_with_state(base_sys, ws, recalled if turn == 1 else [])}
            compacted, did_compact, _ = compact_context_window(
                messages,
                max_tokens=req.max_context_tokens,
                keep_last_turns=2,
            )
            if did_compact:
                messages[:] = compacted
                folded_tok = estimate_tokens(messages)
                memory.append_event(req.session_id, ui_kind="fold", turn=turn, tokens=folded_tok)
                yield _sse("fold", {"turn": turn, "tokens": folded_tok})

            yield _sse("phase", {"turn": turn, "phase": "thinking", "label": f"Thinking (turn {turn})..."})
            try:
                reply = _call_model(req, messages)
            except Exception as e:
                err_msg = f"Model endpoint error: {type(e).__name__}: {e}"
                memory.append_event(req.session_id, ui_kind="error", turn=turn, content=err_msg)
                memory.save_model_context(req.session_id, messages, estimate_tokens(messages))
                yield _sse("error", {"message": err_msg})
                return

            messages.append({"role": "assistant", "content": reply})
            thinking, visible = _split_thinking(reply)
            call = extract_tool_call_fast(reply)
            tok = estimate_tokens(messages)
            memory.append_event(
                req.session_id,
                ui_kind="assistant",
                turn=turn,
                content=visible,
                thinking=thinking,
                has_tool_call=bool(call),
                tokens=tok,
            )
            yield _sse(
                "assistant",
                {
                    "turn": turn,
                    "content": visible,
                    "thinking": thinking,
                    "has_tool_call": bool(call),
                    "tokens": tok,
                },
            )

            if not call:
                memory.save_model_context(req.session_id, messages, tok)
                _persist_session_memory(req.session_id, title, messages, ws)
                yield _sse("files", {"files": _list_workspace_files(ws)})
                yield _sse("done", {"turns": turn, "tokens": tok})
                return

            args = call.get("arguments", {})
            yield _sse("phase", {"turn": turn, "phase": "tool", "name": call["name"], "label": _tool_phase_label(call["name"], args)})
            ok, obs = registry.execute(call["name"], args)
            memory.append_event(
                req.session_id,
                ui_kind="tool",
                turn=turn,
                content=obs,
                tool_name=call["name"],
                arguments=args,
                ok=ok,
            )
            yield _sse("tool", {"turn": turn, "name": call["name"], "arguments": args, "ok": ok, "observation": obs})

            if ok and call["name"] == "fold_context":
                messages[:] = apply_context_fold(
                    messages,
                    summary=str(args.get("summary", "")),
                    keep_last_turns=int(args.get("keep_last_turns", 1)),
                )
                folded_tok = estimate_tokens(messages)
                memory.append_event(req.session_id, ui_kind="fold", turn=turn, tokens=folded_tok)
                yield _sse("fold", {"turn": turn, "tokens": folded_tok})
            else:
                messages.append({"role": "tool", "name": call["name"], "content": obs})

            memory.save_model_context(req.session_id, messages, estimate_tokens(messages))
            yield _sse("files", {"files": _list_workspace_files(ws)})

        final_tok = estimate_tokens(messages)
        memory.save_model_context(req.session_id, messages, final_tok)
        _persist_session_memory(req.session_id, title, messages, ws)
        yield _sse("done", {"turns": req.max_turns, "tokens": final_tok})

    return StreamingResponse(_stream(), media_type="text/event-stream")
