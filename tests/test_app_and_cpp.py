from __future__ import annotations

import io
import json
import zipfile

from fastapi.testclient import TestClient

from app import memory, server
from praxis.env.context import compact_context_window
from praxis.serving.cpp_engine import (
    cpp_available,
    estimate_turn_tokens_fast,
    extract_tool_call_fast,
)


def test_cpp_engine_extract_and_tokens() -> None:
    assert cpp_available() is True

    wrapped = (
        'Let me create the module.\n'
        '<tool_call>\n{"name": "write_file", "arguments": {"path": "calc.py", "content": "def add(a, b):\\n    return a + b\\n"}}\n</tool_call>'
    )
    parsed = extract_tool_call_fast(wrapped)
    assert parsed is not None
    assert parsed["name"] == "write_file"
    assert parsed["arguments"]["path"] == "calc.py"

    bare = '{"name": "run_cmd", "arguments": {"cmd": "pytest -q"}}'
    parsed_bare = extract_tool_call_fast(bare)
    assert parsed_bare is not None
    assert parsed_bare["name"] == "run_cmd"
    assert parsed_bare["arguments"]["cmd"] == "pytest -q"

    assert extract_tool_call_fast("Just plain text without any tool call.") is None
    assert estimate_turn_tokens_fast("hello world " * 20) > 10


def test_app_session_files_verify_and_download(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(server, "SESSIONS_ROOT", tmp_path / "sessions")
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "praxis.db")
    client = TestClient(server.app)

    home = client.get("/")
    assert home.status_code == 200
    assert "Praxis" in home.text
    assert "/assets/" in home.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "cpp_engine": True}

    sid = client.post("/api/session").json()["session_id"]

    # Write passing module + test
    put_mod = client.put(
        f"/api/file/{sid}",
        json={"path": "math_utils.py", "content": "def square(x: int) -> int:\n    return x * x\n"},
    )
    assert put_mod.status_code == 200

    put_test = client.put(
        f"/api/file/{sid}",
        json={
            "path": "test_math_utils.py",
            "content": "from math_utils import square\n\ndef test_square():\n    assert square(4) == 16\n",
        },
    )
    assert put_test.status_code == 200

    got = client.get(f"/api/file/{sid}", params={"path": "math_utils.py"})
    assert got.status_code == 200
    assert "return x * x" in got.json()["content"]

    # Path traversal blocked
    escape = client.get(f"/api/file/{sid}", params={"path": "../secret.txt"})
    assert escape.status_code == 400

    # Verify passing
    verify_ok = client.post(f"/api/verify/{sid}", json={"command_mode": "auto", "entry_file": None})
    assert verify_ok.status_code == 200
    assert verify_ok.json()["passed"] is True
    assert verify_ok.json()["returncode"] == 0

    # Verify failing
    client.put(
        f"/api/file/{sid}",
        json={
            "path": "test_math_utils.py",
            "content": "from math_utils import square\n\ndef test_square():\n    assert square(4) == 999\n",
        },
    )
    verify_fail = client.post(f"/api/verify/{sid}", json={"command_mode": "auto", "entry_file": None})
    assert verify_fail.status_code == 200
    assert verify_fail.json()["passed"] is False
    assert verify_fail.json()["returncode"] != 0

    # Download zip
    dl = client.get(f"/api/download/{sid}")
    assert dl.status_code == 200
    assert "application/zip" in dl.headers["content-type"]
    with zipfile.ZipFile(io.BytesIO(dl.content)) as zf:
        names = set(zf.namelist())
        assert "math_utils.py" in names
        assert "test_math_utils.py" in names


def test_app_run_sse_stream(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(server, "SESSIONS_ROOT", tmp_path / "sessions")
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "praxis.db")
    client = TestClient(server.app)
    sid = client.post("/api/session").json()["session_id"]

    seen_message_counts: list[int] = []
    replies = iter(
        [
            '<tool_call>\n{"name": "write_file", "arguments": {"path": "hello.py", "content": "print(\'hi\')\\n"}}\n</tool_call>',
            "Created `hello.py` in the sandbox.",
            "Yes, `hello.py` prints `hi`.",
        ]
    )

    def fake_call_model(req, messages):
        seen_message_counts.append(len(messages))
        return next(replies)

    monkeypatch.setattr(server, "_call_model", fake_call_model)

    with client.stream(
        "POST",
        "/api/run",
        json={"session_id": sid, "prompt": "Create a hello world python script"},
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())

    assert "event: status" in body
    assert "event: phase" in body
    assert "event: tool" in body
    assert "event: files" in body
    assert "event: done" in body

    # Follow-up prompt in the same session should retain prior context
    with client.stream(
        "POST",
        "/api/run",
        json={"session_id": sid, "prompt": "What does hello.py print?"},
    ) as resp2:
        assert resp2.status_code == 200
        _ = "".join(resp2.iter_text())

    assert seen_message_counts[-1] > seen_message_counts[0]

    # Verify session listing, search, detail restore, and delete
    sessions = client.get("/api/sessions").json()["sessions"]
    assert any(s["id"] == sid for s in sessions)
    searched = client.get("/api/sessions", params={"q": "hello world"}).json()["sessions"]
    assert any(s["id"] == sid for s in searched)
    detail = client.get(f"/api/session/{sid}").json()
    assert len(detail["items"]) >= 4

    files_resp = client.get(f"/api/files/{sid}").json()
    paths = [f["path"] for f in files_resp["files"]]
    assert "hello.py" in paths

    assert client.delete(f"/api/session/{sid}").json()["deleted"] is True


def test_structured_compaction_and_fts5_recall(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(server, "SESSIONS_ROOT", tmp_path / "sessions")
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "praxis.db")

    # 1. Verify two-stage structured compaction (tool pruning + rolling summary)
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Build an invoice parser module."},
        {
            "role": "assistant",
            "content": '<tool_call>\n{"name": "write_file", "arguments": {"path": "invoice.py", "content": "x=1"}}\n</tool_call>',
        },
        {"role": "tool", "name": "write_file", "content": "Wrote 3 chars to invoice.py"},
        {
            "role": "assistant",
            "content": '<tool_call>\n{"name": "run_cmd", "arguments": {"cmd": "pytest -q"}}\n</tool_call>',
        },
        {"role": "tool", "name": "run_cmd", "content": ("OK line\n" * 60) + "AssertionError: tax mismatch"},
        {"role": "user", "content": "Fix the tax mismatch."},
        {"role": "assistant", "content": "Fixed tax calculation."},
    ]
    pruned, did_prune, prune_msg = compact_context_window(msgs, max_tokens=160, keep_last_turns=1)
    assert did_prune is True
    assert "Pruned" in prune_msg
    assert "AssertionError: tax mismatch" in pruned[5]["content"]

    compacted, did_compact, summary = compact_context_window(msgs, max_tokens=90, keep_last_turns=1)
    assert did_compact is True
    assert "invoice.py" in summary
    assert "[Folded Memory]:" in compacted[2]["content"]

    # 2. Verify FTS5 BM25 cross-session recall & injection into new session
    client = TestClient(server.app)
    s1 = client.post("/api/session").json()["session_id"]
    memory.maybe_set_title(s1, "FastAPI JWT authentication service")
    memory.upsert_distilled_memory(
        s1,
        "FastAPI JWT authentication service",
        "User goals: Build JWT login endpoint | Files touched: auth.py, test_auth.py",
        ["auth.py", "test_auth.py"],
    )

    recalled = client.get("/api/memories", params={"q": "JWT auth"}).json()["memories"]
    assert len(recalled) == 1
    assert recalled[0]["session_id"] == s1

    s2 = client.post("/api/session").json()["session_id"]
    captured_sys: list[str] = []

    def fake_model(req, messages):
        captured_sys.append(messages[0]["content"])
        return "Using the previous JWT pattern."

    monkeypatch.setattr(server, "_call_model", fake_model)
    with client.stream(
        "POST",
        "/api/run",
        json={"session_id": s2, "prompt": "Add refresh tokens to our JWT auth service"},
    ) as resp:
        assert resp.status_code == 200
        _ = "".join(resp.iter_text())

    assert "[Recalled Past Session Memories]:" in captured_sys[0]
    assert "auth.py" in captured_sys[0]
