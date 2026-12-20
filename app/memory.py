"""SQLite FTS5 (BM25) distilled memory and multi-chat persistence for Praxis."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parents[1] / "outputs" / "praxis.db"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fts_query(raw: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]+", raw)
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"' for t in tokens[:12])


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            context_tokens INTEGER NOT NULL DEFAULT 0,
            context_json TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            ui_kind TEXT NOT NULL,
            turn INTEGER NOT NULL DEFAULT 0,
            content TEXT NOT NULL DEFAULT '',
            thinking TEXT NOT NULL DEFAULT '',
            has_tool_call INTEGER NOT NULL DEFAULT 0,
            tool_name TEXT,
            arguments_json TEXT,
            ok INTEGER NOT NULL DEFAULT 1,
            tokens INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS memories (
            session_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            summary TEXT NOT NULL,
            files_text TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
            session_id UNINDEXED,
            title,
            summary,
            files_text,
            tokenize='porter unicode61'
        )
        """
    )
    conn.commit()
    return conn


def ensure_session(session_id: str, title: str = "New Chat") -> dict[str, Any]:
    now = _now_iso()
    with _connect() as conn:
        row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO sessions (id, title, created_at, updated_at, context_tokens) VALUES (?, ?, ?, ?, 0)",
                (session_id, title, now, now),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return dict(row)


def maybe_set_title(session_id: str, first_prompt: str) -> str:
    clean = " ".join(first_prompt.strip().split())
    new_title = clean[:52] + ("..." if len(clean) > 52 else "")
    with _connect() as conn:
        row = conn.execute("SELECT title FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if row and row["title"] == "New Chat" and new_title:
            conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                (new_title, _now_iso(), session_id),
            )
            conn.commit()
            return new_title
        return row["title"] if row else new_title


def list_sessions(limit: int = 50) -> list[dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, title, created_at, updated_at, context_tokens FROM sessions ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def upsert_distilled_memory(
    session_id: str,
    title: str,
    summary: str,
    files: list[str],
) -> None:
    """Persist distilled session memory and update the FTS5 BM25 index."""
    now = _now_iso()
    files_text = ", ".join(files)
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO memories (session_id, title, summary, files_text, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                title=excluded.title,
                summary=excluded.summary,
                files_text=excluded.files_text,
                updated_at=excluded.updated_at
            """,
            (session_id, title, summary, files_text, now),
        )
        conn.execute("DELETE FROM memories_fts WHERE session_id = ?", (session_id,))
        conn.execute(
            "INSERT INTO memories_fts (session_id, title, summary, files_text) VALUES (?, ?, ?, ?)",
            (session_id, title, summary, files_text),
        )
        conn.commit()


def recall_memories(
    query: str,
    *,
    exclude_session_id: str | None = None,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Retrieve top-k relevant distilled memories ranked by SQLite FTS5 BM25."""
    fts_q = _fts_query(query)
    if not fts_q:
        return []
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT m.session_id, m.title, m.summary, m.files_text, m.updated_at,
                   bm25(memories_fts) AS rank
            FROM memories_fts
            JOIN memories m ON m.session_id = memories_fts.session_id
            WHERE memories_fts MATCH ?
              AND (? IS NULL OR m.session_id != ?)
            ORDER BY rank ASC
            LIMIT ?
            """,
            (fts_q, exclude_session_id, exclude_session_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]


def search_sessions(query: str, limit: int = 20) -> list[dict[str, Any]]:
    """Search sessions using BM25 over distilled memories + titles."""
    fts_q = _fts_query(query)
    if not fts_q:
        return list_sessions(limit=limit)
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT s.id, s.title, s.created_at, s.updated_at, s.context_tokens
            FROM memories_fts
            JOIN sessions s ON s.id = memories_fts.session_id
            WHERE memories_fts MATCH ?
            ORDER BY bm25(memories_fts) ASC
            LIMIT ?
            """,
            (fts_q, limit),
        ).fetchall()
        return [dict(r) for r in rows]


def append_event(
    session_id: str,
    *,
    ui_kind: str,
    turn: int = 0,
    content: str = "",
    thinking: str = "",
    has_tool_call: bool = False,
    tool_name: str | None = None,
    arguments: dict[str, Any] | None = None,
    ok: bool = True,
    tokens: int = 0,
) -> None:
    now = _now_iso()
    ensure_session(session_id)
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO events (
                session_id, ui_kind, turn, content, thinking,
                has_tool_call, tool_name, arguments_json, ok, tokens, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                ui_kind,
                turn,
                content,
                thinking,
                1 if has_tool_call else 0,
                tool_name,
                json.dumps(arguments or {}),
                1 if ok else 0,
                tokens,
                now,
            ),
        )
        conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
        conn.commit()


def save_model_context(session_id: str, messages: list[dict[str, Any]], tokens: int) -> None:
    now = _now_iso()
    ensure_session(session_id)
    with _connect() as conn:
        conn.execute(
            "UPDATE sessions SET context_json = ?, context_tokens = ?, updated_at = ? WHERE id = ?",
            (json.dumps(messages), tokens, now, session_id),
        )
        conn.commit()


def load_model_context(session_id: str) -> list[dict[str, Any]] | None:
    with _connect() as conn:
        row = conn.execute("SELECT context_json FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if not row or not row["context_json"]:
            return None
        return json.loads(row["context_json"])


def get_session_detail(session_id: str) -> dict[str, Any] | None:
    with _connect() as conn:
        sess = conn.execute(
            "SELECT id, title, created_at, updated_at, context_tokens FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if sess is None:
            return None
        rows = conn.execute(
            "SELECT * FROM events WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()

    ui_items: list[dict[str, Any]] = []
    for r in rows:
        kind = r["ui_kind"]
        item_id = f"db-{r['id']}"
        if kind == "user":
            ui_items.append({"id": item_id, "kind": "user", "content": r["content"]})
        elif kind == "assistant":
            ui_items.append(
                {
                    "id": item_id,
                    "kind": "assistant",
                    "turn": r["turn"],
                    "content": r["content"],
                    "thinking": r["thinking"],
                    "hasToolCall": bool(r["has_tool_call"]),
                }
            )
        elif kind == "tool":
            ui_items.append(
                {
                    "id": item_id,
                    "kind": "tool",
                    "turn": r["turn"],
                    "name": r["tool_name"] or "",
                    "arguments": json.loads(r["arguments_json"] or "{}"),
                    "ok": bool(r["ok"]),
                    "observation": r["content"],
                }
            )
        elif kind == "fold":
            ui_items.append({"id": item_id, "kind": "fold", "turn": r["turn"], "tokens": r["tokens"]})
        elif kind == "error":
            ui_items.append({"id": item_id, "kind": "error", "message": r["content"]})

    return {"session": dict(sess), "items": ui_items}


def delete_session(session_id: str) -> bool:
    with _connect() as conn:
        conn.execute("DELETE FROM events WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM memories WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM memories_fts WHERE session_id = ?", (session_id,))
        cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        conn.commit()
        return cur.rowcount > 0
