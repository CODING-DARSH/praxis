"""Context-window budget tracking, observation pruning, and structured context folding."""

import json
import re
from typing import Any, Literal

ContextPolicy = Literal["none", "fifo", "fold"]


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Fast deterministic token estimator (~4 chars per token + per-turn overhead)."""
    return sum(max(1, len(m.get("content") or "") // 4) + 6 for m in messages)


def apply_fifo_truncation(messages: list[dict[str, Any]], max_tokens: int) -> list[dict[str, Any]]:
    """Naive FIFO baseline: drop oldest non-system turns after initial user prompt until under budget."""
    if estimate_tokens(messages) <= max_tokens or len(messages) <= 2:
        return messages

    # Preserve system prompt (index 0) and original user task (index 1) if present.
    head = messages[:2] if messages[0].get("role") == "system" else messages[:1]
    tail = list(messages[len(head):])
    while len(tail) > 1 and estimate_tokens(head + tail) > max_tokens:
        tail.pop(0)
    return head + tail


def apply_context_fold(
    messages: list[dict[str, Any]],
    summary: str,
    keep_last_turns: int = 1,
) -> list[dict[str, Any]]:
    """Evict middle verbose history and replace it with a compact folded-memory turn."""
    head = messages[:2] if messages and messages[0].get("role") == "system" else messages[:1]
    body = messages[len(head):]
    keep_count = max(0, keep_last_turns * 2)
    kept_tail = body[-keep_count:] if keep_count > 0 and len(body) > keep_count else []

    memory_msg = {
        "role": "system",
        "content": f"[Folded Memory]: {summary.strip()}",
    }
    return [*head, memory_msg, *kept_tail]


def prune_stale_tool_outputs(
    messages: list[dict[str, Any]],
    keep_recent: int = 4,
    max_chars: int = 320,
) -> tuple[list[dict[str, Any]], bool]:
    """Compress verbose tool outputs outside the recent turn window while keeping key signal lines."""
    if len(messages) <= keep_recent:
        return list(messages), False

    cutoff = len(messages) - keep_recent
    changed = False
    out: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        content = msg.get("content") or ""
        if idx < cutoff and msg.get("role") == "tool" and len(content) > max_chars and not content.startswith("[pruned "):
            lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
            key_line = next(
                (ln for ln in lines if any(k in ln.lower() for k in ("error", "fail", "passed", "exception", "traceback"))),
                lines[0] if lines else "",
            )
            name = msg.get("name") or "tool"
            stub = f"[pruned {name} output ({len(content)} chars): {key_line[:180]}]"
            out.append({**msg, "content": stub})
            changed = True
        else:
            out.append(msg)
    return out, changed


def distill_structured_summary(evicted_messages: list[dict[str, Any]], prior_summary: str = "") -> str:
    """Build a structured rolling summary from evicted turns and any prior folded memory."""
    goals: list[str] = []
    files: list[str] = []
    checks: list[str] = []
    notes: list[str] = []

    for msg in evicted_messages:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role == "system" and content.startswith("[Folded Memory]:"):
            prior_summary = content.removeprefix("[Folded Memory]:").strip()
            continue
        if role == "user":
            goals.append(" ".join(content.split())[:140])
        elif role == "assistant":
            for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, flags=re.DOTALL):
                try:
                    call = json.loads(m.group(1))
                    cname = call.get("name", "")
                    args = call.get("arguments") or {}
                    if cname in ("write_file", "read_file") and args.get("path"):
                        p = str(args["path"])
                        if p not in files:
                            files.append(p)
                    elif cname in ("run_cmd", "execute_python"):
                        cmd = str(args.get("cmd") or args.get("code") or "").splitlines()[0][:80]
                        if cmd:
                            checks.append(f"{cname}: {cmd}")
                except json.JSONDecodeError:
                    pass
            clean = re.sub(r"<tool_call>.*?</tool_call>", "", content, flags=re.DOTALL).strip()
            clean = re.sub(r"<think>.*?</think>", "", clean, flags=re.DOTALL).strip()
            if clean:
                notes.append(" ".join(clean.split())[:160])

    sections: list[str] = []
    if prior_summary:
        sections.append(f"Prior state: {prior_summary[:500]}")
    if goals:
        sections.append("User goals: " + " | ".join(goals[-4:]))
    if files:
        sections.append("Files touched: " + ", ".join(files[:12]))
    if checks:
        sections.append("Checks run: " + " ; ".join(checks[-4:]))
    if notes:
        sections.append("Key progress: " + " | ".join(notes[-3:]))
    return "\n".join(sections) if sections else "Earlier turns compacted."


def compact_context_window(
    messages: list[dict[str, Any]],
    max_tokens: int,
    keep_last_turns: int = 2,
) -> tuple[list[dict[str, Any]], bool, str]:
    """Two-stage compaction: prune stale tool outputs first, then roll evicted turns into structured memory."""
    budget = int(max_tokens * 0.85)
    pruned, did_prune = prune_stale_tool_outputs(messages, keep_recent=max(2, keep_last_turns * 2))
    if estimate_tokens(pruned) <= budget:
        return pruned, did_prune, "Pruned stale tool observations." if did_prune else ""

    head = pruned[:2] if pruned and pruned[0].get("role") == "system" else pruned[:1]
    body = pruned[len(head):]
    keep_count = max(0, keep_last_turns * 2)
    if len(body) <= keep_count:
        return pruned, did_prune, "Pruned stale tool observations." if did_prune else ""

    evicted = body[:-keep_count] if keep_count > 0 else body
    summary = distill_structured_summary(evicted)
    folded = apply_context_fold(pruned, summary=summary, keep_last_turns=keep_last_turns)
    return folded, True, summary
