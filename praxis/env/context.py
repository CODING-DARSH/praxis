"""Context-window budget tracking, FIFO truncation baseline, and learned context folding."""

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
