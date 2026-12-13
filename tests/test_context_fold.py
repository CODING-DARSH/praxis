"""Unit tests for context-budget policies, fold_context tool, and long-horizon tasks."""

from pathlib import Path
from praxis.env.context import apply_context_fold, apply_fifo_truncation, estimate_tokens
from praxis.env.tasks import get_long_horizon_tasks, get_long_horizon_train_tasks
from praxis.env.tools import build_default_registry
from praxis.eval.harness import EvalTask, evaluate_task


def test_fifo_truncation_preserves_head_and_caps_tokens() -> None:
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "goal"},
        {"role": "assistant", "content": "a" * 800},
        {"role": "tool", "content": "b" * 800},
        {"role": "assistant", "content": "final"},
    ]
    trimmed = apply_fifo_truncation(msgs, max_tokens=150)
    assert trimmed[0]["content"] == "sys"
    assert trimmed[1]["content"] == "goal"
    assert estimate_tokens(trimmed) <= 150


def test_context_fold_evicts_middle_verbose_turns() -> None:
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "goal"},
        {"role": "assistant", "content": "read log"},
        {"role": "tool", "content": "NOISE " * 500},
        {"role": "assistant", "content": "fold now"},
    ]
    folded = apply_context_fold(msgs, summary="token=PRAXIS-7741", keep_last_turns=0)
    assert len(folded) == 3
    assert "[Folded Memory]: token=PRAXIS-7741" in folded[2]["content"]
    assert estimate_tokens(folded) < 100


def test_fold_context_tool_executes_and_long_horizon_tasks_exist(tmp_path: Path) -> None:
    reg = build_default_registry(tmp_path)
    ok, obs = reg.execute("fold_context", {"summary": "kept bug line 12", "keep_last_turns": 1})
    assert ok and "Context folded" in obs
    tasks = get_long_horizon_tasks()
    train_tasks = get_long_horizon_train_tasks()
    assert len(tasks) >= 3
    assert set(t.task_id for t in tasks).isdisjoint(t.task_id for t in train_tasks)


def test_harness_overflow_vs_fold_with_mock_client() -> None:
    class MockClient:
        def __init__(self, replies: list[str]) -> None:
            self.replies = iter(replies)

        def generate(self, messages, tools=None) -> str:
            return next(self.replies, "done")

    task = EvalTask(
        task_id="mock_lh",
        category="long_horizon",
        prompt="Read big.txt then write ok.txt",
        setup=lambda ws: (ws / "big.txt").write_text("X" * 4000, encoding="utf-8"),
        verifier=lambda ws: (ws / "ok.txt").is_file(),
    )

    # Without folding, strict 1200-token cap overflows after reading big.txt
    res_none = evaluate_task(
        MockClient(['<tool_call>\n{"name": "read_file", "arguments": {"path": "big.txt"}}\n</tool_call>']),
        task,
        max_turns=4,
        context_policy="none",
        max_context_tokens=1200,
    )
    assert res_none["overflowed"] is True
    assert res_none["passed"] is False

    # With fold_context, agent compresses and completes under budget
    res_fold = evaluate_task(
        MockClient([
            '<tool_call>\n{"name": "read_file", "arguments": {"path": "big.txt"}}\n</tool_call>\n'
            '<tool_call>\n{"name": "fold_context", "arguments": {"summary": "read big.txt", "keep_last_turns": 0}}\n</tool_call>',
            '<tool_call>\n{"name": "write_file", "arguments": {"path": "ok.txt", "content": "ok"}}\n</tool_call>',
            "done",
        ]),
        task,
        max_turns=4,
        context_policy="fold",
        max_context_tokens=1200,
    )
    assert res_fold["overflowed"] is False
    assert res_fold["fold_calls"] == 1
    assert res_fold["passed"] is True
