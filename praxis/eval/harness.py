"""Closed-loop multi-turn evaluation harness with deterministic verification."""

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from praxis.env.registry import parse_tool_calls
from praxis.env.tools import build_default_registry
from praxis.serving.client import ModelClient


@dataclass
class EvalTask:
    task_id: str
    category: str
    prompt: str
    verifier: Callable[[Path], bool]
    setup: Callable[[Path], None] = field(default=lambda ws: None)


def _default_benchmark_tasks() -> list[EvalTask]:
    """Held-out deterministic tasks covering coding, file ops, composition, and recovery."""

    def setup_buggy_math(ws: Path) -> None:
        (ws / "math_utils.py").write_text("def multiply(a, b):\n    return a + b\n", encoding="utf-8")

    def verify_fixed_math(ws: Path) -> bool:
        p = ws / "math_utils.py"
        if not p.is_file():
            return False
        ns: dict = {}
        exec(p.read_text(encoding="utf-8"), ns)
        return "multiply" in ns and ns["multiply"](6, 7) == 42

    def setup_nested_secret(ws: Path) -> None:
        (ws / "notes").mkdir(parents=True, exist_ok=True)
        (ws / "notes" / "key.txt").write_text("PRAXIS-9042", encoding="utf-8")

    def verify_copied_secret(ws: Path) -> bool:
        out = ws / "extracted.txt"
        return out.is_file() and "PRAXIS-9042" in out.read_text(encoding="utf-8")

    return [
        EvalTask(
            task_id="code_write_sum",
            category="coding",
            prompt="Write a Python script `calc.py` that prints 17 + 25, then run it to verify.",
            verifier=lambda ws: (ws / "calc.py").is_file(),
        ),
        EvalTask(
            task_id="code_fix_bug",
            category="debugging",
            prompt="Inspect `math_utils.py`, fix the bug in `multiply(a, b)`, and verify with Python that `multiply(6, 7) == 42`.",
            setup=setup_buggy_math,
            verifier=verify_fixed_math,
        ),
        EvalTask(
            task_id="fs_recover_and_copy",
            category="recovery",
            prompt="Read `secret.txt` and write its contents to `extracted.txt`. If it isn't in the root, list files to find it.",
            setup=setup_nested_secret,
            verifier=verify_copied_secret,
        ),
        EvalTask(
            task_id="data_json_summary",
            category="data",
            prompt="Create `data.json` containing `[10, 20, 30, 40]` and use Python to write their average into `avg.txt`.",
            verifier=lambda ws: (ws / "avg.txt").is_file() and "25" in (ws / "avg.txt").read_text(encoding="utf-8"),
        ),
    ]


def evaluate_task(client: ModelClient, task: EvalTask, max_turns: int = 8) -> dict:
    with tempfile.TemporaryDirectory() as tmpdir:
        ws = Path(tmpdir)
        task.setup(ws)
        registry = build_default_registry(ws)
        tools_block = "\n".join(json.dumps(s["function"]) for s in registry.schemas())
        sys_prompt = (
            "You are a helpful assistant with access to tools.\n\n"
            f"Available tools:\n{tools_block}\n\n"
            'To call a tool, wrap JSON in <tool_call>{"name": ..., "arguments": {...}}</tool_call>.'
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": task.prompt},
        ]

        tool_calls_count = 0
        tool_errors = 0
        recovered = False
        had_prior_error = False

        for _ in range(max_turns):
            reply = client.generate(messages, tools=None)
            messages.append({"role": "assistant", "content": reply})

            calls = parse_tool_calls(reply)
            if not calls:
                break

            for call in calls:
                tool_calls_count += 1
                ok, obs = registry.execute(call["name"], call.get("arguments", {}))
                if not ok:
                    tool_errors += 1
                    had_prior_error = True
                elif had_prior_error:
                    recovered = True
                    had_prior_error = False

                messages.append({"role": "tool", "name": call["name"], "content": obs})

        passed = task.verifier(ws)
        return {
            "task_id": task.task_id,
            "category": task.category,
            "passed": passed,
            "tool_calls": tool_calls_count,
            "tool_errors": tool_errors,
            "recovered": recovered,
        }


def run_eval(cfg: dict) -> None:
    client = ModelClient(cfg)
    tasks = _default_benchmark_tasks()
    results = [evaluate_task(client, t, max_turns=cfg.get("max_turns", 8)) for t in tasks]

    out_path = Path(cfg.get("output_path", "outputs/eval_results.jsonl"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    pass_rate = sum(r["passed"] for r in results) / max(len(results), 1)
    avg_calls = sum(r["tool_calls"] for r in results) / max(len(results), 1)
    print(f"Evaluated {len(results)} tasks | Pass@1: {pass_rate:.1%} | Avg tool calls: {avg_calls:.1f} | Saved to {out_path}")
