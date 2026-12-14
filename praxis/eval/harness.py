"""Closed-loop multi-turn evaluation harness with deterministic verification."""

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from praxis.env.context import apply_context_fold, apply_fifo_truncation, estimate_tokens
from praxis.env.registry import parse_tool_calls
from praxis.env.suite_100 import get_praxis_100_tasks
from praxis.env.tasks import build_system_prompt, get_long_horizon_tasks
from praxis.env.tools import build_default_registry
from praxis.serving.client import ModelClient


@dataclass
class EvalTask:
    task_id: str
    category: str
    prompt: str
    verifier: Callable[[Path], bool]
    setup: Callable[[Path], None] = field(default=lambda ws: None)
    tier: str = "standard"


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

    def setup_pytest_bug(ws: Path) -> None:
        (ws / "app").mkdir(parents=True, exist_ok=True)
        (ws / "app" / "calc.py").write_text("def divide(a, b):\n    return a * b\n", encoding="utf-8")
        (ws / "test_calc.py").write_text(
            "from app.calc import divide\n\ndef test_divide():\n    assert divide(20, 4) == 5\n",
            encoding="utf-8",
        )

    def verify_pytest_bug(ws: Path) -> bool:
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=str(ws), capture_output=True, timeout=10)
        return proc.returncode == 0

    def setup_orders_csv(ws: Path) -> None:
        (ws / "orders.csv").write_text("id,amount,active\n1,15,true\n2,99,false\n3,35,true\n", encoding="utf-8")

    def setup_nested_env(ws: Path) -> None:
        (ws / "services" / "api").mkdir(parents=True, exist_ok=True)
        (ws / "services" / "api" / "config.json").write_text('{"timeout": 30, "mode": "prod"}', encoding="utf-8")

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
        EvalTask(
            task_id="hard_fix_pytest_suite",
            category="debugging",
            prompt="Run or inspect `test_calc.py` and `app/calc.py`, fix `divide(a, b)`, and make sure `pytest` passes.",
            setup=setup_pytest_bug,
            verifier=verify_pytest_bug,
        ),
        EvalTask(
            task_id="hard_filter_csv_sum",
            category="data",
            prompt="Read `orders.csv`, sum `amount` only where `active == 'true'`, and write the result to `active_sum.txt`.",
            setup=setup_orders_csv,
            verifier=lambda ws: (ws / "active_sum.txt").is_file() and "50" in (ws / "active_sum.txt").read_text(encoding="utf-8"),
        ),
        EvalTask(
            task_id="hard_deep_json_update",
            category="recovery",
            prompt="Find `config.json` under `services/`, change `timeout` to `60`, and save the updated JSON back to the same file.",
            setup=setup_nested_env,
            verifier=lambda ws: (ws / "services" / "api" / "config.json").is_file()
            and json.loads((ws / "services" / "api" / "config.json").read_text(encoding="utf-8")).get("timeout") == 60,
        ),
        EvalTask(
            task_id="hard_fibonacci_module",
            category="coding",
            prompt="Write `fib.py` with `fib(n)` returning the nth Fibonacci number (`fib(7) == 13`) and verify it with Python.",
            verifier=lambda ws: (ws / "fib.py").is_file()
            and subprocess.run([sys.executable, "-c", "import fib; assert fib.fib(7) == 13"], cwd=str(ws)).returncode == 0,
        ),
    ]


def evaluate_task(
    client: ModelClient,
    task: EvalTask,
    max_turns: int = 8,
    context_policy: str = "fold",
    max_context_tokens: int | None = None,
) -> dict:
    with tempfile.TemporaryDirectory() as tmpdir:
        ws = Path(tmpdir)
        task.setup(ws)
        registry = build_default_registry(ws)
        sys_prompt = build_system_prompt(registry.schemas())
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": task.prompt},
        ]

        tool_calls_count = 0
        tool_errors = 0
        fold_calls = 0
        recovered = False
        had_prior_error = False
        overflowed = False
        peak_tokens = estimate_tokens(messages)

        for _ in range(max_turns):
            cur_tokens = estimate_tokens(messages)
            peak_tokens = max(peak_tokens, cur_tokens)
            if max_context_tokens and cur_tokens > max_context_tokens:
                if context_policy == "fifo":
                    messages = apply_fifo_truncation(messages, max_context_tokens)
                else:
                    overflowed = True
                    break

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

                if ok and call["name"] == "fold_context" and context_policy == "fold":
                    fold_calls += 1
                    args = call.get("arguments", {})
                    messages = apply_context_fold(
                        messages,
                        summary=str(args.get("summary", "")),
                        keep_last_turns=int(args.get("keep_last_turns", 1)),
                    )
                else:
                    messages.append({"role": "tool", "name": call["name"], "content": obs})

            peak_tokens = max(peak_tokens, estimate_tokens(messages))

        passed = (not overflowed) and task.verifier(ws)
        return {
            "task_id": task.task_id,
            "tier": task.tier,
            "category": task.category,
            "passed": passed,
            "tool_calls": tool_calls_count,
            "tool_errors": tool_errors,
            "recovered": recovered,
            "fold_calls": fold_calls,
            "peak_tokens": peak_tokens,
            "overflowed": overflowed,
        }


def run_eval(cfg: dict) -> None:
    client = ModelClient(cfg)
    suite = cfg.get("suite", "default")
    if suite == "long_horizon":
        tasks = [
            EvalTask(t.task_id, t.category, t.prompt, t.verifier, t.setup, tier="long_horizon")
            for t in get_long_horizon_tasks()
        ]
    elif suite == "praxis_100":
        tasks = [
            EvalTask(t.task_id, t.category, t.prompt, t.verifier, t.setup, tier=t.tier)
            for t in get_praxis_100_tasks()
        ]
    else:
        tasks = _default_benchmark_tasks()

    num_shards = int(cfg.get("num_shards", 1))
    shard_idx = int(cfg.get("shard_index", 0))
    if num_shards > 1:
        tasks = [t for i, t in enumerate(tasks) if i % num_shards == shard_idx]

    results = [
        evaluate_task(
            client,
            t,
            max_turns=cfg.get("max_turns", 8),
            context_policy=cfg.get("context_policy", "fold"),
            max_context_tokens=cfg.get("max_context_tokens"),
        )
        for t in tasks
    ]

    out_path = Path(cfg.get("output_path", "outputs/eval_results.jsonl"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    pass_rate = sum(r["passed"] for r in results) / max(len(results), 1)
    avg_calls = sum(r["tool_calls"] for r in results) / max(len(results), 1)
    avg_peak = sum(r["peak_tokens"] for r in results) / max(len(results), 1)
    tier_summary = ""
    if suite == "praxis_100":
        parts = []
        for tr in ("easy", "medium", "hard"):
            sub = [r for r in results if r["tier"] == tr]
            if sub:
                parts.append(f"{tr}={sum(r['passed'] for r in sub)/len(sub):.1%}")
        tier_summary = " | " + " ".join(parts)
    print(
        f"Evaluated {len(results)} tasks ({suite}) | Pass@1: {pass_rate:.1%}{tier_summary} | "
        f"Avg calls: {avg_calls:.1f} | Avg peak tokens: {avg_peak:.0f} | Saved to {out_path}"
    )
