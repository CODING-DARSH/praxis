"""Verifiable RL training tasks (disjoint from held-out eval tasks in harness.py)."""

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from praxis.env.registry import parse_tool_calls
from praxis.env.tools import build_default_registry


@dataclass
class RLTask:
    task_id: str
    category: str
    prompt: str
    verifier: Callable[[Path], bool]
    setup: Callable[[Path], None] = field(default=lambda ws: None)


def build_system_prompt(registry_schemas: list[dict]) -> str:
    tools_block = "\n".join(json.dumps(s["function"]) for s in registry_schemas)
    return (
        "You are a helpful assistant with access to tools.\n\n"
        f"Available tools:\n{tools_block}\n\n"
        'To call a tool, wrap JSON in <tool_call>{"name": ..., "arguments": {...}}</tool_call>.'
    )


def get_rl_tasks() -> list[RLTask]:
    """Return deterministic training tasks for Stage 2 GRPO."""

    def setup_sub_bug(ws: Path) -> None:
        (ws / "ops.py").write_text("def subtract(a, b):\n    return a + b\n", encoding="utf-8")

    def verify_sub_bug(ws: Path) -> bool:
        p = ws / "ops.py"
        if not p.is_file():
            return False
        ns: dict = {}
        try:
            exec(p.read_text(encoding="utf-8"), ns)
            return "subtract" in ns and ns["subtract"](10, 3) == 7
        except Exception:
            return False

    def setup_syntax_bug(ws: Path) -> None:
        (ws / "greet.py").write_text('def hello():\n    return "hi"\nprint(hello(\n', encoding="utf-8")

    def verify_syntax_bug(ws: Path) -> bool:
        p = ws / "greet.py"
        if not p.is_file():
            return False
        try:
            compile(p.read_text(encoding="utf-8"), str(p), "exec")
            return True
        except SyntaxError:
            return False

    def setup_nested_config(ws: Path) -> None:
        (ws / "cfg").mkdir(parents=True, exist_ok=True)
        (ws / "cfg" / "port.txt").write_text("8080", encoding="utf-8")

    def setup_numbers_csv(ws: Path) -> None:
        (ws / "nums.txt").write_text("3\n7\n10\n", encoding="utf-8")

    return [
        RLTask(
            task_id="rl_write_hello",
            category="coding",
            prompt="Write a Python file `hello.py` that prints `praxis`.",
            verifier=lambda ws: (ws / "hello.py").is_file() and "praxis" in (ws / "hello.py").read_text(encoding="utf-8"),
        ),
        RLTask(
            task_id="rl_write_square",
            category="coding",
            prompt="Create `square.py` defining `square(n)` returning `n * n`.",
            verifier=lambda ws: (ws / "square.py").is_file() and "def square" in (ws / "square.py").read_text(encoding="utf-8"),
        ),
        RLTask(
            task_id="rl_fix_subtract",
            category="debugging",
            prompt="Fix the bug in `ops.py` so `subtract(a, b)` returns `a - b`.",
            setup=setup_sub_bug,
            verifier=verify_sub_bug,
        ),
        RLTask(
            task_id="rl_fix_syntax",
            category="debugging",
            prompt="Fix the syntax error in `greet.py` so it compiles cleanly.",
            setup=setup_syntax_bug,
            verifier=verify_syntax_bug,
        ),
        RLTask(
            task_id="rl_copy_port",
            category="recovery",
            prompt="Find `port.txt` in the workspace and write its value to `port_copy.txt`.",
            setup=setup_nested_config,
            verifier=lambda ws: (ws / "port_copy.txt").is_file() and "8080" in (ws / "port_copy.txt").read_text(encoding="utf-8"),
        ),
        RLTask(
            task_id="rl_sum_nums",
            category="data",
            prompt="Read `nums.txt` and write the sum of its numbers (20) to `total.txt`.",
            setup=setup_numbers_csv,
            verifier=lambda ws: (ws / "total.txt").is_file() and "20" in (ws / "total.txt").read_text(encoding="utf-8"),
        ),
        RLTask(
            task_id="rl_make_readme",
            category="filesystem",
            prompt="Create `notes.md` containing the text `Praxis RL`.",
            verifier=lambda ws: (ws / "notes.md").is_file() and "Praxis RL" in (ws / "notes.md").read_text(encoding="utf-8"),
        ),
        RLTask(
            task_id="rl_eval_math_py",
            category="coding",
            prompt="Use Python to compute `12 * 12` and save the result to `ans.txt`.",
            verifier=lambda ws: (ws / "ans.txt").is_file() and "144" in (ws / "ans.txt").read_text(encoding="utf-8"),
        ),
    ]


def build_rl_prompt_records(tokenizer) -> list[dict]:
    """Build chat-formatted prompt records for GRPOTrainer."""
    with tempfile.TemporaryDirectory() as tmp:
        schemas = build_default_registry(Path(tmp)).schemas()
    sys_prompt = build_system_prompt(schemas)

    records: list[dict] = []
    for task in get_rl_tasks():
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": task.prompt},
        ]
        prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        records.append({"prompt": prompt_text, "task_id": task.task_id})
    return records


_TASK_MAP = {t.task_id: t for t in get_rl_tasks()}


def execution_reward(completions: list, task_id: list[str], **kwargs) -> list[float]:
    """Execute predicted tool calls in isolated sandboxes and score deterministically."""
    rewards: list[float] = []
    for raw_c, tid in zip(completions, task_id):
        text = raw_c[0]["content"] if isinstance(raw_c, list) else str(raw_c)
        calls = parse_tool_calls(text)
        if not calls:
            rewards.append(0.0)
            continue

        task = _TASK_MAP.get(tid)
        if task is None:
            rewards.append(0.2)
            continue

        score = 0.2
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            task.setup(ws)
            registry = build_default_registry(ws)

            any_ok = False
            for call in calls:
                ok, _ = registry.execute(call["name"], call.get("arguments", {}))
                if ok:
                    any_ok = True

            if any_ok:
                score += 0.3
            if task.verifier(ws):
                score += 1.0

        rewards.append(score)
    return rewards
