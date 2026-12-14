"""Verifiable RL training tasks (disjoint from held-out eval tasks in harness.py)."""

import json
import subprocess
import sys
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


def _run_pytest_in(ws: Path) -> bool:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=str(ws),
        capture_output=True,
        text=True,
        timeout=10,
    )
    return proc.returncode == 0


def get_rl_tasks() -> list[RLTask]:
    """Return 3-tier deterministic training tasks (Tier 1 easy, Tier 2 medium, Tier 3 multi-step)."""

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

    # Tier 3: Multi-file pytest suite debugging
    def setup_pytest_pkg(ws: Path) -> None:
        (ws / "pkg").mkdir(parents=True, exist_ok=True)
        (ws / "pkg" / "stats.py").write_text(
            "def mean(vals):\n    return sum(vals) / (len(vals) + 1)\n", encoding="utf-8"
        )
        (ws / "test_stats.py").write_text(
            "from pkg.stats import mean\n\ndef test_mean():\n    assert mean([2, 4, 6]) == 4.0\n",
            encoding="utf-8",
        )

    # Tier 3: CSV aggregation with filtering
    def setup_sales_csv(ws: Path) -> None:
        (ws / "sales.csv").write_text(
            "item,qty,price,status\npen,2,5,paid\nbook,1,20,refund\nbag,3,10,paid\n",
            encoding="utf-8",
        )

    def verify_sales_report(ws: Path) -> bool:
        p = ws / "revenue.txt"
        return p.is_file() and "40" in p.read_text(encoding="utf-8")

    # Tier 3: Multi-step JSON config merge & validation
    def setup_json_merge(ws: Path) -> None:
        (ws / "a.json").write_text('{"host": "localhost", "retries": 2}', encoding="utf-8")
        (ws / "b.json").write_text('{"port": 9000, "retries": 5}', encoding="utf-8")

    def verify_json_merge(ws: Path) -> bool:
        p = ws / "merged.json"
        if not p.is_file():
            return False
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data.get("host") == "localhost" and data.get("port") == 9000 and data.get("retries") == 5
        except Exception:
            return False

    # Tier 3: Deep directory search + recovery
    def setup_deep_logs(ws: Path) -> None:
        (ws / "logs" / "2026" / "app").mkdir(parents=True, exist_ok=True)
        (ws / "logs" / "2026" / "app" / "error.log").write_text("ERR_CODE=503\n", encoding="utf-8")

    return [
        # Tier 1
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
        # Tier 2
        RLTask(
            task_id="rl_fix_subtract",
            category="debugging",
            prompt="Read `ops.py`, fix the bug so `subtract(a, b)` returns `a - b`, and verify it.",
            setup=setup_sub_bug,
            verifier=verify_sub_bug,
        ),
        RLTask(
            task_id="rl_fix_syntax",
            category="debugging",
            prompt="Read `greet.py` and fix the syntax error so it compiles cleanly.",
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
            prompt="Read `nums.txt` and write the sum of its numbers to `total.txt`.",
            setup=setup_numbers_csv,
            verifier=lambda ws: (ws / "total.txt").is_file() and "20" in (ws / "total.txt").read_text(encoding="utf-8"),
        ),
        # Tier 3 (Complicated multi-step)
        RLTask(
            task_id="rl_fix_pytest_pkg",
            category="debugging",
            prompt="Inspect `test_stats.py` and `pkg/stats.py`, fix the bug in `mean(vals)` so `pytest` passes.",
            setup=setup_pytest_pkg,
            verifier=_run_pytest_in,
        ),
        RLTask(
            task_id="rl_csv_paid_revenue",
            category="data",
            prompt="Read `sales.csv`, compute total revenue (`qty * price`) for `status == 'paid'` rows only, and write the number to `revenue.txt`.",
            setup=setup_sales_csv,
            verifier=verify_sales_report,
        ),
        RLTask(
            task_id="rl_merge_json_configs",
            category="data",
            prompt="Read `a.json` and `b.json`, merge them (`b.json` overrides `a.json`), and write valid JSON to `merged.json`.",
            setup=setup_json_merge,
            verifier=verify_json_merge,
        ),
        RLTask(
            task_id="rl_find_deep_error",
            category="recovery",
            prompt="Locate `error.log` inside `logs/` subdirectories, extract the error code, and write it to `code.txt`.",
            setup=setup_deep_logs,
            verifier=lambda ws: (ws / "code.txt").is_file() and "503" in (ws / "code.txt").read_text(encoding="utf-8"),
        ),
        # Tier 3+: FastAPI + React full-stack RL training tasks (disjoint from Praxis-100)
        RLTask(
            task_id="rl_fastapi_health",
            category="fastapi",
            prompt="Write `health_api.py` defining a FastAPI `app` with `GET /health` returning `{\"ok\": true}` and verify with Python.",
            verifier=lambda ws: (ws / "health_api.py").is_file()
            and subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import health_api; from fastapi.testclient import TestClient; "
                    "r=TestClient(health_api.app).get('/health'); assert r.status_code==200 and r.json().get('ok') is True",
                ],
                cwd=str(ws),
                capture_output=True,
                timeout=10,
            ).returncode
            == 0,
        ),
        RLTask(
            task_id="rl_fastapi_post_echo",
            category="fastapi",
            prompt="Write `echo_api.py` with a FastAPI `app` exposing `POST /echo` accepting JSON `{\"msg\": str}` and returning `{\"echo\": msg}`.",
            verifier=lambda ws: (ws / "echo_api.py").is_file()
            and subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import echo_api; from fastapi.testclient import TestClient; "
                    "r=TestClient(echo_api.app).post('/echo', json={'msg': 'hi'}); assert r.status_code==200 and r.json().get('echo')=='hi'",
                ],
                cwd=str(ws),
                capture_output=True,
                timeout=10,
            ).returncode
            == 0,
        ),
        RLTask(
            task_id="rl_fullstack_users",
            category="fullstack",
            prompt="Create `users_api.py` (FastAPI `app` with `GET /api/users`) and `UsersView.jsx` (default React component calling `fetch('/api/users')`).",
            verifier=lambda ws: (ws / "users_api.py").is_file()
            and (ws / "UsersView.jsx").is_file()
            and "/api/users" in (ws / "UsersView.jsx").read_text(encoding="utf-8")
            and "fetch" in (ws / "UsersView.jsx").read_text(encoding="utf-8")
            and "export default" in (ws / "UsersView.jsx").read_text(encoding="utf-8")
            and subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import users_api; from fastapi.testclient import TestClient; "
                    "assert TestClient(users_api.app).get('/api/users').status_code==200",
                ],
                cwd=str(ws),
                capture_output=True,
                timeout=10,
            ).returncode
            == 0,
        ),
    ]


def get_long_horizon_tasks() -> list[RLTask]:
    """Verbose multi-file & noisy-log tasks designed to stress context-window budgets."""

    def setup_noisy_server_log(ws: Path) -> None:
        lines = [f"2026-12-13 10:00:{i:02d} INFO worker={i%4} healthcheck ok status=200 latency=12ms" for i in range(140)]
        lines[73] = "2026-12-13 10:01:13 CRITICAL db_token=PRAXIS-7741 connection_reset=true"
        (ws / "server.log").write_text("\n".join(lines), encoding="utf-8")

    def setup_multi_module_bug(ws: Path) -> None:
        (ws / "mod_a.py").write_text("# " + ("padding comment\n" * 60) + "RATE = 2\n", encoding="utf-8")
        (ws / "mod_b.py").write_text("# " + ("padding comment\n" * 60) + "from mod_a import RATE\ndef total(x):\n    return x + RATE\n", encoding="utf-8")
        (ws / "test_app.py").write_text("from mod_b import total\ndef test_total():\n    assert total(10) == 20\n", encoding="utf-8")

    def setup_noisy_configs(ws: Path) -> None:
        (ws / "svc_1.json").write_text(json.dumps({"name": "auth", "padding": "x" * 900, "port": 8001}), encoding="utf-8")
        (ws / "svc_2.json").write_text(json.dumps({"name": "billing", "padding": "y" * 900, "port": 8002}), encoding="utf-8")

    return [
        RLTask(
            task_id="lh_noisy_log_extract",
            category="long_horizon",
            prompt="Read `server.log`, find the CRITICAL `db_token` value, and write it to `token.txt`. Fold context if logs are large.",
            setup=setup_noisy_server_log,
            verifier=lambda ws: (ws / "token.txt").is_file() and "PRAXIS-7741" in (ws / "token.txt").read_text(encoding="utf-8"),
        ),
        RLTask(
            task_id="lh_multi_module_pytest",
            category="long_horizon",
            prompt="Inspect `mod_a.py`, `mod_b.py`, and `test_app.py`. Fix `total(x)` in `mod_b.py` so `pytest` passes. Fold verbose file reads as needed.",
            setup=setup_multi_module_bug,
            verifier=_run_pytest_in,
        ),
        RLTask(
            task_id="lh_merge_noisy_ports",
            category="long_horizon",
            prompt="Read `svc_1.json` and `svc_2.json` and write the sum of their `port` numbers to `ports_sum.txt`.",
            setup=setup_noisy_configs,
            verifier=lambda ws: (ws / "ports_sum.txt").is_file() and "16003" in (ws / "ports_sum.txt").read_text(encoding="utf-8"),
        ),
    ]


def get_long_horizon_train_tasks() -> list[RLTask]:
    """Disjoint verbose training tasks for Praxis-EC (never used in eval)."""

    def setup_audit_log(ws: Path) -> None:
        lines = [f"2026-12-13 11:00:{i:02d} DEBUG req_id={i} cache=hit latency=4ms" for i in range(140)]
        lines[88] = "2026-12-13 11:01:28 ALERT api_key=KEY-8821 expired=true"
        (ws / "audit.log").write_text("\n".join(lines), encoding="utf-8")

    def setup_padded_checkout(ws: Path) -> None:
        (ws / "pricing.py").write_text("# " + ("padding comment\n" * 60) + "DISCOUNT = 5\n", encoding="utf-8")
        (ws / "checkout.py").write_text("# " + ("padding comment\n" * 60) + "from pricing import DISCOUNT\ndef final_price(p):\n    return p + DISCOUNT\n", encoding="utf-8")
        (ws / "test_checkout.py").write_text("from checkout import final_price\ndef test_price():\n    assert final_price(50) == 45\n", encoding="utf-8")

    def setup_noisy_nodes(ws: Path) -> None:
        (ws / "node_a.json").write_text(json.dumps({"role": "primary", "padding": "a" * 900, "workers": 4}), encoding="utf-8")
        (ws / "node_b.json").write_text(json.dumps({"role": "replica", "padding": "b" * 900, "workers": 6}), encoding="utf-8")

    return [
        RLTask(
            task_id="lh_train_audit_log",
            category="long_horizon",
            prompt="Read `audit.log`, find the ALERT `api_key` value, and write it to `alert.txt`. Fold context if logs are large.",
            setup=setup_audit_log,
            verifier=lambda ws: (ws / "alert.txt").is_file() and "KEY-8821" in (ws / "alert.txt").read_text(encoding="utf-8"),
        ),
        RLTask(
            task_id="lh_train_padded_checkout",
            category="long_horizon",
            prompt="Inspect `pricing.py`, `checkout.py`, and `test_checkout.py`. Fix `final_price(p)` so `pytest` passes. Fold verbose file reads as needed.",
            setup=setup_padded_checkout,
            verifier=_run_pytest_in,
        ),
        RLTask(
            task_id="lh_train_noisy_nodes",
            category="long_horizon",
            prompt="Read `node_a.json` and `node_b.json` and write the sum of their `workers` counts to `workers_total.txt`.",
            setup=setup_noisy_nodes,
            verifier=lambda ws: (ws / "workers_total.txt").is_file() and "10" in (ws / "workers_total.txt").read_text(encoding="utf-8"),
        ),
    ]


def build_rl_prompt_records(tokenizer, use_rl_50: bool = False) -> list[dict]:
    """Build chat-formatted prompt records for GRPOTrainer."""
    from praxis.env.rl_train_50 import get_rl_train_50

    with tempfile.TemporaryDirectory() as tmp:
        schemas = build_default_registry(Path(tmp)).schemas()
    sys_prompt = build_system_prompt(schemas)

    task_list = get_rl_train_50() if use_rl_50 else get_rl_tasks()
    records: list[dict] = []
    for task in task_list:
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": task.prompt},
        ]
        prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        records.append({"prompt": prompt_text, "task_id": task.task_id})
    return records


_TASK_MAP: dict[str, RLTask] | None = None


def _get_task_map() -> dict[str, RLTask]:
    global _TASK_MAP
    if _TASK_MAP is None:
        from praxis.env.rl_train_50 import get_rl_train_50
        _TASK_MAP = {t.task_id: t for t in (get_rl_tasks() + get_rl_train_50())}
    return _TASK_MAP


def execution_reward(completions: list, task_id: list[str], **kwargs) -> list[float]:
    """Execute predicted tool calls in isolated sandboxes and score deterministically."""
    task_map = _get_task_map()
    rewards: list[float] = []
    for raw_c, tid in zip(completions, task_id):
        text = raw_c[0]["content"] if isinstance(raw_c, list) else str(raw_c)
        calls = parse_tool_calls(text)
        if not calls:
            rewards.append(0.0)
            continue

        task = task_map.get(tid)
        if task is None:
            rewards.append(0.2)
            continue

        score = 0.2
        # Penalize repetitive looping completions
        if text.count('"name"') > 4:
            score -= 0.1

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

        rewards.append(round(score, 4))
    return rewards
