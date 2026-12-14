"""50-task stratified RL training pool (strictly disjoint from all eval suites)."""

import json
import random
import subprocess
import sys
from pathlib import Path

from praxis.env.tasks import RLTask


def _run_py(ws: Path, code: str) -> bool:
    try:
        p = subprocess.run([sys.executable, "-c", code], cwd=str(ws), capture_output=True, timeout=10)
        return p.returncode == 0
    except Exception:
        return False


def _run_pytest(ws: Path) -> bool:
    try:
        p = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=str(ws), capture_output=True, timeout=10)
        return p.returncode == 0
    except Exception:
        return False


def get_rl_train_50(seed: int = 1337) -> list[RLTask]:
    """Generate 50 deterministic RL training tasks across 5 categories (10 each)."""
    rng = random.Random(seed)
    tasks: list[RLTask] = []

    # 10 Coding
    for i in range(10):
        a, b = rng.randint(2, 20), rng.randint(2, 20)
        mod, fn = f"rl_mod_{i}", f"calc_{i}"
        exp = a * b + 7
        tasks.append(
            RLTask(
                task_id=f"rl50_code_{i}",
                category="coding",
                prompt=f"Create `{mod}.py` with `{fn}(x, y)` returning `x * y + 7` and verify `{fn}({a}, {b}) == {exp}`.",
                verifier=lambda ws, m=mod, f=fn, x=a, y=b, e=exp: (ws / f"{m}.py").is_file()
                and _run_py(ws, f"import {m}; assert {m}.{f}({x}, {y}) == {e}"),
            )
        )

    # 10 Pytest Debugging
    for i in range(10):
        c = rng.randint(2, 8)
        mod, tf = f"rl_bug_{i}", f"test_rl_bug_{i}.py"
        def _setup_bug(ws: Path, m=mod, t=tf, val=c) -> None:
            (ws / f"{m}.py").write_text(f"def triple_plus(n):\n    return n + {val}\n", encoding="utf-8")
            (ws / t).write_text(f"from {m} import triple_plus\ndef test_tp():\n    assert triple_plus(4) == {12 + val}\n", encoding="utf-8")

        tasks.append(
            RLTask(
                task_id=f"rl50_debug_{i}",
                category="debugging",
                prompt=f"Inspect `{mod}.py` and `{tf}`. Fix `triple_plus(n)` to return `3 * n + {c}` so `pytest` passes.",
                setup=_setup_bug,
                verifier=_run_pytest,
            )
        )

    # 10 CSV / JSON Data
    for i in range(10):
        x1, x2, x3 = rng.randint(5, 25), rng.randint(30, 60), rng.randint(5, 25)
        cf, of = f"rl_items_{i}.csv", f"rl_sum_{i}.txt"
        def _setup_csv(ws: Path, f=cf, a=x1, b=x2, c=x3) -> None:
            (ws / f).write_text(f"item,val,keep\na,{a},yes\nb,{b},no\nc,{c},yes\n", encoding="utf-8")

        tasks.append(
            RLTask(
                task_id=f"rl50_data_{i}",
                category="data",
                prompt=f"Read `{cf}`, sum `val` where `keep == 'yes'`, and write the integer to `{of}`.",
                setup=_setup_csv,
                verifier=lambda ws, f=of, exp=str(x1 + x3): (ws / f).is_file() and exp in (ws / f).read_text(encoding="utf-8"),
            )
        )

    # 10 Nested Recovery & Long-Horizon Logs (fold_context)
    for i in range(10):
        tok = f"RL-TOK-{rng.randint(1000, 9999)}"
        lf, of = f"rl_node_{i}.log", f"rl_tok_{i}.txt"
        def _setup_log(ws: Path, f=lf, t=tok) -> None:
            lines = [f"INFO step={k} status=ok" for k in range(120)]
            lines[55] = f"ALERT secret={t}"
            (ws / f).write_text("\n".join(lines), encoding="utf-8")

        tasks.append(
            RLTask(
                task_id=f"rl50_lh_{i}",
                category="long_horizon",
                prompt=f"Read `{lf}`, extract the ALERT `secret`, fold context if noisy, and write it to `{of}`.",
                setup=_setup_log,
                verifier=lambda ws, f=of, t=tok: (ws / f).is_file() and t in (ws / f).read_text(encoding="utf-8"),
            )
        )

    # 10 FastAPI & Full-Stack FastAPI+React
    for i in range(10):
        route = f"/rl/v1/item_{i}"
        tag = f"tag-{rng.randint(10, 99)}"
        be, fe = f"rl_api_{i}.py", f"RlApp_{i}.jsx"
        def _verify_fs(ws: Path, b=be, f=fe, r=route, tv=tag) -> bool:
            if not ((ws / b).is_file() and (ws / f).is_file()):
                return False
            ftxt = (ws / f).read_text(encoding="utf-8")
            if r not in ftxt or "fetch" not in ftxt or "export default" not in ftxt:
                return False
            return _run_py(
                ws,
                f"import importlib.util; s=importlib.util.spec_from_file_location('a','{b}'); "
                f"m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                f"from fastapi.testclient import TestClient; res=TestClient(m.app).get('{r}'); "
                f"assert res.status_code==200 and res.json().get('tag')=='{tv}'",
            )

        tasks.append(
            RLTask(
                task_id=f"rl50_fs_{i}",
                category="fullstack",
                prompt=(
                    f"Create `{be}` (FastAPI `app` with `GET {route}` returning `{{\"tag\": \"{tag}\"}}`) "
                    f"and `{fe}` (default React component calling `fetch('{route}')`)."
                ),
                verifier=_verify_fs,
            )
        )

    return tasks
