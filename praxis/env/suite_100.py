"""Praxis-100: Deterministic 100-task stratified benchmark (25 Easy / 50 Medium / 25 Hard)."""

import json
import random
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


@dataclass
class StratifiedTask:
    task_id: str
    tier: str  # "easy" | "medium" | "hard"
    category: str
    prompt: str
    verifier: Callable[[Path], bool]
    setup: Callable[[Path], None] = field(default=lambda ws: None)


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


def get_praxis_100_tasks(seed: int = 2026) -> list[StratifiedTask]:
    """Generate 100 deterministic held-out tasks: 25 Easy, 50 Medium, 25 Hard."""
    rng = random.Random(seed)
    tasks: list[StratifiedTask] = []

    # --- 25 EASY: 1-2 step coding & file tasks ---
    for i in range(25):
        a, b = rng.randint(5, 40), rng.randint(5, 40)
        if i % 3 == 0:
            fname, msg = f"note_{i}.txt", f"PRAXIS-{a*b}"
            tasks.append(
                StratifiedTask(
                    task_id=f"p100_easy_{i}",
                    tier="easy",
                    category="filesystem",
                    prompt=f"Write `{msg}` into `{fname}`.",
                    verifier=lambda ws, f=fname, m=msg: (ws / f).is_file() and m in (ws / f).read_text(encoding="utf-8"),
                )
            )
        elif i % 3 == 1:
            mod, fn_name = f"fn_{i}", f"compute_{i}"
            expected = a + b * 2
            tasks.append(
                StratifiedTask(
                    task_id=f"p100_easy_{i}",
                    tier="easy",
                    category="coding",
                    prompt=f"Create `{mod}.py` defining `{fn_name}(x, y)` returning `x + 2 * y`, and verify `{fn_name}({a}, {b}) == {expected}`.",
                    verifier=lambda ws, m=mod, fn=fn_name, x=a, y=b, exp=expected: (ws / f"{m}.py").is_file()
                    and _run_py(ws, f"import {m}; assert {m}.{fn}({x}, {y}) == {exp}"),
                )
            )
        else:
            out_f = f"sum_{i}.txt"
            expected_s = str(a * a + b)
            tasks.append(
                StratifiedTask(
                    task_id=f"p100_easy_{i}",
                    tier="easy",
                    category="coding",
                    prompt=f"Use Python to compute `{a} * {a} + {b}` and write the result to `{out_f}`.",
                    verifier=lambda ws, f=out_f, e=expected_s: (ws / f).is_file() and e in (ws / f).read_text(encoding="utf-8"),
                )
            )

    # --- 50 MEDIUM: debugging, pytest, CSV/JSON aggregation, nested recovery ---
    for i in range(50):
        mode = i % 4
        if mode == 0:
            # Pytest bug fix
            k = rng.randint(2, 9)
            mod, test_f = f"m_{i}", f"test_m_{i}.py"
            def _setup_bug(ws: Path, m=mod, tf=test_f, mul=k) -> None:
                (ws / f"{m}.py").write_text(f"def scale(v):\n    return v + {mul}\n", encoding="utf-8")
                (ws / tf).write_text(f"from {m} import scale\ndef test_scale():\n    assert scale(5) == {5*mul}\n", encoding="utf-8")

            tasks.append(
                StratifiedTask(
                    task_id=f"p100_med_{i}",
                    tier="medium",
                    category="debugging",
                    prompt=f"Inspect `{mod}.py` and `{test_f}`. Fix `scale(v)` so it multiplies by `{k}` and `pytest` passes.",
                    setup=_setup_bug,
                    verifier=_run_pytest,
                )
            )
        elif mode == 1:
            # CSV filtered sum
            v1, v2, v3 = rng.randint(10, 30), rng.randint(40, 80), rng.randint(15, 35)
            csv_f, out_f = f"ledger_{i}.csv", f"paid_{i}.txt"
            def _setup_csv(ws: Path, cf=csv_f, x1=v1, x2=v2, x3=v3) -> None:
                (ws / cf).write_text(f"id,amt,status\n1,{x1},paid\n2,{x2},void\n3,{x3},paid\n", encoding="utf-8")

            tasks.append(
                StratifiedTask(
                    task_id=f"p100_med_{i}",
                    tier="medium",
                    category="data",
                    prompt=f"Read `{csv_f}`, sum `amt` for rows with `status == 'paid'`, and write the total to `{out_f}`.",
                    setup=_setup_csv,
                    verifier=lambda ws, f=out_f, exp=str(v1 + v3): (ws / f).is_file() and exp in (ws / f).read_text(encoding="utf-8"),
                )
            )
        elif mode == 2:
            # Nested recovery
            sub = rng.choice(["archive", "vault", "sub"])
            secret = f"SEC-{rng.randint(1000, 9999)}"
            out_f = f"found_{i}.txt"
            def _setup_nest(ws: Path, d=sub, s=secret) -> None:
                (ws / d).mkdir(parents=True, exist_ok=True)
                (ws / d / "secret.dat").write_text(s, encoding="utf-8")

            tasks.append(
                StratifiedTask(
                    task_id=f"p100_med_{i}",
                    tier="medium",
                    category="recovery",
                    prompt=f"Read `secret.dat` and copy its text to `{out_f}`. If not in root, list directories to locate it.",
                    setup=_setup_nest,
                    verifier=lambda ws, f=out_f, s=secret: (ws / f).is_file() and s in (ws / f).read_text(encoding="utf-8"),
                )
            )
        else:
            # JSON config patch
            new_port = rng.randint(7000, 9999)
            cfg_f = f"svc_{i}.json"
            def _setup_json(ws: Path, cf=cfg_f) -> None:
                (ws / cf).write_text('{"port": 3000, "debug": true}', encoding="utf-8")

            tasks.append(
                StratifiedTask(
                    task_id=f"p100_med_{i}",
                    tier="medium",
                    category="data",
                    prompt=f"Update `{cfg_f}` so `port` is `{new_port}` and `debug` is `false`, preserving valid JSON.",
                    setup=_setup_json,
                    verifier=lambda ws, cf=cfg_f, np=new_port: (ws / cf).is_file()
                    and _run_py(ws, f"import json; d=json.load(open('{cf}')); assert d['port']=={np} and d['debug'] is False"),
                )
            )

    # --- 25 HARD: FastAPI backends, FastAPI+React full-stack, multi-file pytest, noisy long-horizon ---
    for i in range(25):
        mode = i % 3
        if mode == 0:
            # FastAPI backend + TestClient verification
            route = f"/api/items_{i}"
            item_val = f"item-{rng.randint(100, 999)}"
            tasks.append(
                StratifiedTask(
                    task_id=f"p100_hard_{i}",
                    tier="hard",
                    category="fastapi",
                    prompt=(
                        f"Write `api_{i}.py` defining a FastAPI `app` with `GET {route}` returning "
                        f'`{{"status": "ok", "tag": "{item_val}"}}` and CORS enabled. Verify it with Python.'
                    ),
                    verifier=lambda ws, fn=f"api_{i}.py", r=route, tv=item_val: (ws / fn).is_file()
                    and _run_py(
                        ws,
                        f"import importlib.util; spec=importlib.util.spec_from_file_location('m','{fn}'); "
                        f"m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
                        f"from fastapi.testclient import TestClient; c=TestClient(m.app); "
                        f"res=c.get('{r}'); assert res.status_code==200 and res.json().get('tag')=='{tv}'",
                    ),
                )
            )
        elif mode == 1:
            # FastAPI + React full-stack contract
            ep = f"/api/tasks_{i}"
            def _verify_fullstack(ws: Path, idx=i, route=ep) -> bool:
                be, fe = ws / f"server_{idx}.py", ws / f"App_{idx}.jsx"
                if not (be.is_file() and fe.is_file()):
                    return False
                fe_txt = fe.read_text(encoding="utf-8")
                if route not in fe_txt or "fetch" not in fe_txt or "export default" not in fe_txt:
                    return False
                return _run_py(
                    ws,
                    f"import importlib.util; spec=importlib.util.spec_from_file_location('s','server_{idx}.py'); "
                    f"m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
                    f"from fastapi.testclient import TestClient; res=TestClient(m.app).get('{route}'); "
                    f"assert res.status_code==200 and isinstance(res.json(), (dict, list))",
                )

            tasks.append(
                StratifiedTask(
                    task_id=f"p100_hard_{i}",
                    tier="hard",
                    category="fullstack",
                    prompt=(
                        f"Build a FastAPI + React pair: (1) `server_{i}.py` with FastAPI `app` exposing `GET {ep}` "
                        f"returning JSON, and (2) `App_{i}.jsx` exporting a default React component that calls `fetch('{ep}')`."
                    ),
                    verifier=_verify_fullstack,
                )
            )
        else:
            # Long-horizon noisy log + fold_context
            code_val = f"CRIT-{rng.randint(1000, 9999)}"
            log_f, out_f = f"cluster_{i}.log", f"diag_{i}.txt"
            def _setup_lh(ws: Path, lf=log_f, cv=code_val) -> None:
                lines = [f"2026-12-14 12:00:{k%60:02d} INFO node={k%5} ok" for k in range(130)]
                lines[64] = f"2026-12-14 12:01:04 CRITICAL fault={cv}"
                (ws / lf).write_text("\n".join(lines), encoding="utf-8")

            tasks.append(
                StratifiedTask(
                    task_id=f"p100_hard_{i}",
                    tier="hard",
                    category="long_horizon",
                    prompt=f"Read `{log_f}`, extract the CRITICAL `fault` value, fold context if verbose, and write it to `{out_f}`.",
                    setup=_setup_lh,
                    verifier=lambda ws, f=out_f, cv=code_val: (ws / f).is_file() and cv in (ws / f).read_text(encoding="utf-8"),
                )
            )

    return tasks
