"""Official HumanEval (openai/openai_humaneval) Pass@1 benchmark evaluator."""

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any
from datasets import load_dataset

from praxis.serving.client import ModelClient

_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_python_code(reply: str) -> str:
    """Extract Python code from markdown fences if present, else return stripped text."""
    match = _CODE_FENCE_RE.search(reply)
    return match.group(1).rstrip() if match else reply.strip("\n")


def assemble_humaneval_program(prompt: str, reply: str, test_code: str, entry_point: str) -> str:
    """Combine HumanEval prompt, model completion, and unit test suite."""
    code = extract_python_code(reply)
    if f"def {entry_point}" in code:
        # Keep imports/helpers from prompt if model rewrote the full function
        idx = code.find("def ")
        if "import " not in code[:idx] and "from " not in code[:idx]:
            prefix = "\n".join(l for l in prompt.splitlines() if l.startswith(("import ", "from ")))
            body = f"{prefix}\n\n{code}" if prefix else code
        else:
            body = code
    else:
        indented = "\n".join(
            line if line.startswith((" ", "\t")) or not line.strip() else f"    {line}"
            for line in code.splitlines()
        )
        body = f"{prompt.rstrip()}\n{indented}"
    return f"{body}\n\n{test_code}\n\ncheck({entry_point})\n"


def evaluate_humaneval_sample(prompt: str, reply: str, test_code: str, entry_point: str) -> bool:
    """Run assembled HumanEval program in an isolated subprocess."""
    program = assemble_humaneval_program(prompt, reply, test_code, entry_point)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", program],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.returncode == 0
    except Exception:
        return False


def run_humaneval(
    cfg: dict,
    limit: int = 164,
    batch_size: int = 8,
    output_path: str = "outputs/humaneval_results.jsonl",
) -> None:
    ds = load_dataset("openai/openai_humaneval", split=f"test[:{limit}]")
    rows = list(ds)

    client = ModelClient(cfg)
    prompts_list = [
        [
            {"role": "system", "content": "Complete the Python function cleanly. Return only valid Python code."},
            {"role": "user", "content": f"Complete this Python function:\n\n{row['prompt']}"},
        ]
        for row in rows
    ]
    replies = client.generate_batch(prompts_list, batch_size=batch_size)

    results: list[dict[str, Any]] = []
    for row, reply in zip(rows, replies):
        passed = evaluate_humaneval_sample(row["prompt"], reply, row["test"], row["entry_point"])
        results.append({"task_id": row["task_id"], "passed": passed})

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    pass_at_1 = sum(r["passed"] for r in results) / max(len(results), 1)
    print(f"HumanEval (n={len(results)}) | Pass@1: {pass_at_1:.1%} | Saved to {out}")
