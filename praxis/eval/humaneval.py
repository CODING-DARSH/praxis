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
_STOP_MARKERS = ("\ndef ", "\nclass ", "\nif __name__", "\n# Test", "\nprint(")


def extract_python_code(reply: str) -> str:
    """Extract Python code from markdown fences or raw completion up to next top-level block."""
    match = _CODE_FENCE_RE.search(reply)
    text = match.group(1).rstrip() if match else reply.strip("\n")
    for marker in _STOP_MARKERS:
        pos = text.find(marker)
        if pos != -1:
            text = text[:pos]
    return text.rstrip()


def assemble_humaneval_program(prompt: str, reply: str, test_code: str, entry_point: str) -> str:
    """Combine HumanEval prompt, model completion, and unit test suite."""
    code = extract_python_code(reply)
    if f"def {entry_point}" in code:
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


def _generate_raw_completions(client: ModelClient, prompts: list[str], batch_size: int) -> list[str]:
    """Run raw prefix code completion (without chat template) for HumanEval."""
    if client.backend == "vllm":
        return [client.generate([{"role": "user", "content": p}], tools=None) for p in prompts]

    results: list[str] = []
    eos_id = client.tokenizer.eos_token_id
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        inputs = client.tokenizer(chunk, return_tensors="pt", padding=True).to(client.model.device)
        prompt_len = inputs["input_ids"].shape[1]
        gen_kwargs = dict(
            **inputs,
            max_new_tokens=client.max_new_tokens,
            do_sample=False,
            eos_token_id=eos_id,
            pad_token_id=client.tokenizer.pad_token_id,
        )
        try:
            output_ids = client.model.generate(
                **gen_kwargs, tokenizer=client.tokenizer, stop_strings=list(_STOP_MARKERS)
            )
        except TypeError:
            output_ids = client.model.generate(**gen_kwargs)

        for row_ids in output_ids:
            results.append(client.tokenizer.decode(row_ids[prompt_len:], skip_special_tokens=True))
    return results


def run_humaneval(
    cfg: dict,
    limit: int = 164,
    batch_size: int = 8,
    output_path: str = "outputs/humaneval_results.jsonl",
) -> None:
    ds = load_dataset("openai/openai_humaneval", split=f"test[:{limit}]")
    rows = list(ds)

    client = ModelClient(cfg)
    replies = _generate_raw_completions(client, [row["prompt"] for row in rows], batch_size=batch_size)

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
