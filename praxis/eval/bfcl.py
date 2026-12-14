"""Official Berkeley Function Calling Leaderboard (BFCL v3) evaluator."""

import json
from pathlib import Path
from typing import Any
from huggingface_hub import hf_hub_download

from praxis.env.registry import parse_tool_calls
from praxis.env.tasks import build_system_prompt
from praxis.serving.client import ModelClient

BFCL_REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"


def _values_match(pred_val: Any, allowed: list[Any]) -> bool:
    if pred_val in allowed:
        return True
    # Normalize string case/whitespace if string values are compared
    if isinstance(pred_val, str):
        p_norm = pred_val.strip().lower()
        return any(isinstance(a, str) and a.strip().lower() == p_norm for a in allowed)
    return False


def score_bfcl_prediction(reply: str, ground_truth: list[dict[str, dict[str, list[Any]]]]) -> dict[str, bool]:
    """Score a model reply against BFCL possible_answer ground truth."""
    calls = parse_tool_calls(reply)
    if not calls:
        return {"parsed": False, "fn_match": False, "passed": False}

    call = calls[0]
    pred_name = call.get("name", "")
    pred_args = call.get("arguments", {})
    if not isinstance(pred_args, dict):
        return {"parsed": True, "fn_match": False, "passed": False}

    fn_matched = False
    for gt_entry in ground_truth:
        for exp_name, exp_args in gt_entry.items():
            if pred_name != exp_name:
                continue
            fn_matched = True
            # Every required arg (where "" not in allowed) must be present & valid;
            # every provided arg must be expected & match an allowed value.
            all_ok = True
            for arg_k, allowed_vals in exp_args.items():
                if arg_k not in pred_args:
                    if "" not in allowed_vals and None not in allowed_vals:
                        all_ok = False
                        break
                elif not _values_match(pred_args[arg_k], allowed_vals):
                    all_ok = False
                    break
            for arg_k in pred_args:
                if arg_k not in exp_args:
                    all_ok = False
                    break
            if all_ok:
                return {"parsed": True, "fn_match": True, "passed": True}

    return {"parsed": True, "fn_match": fn_matched, "passed": False}


def run_bfcl(
    cfg: dict,
    split_file: str = "BFCL_v3_simple.json",
    limit: int = 100,
    batch_size: int = 8,
    output_path: str = "outputs/bfcl_results.jsonl",
) -> None:
    q_path = hf_hub_download(BFCL_REPO, split_file, repo_type="dataset")
    a_path = hf_hub_download(BFCL_REPO, f"possible_answer/{split_file}", repo_type="dataset")

    with open(q_path, "r", encoding="utf-8") as fq, open(a_path, "r", encoding="utf-8") as fa:
        questions = [json.loads(line) for line in fq if line.strip()][:limit]
        answers = {row["id"]: row["ground_truth"] for row in (json.loads(l) for l in fa if l.strip())}

    client = ModelClient(cfg)
    prompts_list = [
        [
            {"role": "system", "content": build_system_prompt([{"type": "function", "function": f} for f in row["function"]])},
            *row["question"][0],
        ]
        for row in questions
    ]
    replies = client.generate_batch(prompts_list, batch_size=batch_size, stop_strings=["</tool_call>"])
    results: list[dict[str, Any]] = [
        {"id": row["id"], **score_bfcl_prediction(reply, answers[row["id"]])}
        for row, reply in zip(questions, replies)
    ]

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    n = max(len(results), 1)
    acc = sum(r["passed"] for r in results) / n
    fn_acc = sum(r["fn_match"] for r in results) / n
    parse_rate = sum(r["parsed"] for r in results) / n
    print(
        f"BFCL ({split_file}, n={len(results)}) | "
        f"Accuracy: {acc:.1%} | Fn Match: {fn_acc:.1%} | Parsed: {parse_rate:.1%} | Saved to {out}"
    )
