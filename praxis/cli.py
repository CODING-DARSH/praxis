"""Unified CLI entrypoint for Praxis (`python -m praxis.cli <command>`)."""

import argparse
from pathlib import Path
import yaml


def _load_yaml(path: str) -> dict:
    with open(Path(path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    parser = argparse.ArgumentParser(prog="praxis", description="Praxis Agentic SLM CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd in ("train", "rl", "praxis-ec", "eval"):
        p = sub.add_parser(cmd)
        p.add_argument("--config", required=True, help="Path to YAML config file")

    prep = sub.add_parser("prepare", help="Build and optionally push normalized SFT dataset")
    prep.add_argument("--limit", type=int, default=10000)
    prep.add_argument("--push-repo", type=str, default=None)

    bfcl = sub.add_parser("bfcl", help="Run official BFCL v3 function-calling benchmark")
    bfcl.add_argument("--config", required=True, help="Path to eval YAML config")
    bfcl.add_argument("--split", type=str, default="BFCL_v3_simple.json")
    bfcl.add_argument("--limit", type=int, default=100)
    bfcl.add_argument("--model", type=str, default=None, help="Optional model_name override")
    bfcl.add_argument("--adapter", type=str, default=None, help="Optional adapter_path override (use 'none' for base)")
    bfcl.add_argument("--output", type=str, default="outputs/bfcl_results.jsonl")

    args = parser.parse_args()

    if args.command == "prepare":
        from praxis.data.prepare import build_sft_dataset
        ds = build_sft_dataset(limit=args.limit, push_repo=args.push_repo)
        print(f"Prepared {len(ds)} normalized trajectories.")
        return

    cfg = _load_yaml(args.config)

    if args.command == "train":
        from praxis.training.sft import run_sft
        run_sft(cfg)
    elif args.command == "rl":
        from praxis.training.rl import run_grpo
        run_grpo(cfg)
    elif args.command == "praxis-ec":
        from praxis.training.entropy_grpo import run_praxis_ec
        run_praxis_ec(cfg)
    elif args.command == "eval":
        from praxis.eval.harness import run_eval
        run_eval(cfg)
    elif args.command == "bfcl":
        from praxis.eval.bfcl import run_bfcl
        if args.model is not None:
            cfg["model_name"] = args.model
        if args.adapter is not None:
            cfg["adapter_path"] = None if args.adapter.lower() == "none" else args.adapter
        run_bfcl(cfg, split_file=args.split, limit=args.limit, output_path=args.output)


if __name__ == "__main__":
    main()
