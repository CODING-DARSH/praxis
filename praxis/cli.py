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

    for cmd in ("train", "rl", "eval"):
        p = sub.add_parser(cmd)
        p.add_argument("--config", required=True, help="Path to YAML config file")

    prep = sub.add_parser("prepare", help="Build and optionally push normalized SFT dataset")
    prep.add_argument("--xlam-limit", type=int, default=8000)
    prep.add_argument("--push-repo", type=str, default=None)

    args = parser.parse_args()

    if args.command == "prepare":
        from praxis.data.prepare import build_sft_dataset
        ds = build_sft_dataset(xlam_limit=args.xlam_limit, push_repo=args.push_repo)
        print(f"Prepared {len(ds)} normalized trajectories.")
        return

    cfg = _load_yaml(args.config)

    if args.command == "train":
        from praxis.training.sft import run_sft
        run_sft(cfg)
    elif args.command == "rl":
        from praxis.training.rl import run_grpo
        run_grpo(cfg)
    elif args.command == "eval":
        from praxis.eval.harness import run_eval
        run_eval(cfg)


if __name__ == "__main__":
    main()
