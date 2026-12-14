"""Unified CLI entrypoint for Praxis (`python -m praxis.cli <command>`)."""

import argparse
from pathlib import Path
import yaml


def _load_yaml(path: str) -> dict:
    with open(Path(path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _apply_eval_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    if getattr(args, "model", None) is not None:
        cfg["model_name"] = args.model
    if getattr(args, "adapter", None) is not None:
        cfg["adapter_path"] = None if args.adapter.lower() == "none" else args.adapter
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(prog="praxis", description="Praxis Agentic SLM CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd in ("train", "rl", "praxis-ec"):
        p = sub.add_parser(cmd)
        p.add_argument("--config", required=True, help="Path to YAML config file")

    ev = sub.add_parser("eval", help="Run closed-loop deterministic agent evaluation")
    ev.add_argument("--config", required=True, help="Path to eval YAML config")
    ev.add_argument("--suite", type=str, default=None, help="default | long_horizon | praxis_100")
    ev.add_argument("--model", type=str, default=None)
    ev.add_argument("--adapter", type=str, default=None)
    ev.add_argument("--output", type=str, default=None)
    ev.add_argument("--shard-index", type=int, default=0)
    ev.add_argument("--num-shards", type=int, default=1)

    prep = sub.add_parser("prepare", help="Build and optionally push normalized SFT dataset")
    prep.add_argument("--limit", type=int, default=11300)
    prep.add_argument("--glaive-limit", type=int, default=13000)
    prep.add_argument("--hermes-limit", type=int, default=1893)
    prep.add_argument("--native-count", type=int, default=800)
    prep.add_argument("--multi-source", action="store_true")
    prep.add_argument("--push-repo", type=str, default=None)

    bfcl = sub.add_parser("bfcl", help="Run official BFCL v3 function-calling benchmark")
    bfcl.add_argument("--config", required=True, help="Path to eval YAML config")
    bfcl.add_argument("--split", type=str, default="BFCL_v3_simple.json")
    bfcl.add_argument("--limit", type=int, default=100)
    bfcl.add_argument("--batch-size", type=int, default=8)
    bfcl.add_argument("--model", type=str, default=None, help="Optional model_name override")
    bfcl.add_argument("--adapter", type=str, default=None, help="Optional adapter_path override (use 'none' for base)")
    bfcl.add_argument("--output", type=str, default="outputs/bfcl_results.jsonl")

    he = sub.add_parser("humaneval", help="Run official HumanEval Pass@1 benchmark")
    he.add_argument("--config", required=True, help="Path to eval YAML config")
    he.add_argument("--limit", type=int, default=164)
    he.add_argument("--batch-size", type=int, default=8)
    he.add_argument("--model", type=str, default=None, help="Optional model_name override")
    he.add_argument("--adapter", type=str, default=None, help="Optional adapter_path override (use 'none' for base)")
    he.add_argument("--output", type=str, default="outputs/humaneval_results.jsonl")

    args = parser.parse_args()

    if args.command == "prepare":
        from praxis.data.prepare import build_sft_dataset
        ds = build_sft_dataset(
            limit=args.limit,
            glaive_limit=args.glaive_limit,
            hermes_limit=args.hermes_limit,
            native_count=args.native_count,
            multi_source=args.multi_source,
            push_repo=args.push_repo,
        )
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
        cfg = _apply_eval_overrides(cfg, args)
        if args.suite is not None:
            cfg["suite"] = args.suite
        if args.output is not None:
            cfg["output_path"] = args.output
        cfg["shard_index"] = args.shard_index
        cfg["num_shards"] = args.num_shards
        run_eval(cfg)
    elif args.command == "bfcl":
        from praxis.eval.bfcl import run_bfcl
        run_bfcl(
            _apply_eval_overrides(cfg, args),
            split_file=args.split,
            limit=args.limit,
            batch_size=args.batch_size,
            output_path=args.output,
        )
    elif args.command == "humaneval":
        from praxis.eval.humaneval import run_humaneval
        run_humaneval(
            _apply_eval_overrides(cfg, args),
            limit=args.limit,
            batch_size=args.batch_size,
            output_path=args.output,
        )


if __name__ == "__main__":
    main()
