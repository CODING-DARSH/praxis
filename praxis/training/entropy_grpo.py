"""Praxis-EC: Entropy-Guided Counterfactual GRPO with Stateful Sandbox Forking."""

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from praxis.env.context import apply_context_fold, estimate_tokens
from praxis.env.registry import parse_tool_calls
from praxis.env.rl_train_50 import get_rl_train_50
from praxis.env.tasks import RLTask, build_system_prompt, get_long_horizon_train_tasks, get_rl_tasks
from praxis.env.tools import build_default_registry
from praxis.utils import ddp_device_map, ensure_chat_template


@dataclass
class TurnTrace:
    """Recorded assistant turn with prompt/completion token IDs and predictive entropy."""

    prompt_ids: torch.Tensor
    completion_ids: torch.Tensor
    mean_entropy: float
    pre_messages: list[dict[str, Any]]
    pre_ws_snapshot: Path


def compute_token_entropy(logits: torch.Tensor) -> float:
    """Compute mean Shannon entropy (nats) over a [T, V] logit tensor, safe with -inf masks."""
    if logits.numel() == 0:
        return 0.0
    log_probs = F.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    safe_lp = torch.where(probs > 0, log_probs, torch.zeros_like(log_probs))
    ent = -(probs * safe_lp).sum(dim=-1)
    return float(ent.mean().item())


def compute_group_advantages(rewards: list[float]) -> list[float] | None:
    """Compute zero-mean, unit-std GRPO advantages; return None if zero variance."""
    if len(rewards) < 2:
        return None
    t = torch.tensor(rewards, dtype=torch.float32)
    std = float(t.std(unbiased=False).item())
    if std < 1e-6:
        return None
    adv = (t - t.mean()) / (std + 1e-6)
    return [float(x) for x in adv.tolist()]


def fork_sandbox(src_ws: Path, dst_ws: Path) -> None:
    """Snapshot a sandbox directory to an isolated counterfactual branch."""
    if dst_ws.exists():
        shutil.rmtree(dst_ws)
    shutil.copytree(src_ws, dst_ws)


def score_rollout(
    ws: Path,
    task: RLTask,
    any_tool_ok: bool,
    fold_calls: int,
    peak_tokens: int,
    overflowed: bool,
    max_context_tokens: int,
) -> float:
    """Deterministic multi-turn reward combining task verification and memory efficiency."""
    if overflowed:
        return -0.5
    score = 0.0
    if any_tool_ok:
        score += 0.3
    if fold_calls > 0 and peak_tokens <= max_context_tokens:
        score += 0.2
    if task.verifier(ws):
        score += 1.5
    return round(score, 4)


def _generate_with_entropy(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, Any]],
    max_new_tokens: int = 192,
    temperature: float = 0.8,
) -> tuple[str, torch.Tensor, torch.Tensor, float]:
    """Generate one assistant turn and measure its mean predictive entropy."""
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    eos_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id not in eos_ids:
        eos_ids.append(im_end_id)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            eos_token_id=eos_ids or None,
            return_dict_in_generate=True,
            output_scores=True,
            tokenizer=tokenizer,
            stop_strings=["</tool_call>"],
        )

    prompt_len = inputs["input_ids"].shape[-1]
    comp_ids = out.sequences[0, prompt_len:]
    if out.scores:
        step_logits = torch.stack([s[0] for s in out.scores], dim=0)
        mean_ent = compute_token_entropy(step_logits)
    else:
        mean_ent = 0.0

    decoded = tokenizer.decode(comp_ids, skip_special_tokens=False)
    for tok in ("<|im_end|>", "<|endoftext|>"):
        decoded = decoded.replace(tok, "")
    return decoded.strip(), inputs["input_ids"][0].detach().cpu(), comp_ids.detach().cpu(), mean_ent


def _rollout_episode(
    model: Any,
    tokenizer: Any,
    task: RLTask,
    start_messages: list[dict[str, Any]],
    ws: Path,
    max_turns: int,
    max_context_tokens: int,
    max_new_tokens: int,
    temperature: float,
    snapshot_root: Path | None = None,
) -> tuple[float, list[TurnTrace]]:
    """Run a multi-turn rollout in `ws`, optionally snapshotting pre-turn states."""
    registry = build_default_registry(ws)
    messages = [dict(m) for m in start_messages]
    traces: list[TurnTrace] = []
    any_tool_ok = False
    fold_calls = 0
    overflowed = False
    peak_tokens = estimate_tokens(messages)

    for turn_idx in range(max_turns):
        cur_tokens = estimate_tokens(messages)
        peak_tokens = max(peak_tokens, cur_tokens)
        if cur_tokens > max_context_tokens:
            overflowed = True
            break

        snap_dir = snapshot_root / f"turn_{turn_idx}" if snapshot_root else Path()
        if snapshot_root:
            fork_sandbox(ws, snap_dir)
        pre_msgs = [dict(m) for m in messages]

        reply, p_ids, c_ids, ent = _generate_with_entropy(
            model, tokenizer, messages, max_new_tokens=max_new_tokens, temperature=temperature
        )
        traces.append(
            TurnTrace(
                prompt_ids=p_ids,
                completion_ids=c_ids,
                mean_entropy=ent,
                pre_messages=pre_msgs,
                pre_ws_snapshot=snap_dir,
            )
        )
        messages.append({"role": "assistant", "content": reply})

        calls = parse_tool_calls(reply)
        if not calls:
            break

        for call in calls:
            ok, obs = registry.execute(call["name"], call.get("arguments", {}))
            if ok:
                any_tool_ok = True
            if ok and call["name"] == "fold_context":
                fold_calls += 1
                args = call.get("arguments", {})
                messages = apply_context_fold(
                    messages,
                    summary=str(args.get("summary", "")),
                    keep_last_turns=int(args.get("keep_last_turns", 1)),
                )
            else:
                messages.append({"role": "tool", "name": call["name"], "content": obs})

        peak_tokens = max(peak_tokens, estimate_tokens(messages))

    reward = score_rollout(ws, task, any_tool_ok, fold_calls, peak_tokens, overflowed, max_context_tokens)
    return reward, traces


def run_praxis_ec(cfg: dict) -> None:
    """Train with Entropy-Guided Counterfactual GRPO (Praxis-EC)."""
    from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    base_model_name = cfg["model_name"]
    tokenizer = ensure_chat_template(
        AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    )

    bnb_config = None
    if cfg.get("use_qlora", True):
        compute_dtype = torch.bfloat16 if cfg.get("bf16", False) else torch.float16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map=ddp_device_map(),
        trust_remote_code=True,
    )
    if bnb_config is not None:
        base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)

    adapter_path = cfg.get("adapter_path")
    if adapter_path:
        model = PeftModel.from_pretrained(base_model, adapter_path, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=cfg.get("lora_r", 16),
            lora_alpha=cfg.get("lora_alpha", 32),
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        )
        model = PeftModel(base_model, lora_cfg)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.get("learning_rate", 5e-6),
    )

    tasks = get_rl_train_50() if cfg.get("use_rl_50", False) else (get_long_horizon_train_tasks() + get_rl_tasks())
    num_steps = cfg.get("max_steps", 24)
    num_branches = cfg.get("num_branches", 4)
    max_turns = cfg.get("max_turns", 6)
    max_context_tokens = cfg.get("max_context_tokens", 1536)
    max_new_tokens = cfg.get("max_new_tokens", 192)
    temperature = cfg.get("temperature", 0.8)

    with tempfile.TemporaryDirectory() as tmp_schemas:
        sys_prompt = build_system_prompt(build_default_registry(Path(tmp_schemas)).schemas())

    for step in range(num_steps):
        task = tasks[step % len(tasks)]
        start_msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": task.prompt},
        ]

        model.eval()
        with tempfile.TemporaryDirectory() as root_tmp:
            root_path = Path(root_tmp)
            pilot_ws = root_path / "pilot"
            pilot_ws.mkdir()
            task.setup(pilot_ws)

            pilot_reward, pilot_traces = _rollout_episode(
                model,
                tokenizer,
                task,
                start_msgs,
                pilot_ws,
                max_turns=max_turns,
                max_context_tokens=max_context_tokens,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                snapshot_root=root_path / "snaps",
            )
            if not pilot_traces:
                continue

            # Fork at the highest-entropy decision turn.
            fork_turn = max(pilot_traces, key=lambda tr: tr.mean_entropy)
            branch_rewards = [pilot_reward]
            branch_samples = [(fork_turn.prompt_ids, fork_turn.completion_ids)]

            for b_idx in range(1, num_branches):
                b_ws = root_path / f"branch_{b_idx}"
                fork_sandbox(fork_turn.pre_ws_snapshot, b_ws)
                b_reward, b_traces = _rollout_episode(
                    model,
                    tokenizer,
                    task,
                    fork_turn.pre_messages,
                    b_ws,
                    max_turns=max(1, max_turns - 1),
                    max_context_tokens=max_context_tokens,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )
                if b_traces:
                    branch_rewards.append(b_reward)
                    branch_samples.append((b_traces[0].prompt_ids, b_traces[0].completion_ids))

            advantages = compute_group_advantages(branch_rewards)
            if advantages is None:
                print(f"Step {step+1}/{num_steps} | task={task.task_id} | zero-var rewards={branch_rewards}")
                continue

            model.train()
            optimizer.zero_grad()
            total_loss = 0.0
            for (p_ids, c_ids), adv in zip(branch_samples, advantages):
                if c_ids.numel() == 0:
                    continue
                full_ids = torch.cat([p_ids, c_ids], dim=0).unsqueeze(0).to(model.device)
                logits = model(full_ids).logits[0]
                p_len = p_ids.shape[0]
                comp_logits = logits[p_len - 1 : -1]
                log_probs = F.log_softmax(comp_logits.float(), dim=-1)
                tok_lp = log_probs.gather(-1, c_ids.to(model.device).unsqueeze(-1)).squeeze(-1)
                loss = -(adv * tok_lp.mean()) / len(branch_samples)
                loss.backward()
                total_loss += float(loss.item())

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            mean_r = sum(branch_rewards) / len(branch_rewards)
            print(
                f"Step {step+1}/{num_steps} | task={task.task_id} | "
                f"fork_H={fork_turn.mean_entropy:.3f} | mean_R={mean_r:.3f} | loss={total_loss:.4f}"
            )

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    if cfg.get("push_to_hub") and cfg.get("hub_model_id"):
        model.push_to_hub(cfg["hub_model_id"])
        tokenizer.push_to_hub(cfg["hub_model_id"])
