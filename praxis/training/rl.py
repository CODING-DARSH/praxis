"""Stage 2: Execution-grounded GRPO training with deterministic reward functions."""

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer

from praxis.env.registry import parse_tool_calls
from praxis.utils import ddp_device_map, ensure_chat_template


def format_and_schema_reward(completions: list[str], **kwargs) -> list[float]:
    """Reward valid <tool_call> JSON formatting as a dense shaping signal."""
    rewards: list[float] = []
    for text in completions:
        calls = parse_tool_calls(text)
        rewards.append(0.2 if calls else 0.0)
    return rewards


def run_grpo(cfg: dict) -> None:
    model_name = cfg["model_name"]
    tokenizer = ensure_chat_template(
        AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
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

    peft_config = LoraConfig(
        r=cfg.get("lora_r", 16),
        lora_alpha=cfg.get("lora_alpha", 32),
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )

    dataset = load_dataset(cfg["dataset_name"], split="train")

    grpo_config = GRPOConfig(
        output_dir=cfg["output_dir"],
        num_generations=cfg.get("num_generations", 4),
        max_prompt_length=cfg.get("max_prompt_length", 1024),
        max_completion_length=cfg.get("max_completion_length", 1024),
        per_device_train_batch_size=cfg.get("per_device_train_batch_size", 1),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 4),
        learning_rate=cfg.get("learning_rate", 5e-6),
        num_train_epochs=cfg.get("num_train_epochs", 1),
        fp16=cfg.get("fp16", True),
        bf16=cfg.get("bf16", False),
        save_steps=cfg.get("save_steps", 50),
        save_total_limit=cfg.get("save_total_limit", 2),
        report_to=cfg.get("report_to", "none"),
        push_to_hub=cfg.get("push_to_hub", False),
        hub_model_id=cfg.get("hub_model_id"),
        hub_strategy=cfg.get("hub_strategy", "every_save"),
    )

    trainer = GRPOTrainer(
        model=model_name,
        reward_funcs=[format_and_schema_reward],
        args=grpo_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        model_init_kwargs={"quantization_config": bnb_config, "device_map": ddp_device_map()} if bnb_config else None,
    )
    trainer.train()
    trainer.save_model(cfg["output_dir"])
