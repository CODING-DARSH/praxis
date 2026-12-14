"""Stage 2: Execution-grounded GRPO training with deterministic sandbox rewards."""

import inspect
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer

from praxis.env.tasks import build_rl_prompt_records, execution_reward
from praxis.utils import ddp_device_map, ensure_chat_template


def run_grpo(cfg: dict) -> None:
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
        peft_config = None
    else:
        model = base_model
        peft_config = LoraConfig(
            r=cfg.get("lora_r", 16),
            lora_alpha=cfg.get("lora_alpha", 32),
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        )

    records = build_rl_prompt_records(tokenizer, use_rl_50=cfg.get("use_rl_50", False))
    repeat = cfg.get("dataset_repeat", 8)
    dataset = Dataset.from_list(records * repeat).shuffle(seed=42)

    raw_grpo_kwargs = dict(
        output_dir=cfg["output_dir"],
        num_generations=cfg.get("num_generations", 4),
        max_prompt_length=cfg.get("max_prompt_length", 1024),
        max_completion_length=cfg.get("max_completion_length", 512),
        max_steps=cfg.get("max_steps", -1),
        per_device_train_batch_size=cfg.get("per_device_train_batch_size", 1),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 4),
        learning_rate=cfg.get("learning_rate", 5e-6),
        num_train_epochs=cfg.get("num_train_epochs", 1),
        gradient_checkpointing=True,
        fp16=cfg.get("fp16", True),
        bf16=cfg.get("bf16", False),
        logging_steps=cfg.get("logging_steps", 5),
        save_steps=cfg.get("save_steps", 20),
        save_total_limit=cfg.get("save_total_limit", 2),
        report_to=cfg.get("report_to", "none"),
        push_to_hub=cfg.get("push_to_hub", False),
        hub_model_id=cfg.get("hub_model_id"),
        hub_strategy=cfg.get("hub_strategy", "every_save"),
    )
    valid_params = set(inspect.signature(GRPOConfig.__init__).parameters)
    grpo_config = GRPOConfig(**{k: v for k, v in raw_grpo_kwargs.items() if k in valid_params})

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[execution_reward],
        args=grpo_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(cfg["output_dir"])
