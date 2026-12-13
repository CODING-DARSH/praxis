"""Stage 1: Supervised Fine-Tuning with TRL SFTTrainer, packing, assistant-only loss, and QLoRA/DDP."""

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from praxis.utils import ddp_device_map, ensure_chat_template


def run_sft(cfg: dict) -> None:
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

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map=ddp_device_map(),
        trust_remote_code=True,
    )

    peft_config = LoraConfig(
        r=cfg.get("lora_r", 16),
        lora_alpha=cfg.get("lora_alpha", 32),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        target_modules=cfg.get("lora_target_modules", "all-linear"),
        task_type="CAUSAL_LM",
    )

    dataset = load_dataset(cfg["dataset_name"], split="train")
    if cfg.get("max_train_samples"):
        dataset = dataset.select(range(min(cfg["max_train_samples"], len(dataset))))

    sft_config = SFTConfig(
        output_dir=cfg["output_dir"],
        max_length=cfg.get("max_seq_length", 4096),
        packing=cfg.get("packing", True),
        assistant_only_loss=cfg.get("assistant_only_loss", True),
        max_steps=cfg.get("max_steps", -1),
        num_train_epochs=cfg.get("num_train_epochs", 2),
        per_device_train_batch_size=cfg.get("per_device_train_batch_size", 1),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 8),
        learning_rate=cfg.get("learning_rate", 2e-4),
        warmup_ratio=cfg.get("warmup_ratio", 0.05),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        weight_decay=cfg.get("weight_decay", 0.01),
        max_grad_norm=cfg.get("max_grad_norm", 1.0),
        gradient_checkpointing=cfg.get("gradient_checkpointing", True),
        fp16=cfg.get("fp16", True),
        bf16=cfg.get("bf16", False),
        logging_steps=cfg.get("logging_steps", 10),
        save_steps=cfg.get("save_steps", 100),
        save_total_limit=cfg.get("save_total_limit", 2),
        report_to=cfg.get("report_to", "none"),
        push_to_hub=cfg.get("push_to_hub", False),
        hub_model_id=cfg.get("hub_model_id"),
        hub_strategy=cfg.get("hub_strategy", "every_save"),
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train(resume_from_checkpoint=cfg.get("resume_from_checkpoint"))
    trainer.save_model(cfg["output_dir"])
