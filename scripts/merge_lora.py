"""Merge a QLoRA/LoRA PEFT adapter into its base model in FP16 for vLLM / GGUF serving."""

from __future__ import annotations

import argparse
from pathlib import Path


def merge_and_save(
    base_model: str,
    adapter: str,
    output_dir: str,
    push_to_hub: str | None = None,
    dtype: str = "float16",
) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from praxis.utils import ensure_chat_template

    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading base model: {base_model} ({dtype})")
    tokenizer = ensure_chat_template(
        AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch_dtype,
        device_map="auto",
        trust_remote_code=True,
    )

    print(f"Loading PEFT adapter: {adapter}")
    peft_model = PeftModel.from_pretrained(model, adapter)

    print("Merging LoRA weights into base model...")
    merged = peft_model.merge_and_unload()

    print(f"Saving merged model to {out_path}...")
    merged.save_pretrained(str(out_path), safe_serialization=True)
    tokenizer.save_pretrained(str(out_path))

    if push_to_hub:
        print(f"Pushing merged model to Hugging Face Hub: {push_to_hub}")
        merged.push_to_hub(push_to_hub, safe_serialization=True)
        tokenizer.push_to_hub(push_to_hub)

    print("Done.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge PEFT LoRA adapter into base model for vLLM/GGUF.")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-7B")
    parser.add_argument("--adapter", default="darshvit20/praxis-grpo-7b")
    parser.add_argument("--output-dir", default="outputs/praxis-grpo-7b-merged")
    parser.add_argument("--push-to-hub", default=None, help="Optional HF repo id, e.g. darshvit20/praxis-grpo-7b-merged")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    args = parser.parse_args()

    merge_and_save(
        base_model=args.base_model,
        adapter=args.adapter,
        output_dir=args.output_dir,
        push_to_hub=args.push_to_hub,
        dtype=args.dtype,
    )


if __name__ == "__main__":
    main()
