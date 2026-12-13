"""Unified serving client supporting Hugging Face local generation and vLLM OpenAI API."""

from typing import Any


class ModelClient:
    """Thin abstraction so evaluation and rollouts are decoupled from serving backend."""

    def __init__(self, cfg: dict) -> None:
        self.backend = cfg.get("backend", "hf")
        self.model_name = cfg["model_name"]
        self.temperature = cfg.get("temperature", 0.0)
        self.max_new_tokens = cfg.get("max_new_tokens", 512)

        if self.backend == "vllm":
            from openai import OpenAI
            self.client = OpenAI(base_url=cfg["vllm_base_url"], api_key="EMPTY")
        elif self.backend == "hf":
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from praxis.utils import ensure_chat_template

            self.tokenizer = ensure_chat_template(
                AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
            )
            base = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
            )
            adapter_path = cfg.get("adapter_path")
            self.model = PeftModel.from_pretrained(base, adapter_path) if adapter_path else base
            self.model.eval()
        else:
            raise ValueError(f"Unsupported serving backend: {self.backend}")

    def generate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> str:
        if self.backend == "vllm":
            resp = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                tools=tools,
                temperature=self.temperature,
                max_tokens=self.max_new_tokens,
            )
            return resp.choices[0].message.content or ""

        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        eos_ids = [self.tokenizer.eos_token_id] if self.tokenizer.eos_token_id is not None else []
        im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end_id, int) and im_end_id not in eos_ids:
            eos_ids.append(im_end_id)

        gen_kwargs = dict(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=self.temperature > 0,
            temperature=self.temperature if self.temperature > 0 else None,
            eos_token_id=eos_ids or None,
        )
        try:
            output_ids = self.model.generate(
                **gen_kwargs,
                tokenizer=self.tokenizer,
                stop_strings=["</tool_call>"],
            )
        except TypeError:
            output_ids = self.model.generate(**gen_kwargs)
        new_tokens = output_ids[0][inputs["input_ids"].shape[-1]:]
        decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=False)
        for tok in ("<|im_end|>", "<|endoftext|>"):
            decoded = decoded.replace(tok, "")
        return decoded.strip()
