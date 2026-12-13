"""Shared utilities for tokenizer chat templates and distributed device mapping."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

# Standard ChatML + <tool_call> template for raw base models without a native chat_template.
BASE_TOOL_CHAT_TEMPLATE = (
    "{%- if tools %}"
    "{{- '<|im_start|>system\\nYou are a helpful assistant with access to tools.\\n\\n' }}"
    "{{- 'Available tools:\\n' }}"
    "{%- for tool in tools %}"
    "{{- tool | tojson + '\\n' }}"
    "{%- endfor %}"
    "{{- '\\nTo call a tool, wrap JSON in <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>.<|im_end|>\\n' }}"
    "{%- endif %}"
    "{%- for message in messages %}"
    "{%- if message['role'] == 'tool' %}"
    "{{- '<|im_start|>user\\n<tool_response>\\n' + (message['content'] or '') + '\\n</tool_response><|im_end|>\\n' }}"
    "{%- else %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + (message['content'] or '') + '<|im_end|>\\n' }}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- endif %}"
)


def ensure_chat_template(tokenizer: "PreTrainedTokenizerBase") -> Any:
    """Ensure raw base tokenizers have pad_token and a tool-aware chat_template."""
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if not getattr(tokenizer, "chat_template", None):
        tokenizer.chat_template = BASE_TOOL_CHAT_TEMPLATE
    return tokenizer


def ddp_device_map() -> dict[str, int] | str:
    """Return per-process device map for accelerate DDP, or 'auto' for single-process."""
    from accelerate import PartialState

    state = PartialState()
    if state.num_processes > 1:
        return {"": state.local_process_index}
    return "auto"
