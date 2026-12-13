"""Tool registry and safe execution dispatcher."""

import json
import re
from dataclasses import dataclass
from typing import Any, Callable
from pydantic import BaseModel, ValidationError


@dataclass
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[..., str]

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }


class ToolRegistry:
    """Maintains available tools, validates arguments, and executes calls."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(
        self,
        name: str,
        description: str,
        args_model: type[BaseModel],
        fn: Callable[..., str],
    ) -> None:
        self._tools[name] = ToolSpec(
            name=name,
            description=description,
            args_model=args_model,
            fn=fn,
        )

    def schemas(self) -> list[dict[str, Any]]:
        return [t.to_openai_schema() for t in self._tools.values()]

    def execute(self, name: str, raw_args: dict[str, Any] | str) -> tuple[bool, str]:
        """Validate args and run tool. Returns (success, observation_text)."""
        if name not in self._tools:
            return False, f"Error: unknown tool '{name}'. Available: {list(self._tools)}"

        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args)
            except json.JSONDecodeError as e:
                return False, f"Error: invalid JSON arguments: {e}"

        spec = self._tools[name]
        try:
            validated = spec.args_model.model_validate(raw_args)
        except ValidationError as e:
            return False, f"Error: argument validation failed: {e}"

        try:
            output = spec.fn(**validated.model_dump())
            return True, str(output)
        except Exception as e:
            return False, f"Error: execution failed: {type(e).__name__}: {e}"


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Extract JSON tool calls from <tool_call> tags or fallback bare JSON objects."""
    calls: list[dict[str, Any]] = []
    for match in _TOOL_CALL_RE.finditer(text):
        try:
            payload = json.loads(match.group(1))
            if isinstance(payload, dict) and "name" in payload:
                calls.append(payload)
        except json.JSONDecodeError:
            continue
    if calls:
        return calls

    # Fallback: extract non-duplicate {"name": ..., "arguments": ...} JSON objects in order.
    decoder = json.JSONDecoder()
    idx = 0
    seen: set[str] = set()
    while idx < len(text) and len(calls) < 6:
        pos = text.find("{", idx)
        if pos == -1:
            break
        try:
            payload, end = decoder.raw_decode(text, pos)
            if isinstance(payload, dict) and "name" in payload and "arguments" in payload:
                sig = json.dumps(payload, sort_keys=True)
                if sig not in seen:
                    seen.add(sig)
                    calls.append(payload)
            idx = end
        except json.JSONDecodeError:
            idx = pos + 1
    return calls
