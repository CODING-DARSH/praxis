"""Canonical trajectory and tool schemas for Praxis."""

from typing import Any, Literal
from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    """A single structured tool invocation emitted by the assistant."""

    id: str | None = None
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    """One conversational turn in a trajectory."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    name: str | None = None
    tool_call_id: str | None = None


class ToolDefinition(BaseModel):
    """OpenAI-style function/tool schema."""

    name: str
    description: str
    parameters: dict[str, Any]


class Trajectory(BaseModel):
    """Normalized multi-turn agentic trajectory."""

    task_id: str
    tools: list[ToolDefinition] = Field(default_factory=list)
    messages: list[Message]
    verified: bool = False
    has_recovery: bool = False
    source: str = "custom"
