"""Dataset ingestion, normalization, deduplication, and Hub upload for Praxis SFT."""

import ast
import hashlib
import json
import re
from typing import Any
from datasets import Dataset, load_dataset

from praxis.data.schema import Message, ToolCall, ToolDefinition, Trajectory


def _hash_messages(messages: list[dict[str, Any]]) -> str:
    raw = json.dumps(messages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _parse_python_tool_calls(text: str, tool_names: list[str] | None = None) -> list[ToolCall] | None:
    """Parse ToolACE-style `[Tool Name(arg1="val1", ...)]` into ToolCall objects."""
    stripped = text.strip()
    if not (stripped.startswith("[") and stripped.endswith("]")):
        return None

    placeholder_map: dict[str, str] = {}
    sanitized = stripped
    if tool_names:
        # Replace arbitrary tool names (spaces, slashes, hyphens) with valid Python identifiers before AST parsing.
        for idx, name in enumerate(sorted(set(tool_names), key=len, reverse=True)):
            token = f"__PRAXIS_TOOL_{idx}__"
            pattern = re.compile(rf"(?<=[\[,])\s*{re.escape(name)}\s*(?=\()")
            if pattern.search(sanitized):
                placeholder_map[token] = name
                sanitized = pattern.sub(f" {token}", sanitized)

    try:
        tree = ast.parse(sanitized, mode="eval")
    except SyntaxError:
        return None
    if not isinstance(tree.body, ast.List) or not tree.body.elts:
        return None

    calls: list[ToolCall] = []
    for elt in tree.body.elts:
        if not isinstance(elt, ast.Call) or not isinstance(elt.func, ast.Name):
            return None
        args: dict[str, Any] = {}
        for kw in elt.keywords:
            if kw.arg is None:
                return None
            try:
                args[kw.arg] = ast.literal_eval(kw.value)
            except Exception:
                return None
        orig_name = placeholder_map.get(elt.func.id, elt.func.id)
        calls.append(ToolCall(name=orig_name, arguments=args))
    return calls


def _extract_tools_json(sys_text: str) -> list[dict[str, Any]]:
    """Extract the first JSON array of tool definitions from a ToolACE system prompt."""
    start = sys_text.find("[{")
    if start == -1:
        return []
    try:
        parsed, _ = json.JSONDecoder().raw_decode(sys_text, start)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def _normalize_parameters(params: Any) -> dict[str, Any]:
    """Normalize tool parameters into a uniform Arrow-safe JSON schema."""
    if not isinstance(params, dict):
        return {"type": "object", "properties": {}, "required": []}
    props_raw = params.get("properties")
    props: dict[str, dict[str, str]] = {}
    if isinstance(props_raw, dict):
        for k, v in props_raw.items():
            if isinstance(v, dict):
                props[str(k)] = {
                    "type": str(v.get("type", "string")),
                    "description": str(v.get("description", "")),
                }
    req_raw = params.get("required")
    req = [str(r) for r in req_raw] if isinstance(req_raw, list) else []
    return {"type": "object", "properties": props, "required": req}


def adapt_toolace(row: dict[str, Any], idx: int) -> Trajectory | None:
    """Convert Team-ACE/ToolACE row into canonical Trajectory, requiring at least one tool call."""
    try:
        sys_text = row.get("system", "")
        tools = [
            ToolDefinition(
                name=t["name"],
                description=t.get("description", ""),
                parameters=_normalize_parameters(t.get("parameters", {})),
            )
            for t in _extract_tools_json(sys_text)
        ]

        tool_names = [t.name for t in tools]
        messages: list[Message] = []
        has_tool_call = False
        for turn in row.get("conversations", []):
            role_raw = turn.get("from", "")
            val = turn.get("value", "")
            if role_raw == "user":
                messages.append(Message(role="user", content=val))
            elif role_raw == "tool":
                messages.append(Message(role="tool", content=val))
            elif role_raw == "assistant":
                parsed_calls = _parse_python_tool_calls(val, tool_names=tool_names)
                if parsed_calls:
                    has_tool_call = True
                    messages.append(Message(role="assistant", tool_calls=parsed_calls))
                else:
                    messages.append(Message(role="assistant", content=val))

        if not has_tool_call or len(messages) < 2:
            return None
        return Trajectory(task_id=f"toolace_{idx}", tools=tools, messages=messages, source="toolace")
    except Exception:
        return None


def adapt_xlam(row: dict[str, Any], idx: int) -> Trajectory | None:
    """Convert Salesforce/xlam-function-calling-60k row into canonical Trajectory."""
    try:
        tools_raw = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
        answers_raw = json.loads(row["answers"]) if isinstance(row["answers"], str) else row["answers"]
        tools = [
            ToolDefinition(
                name=t["name"],
                description=t.get("description", ""),
                parameters=t.get("parameters", {}),
            )
            for t in tools_raw
        ]
        tool_calls = [
            ToolCall(name=a["name"], arguments=a.get("arguments", {}))
            for a in answers_raw
        ]
        if not tool_calls:
            return None
        return Trajectory(
            task_id=f"xlam_{idx}",
            tools=tools,
            messages=[
                Message(role="user", content=row["query"]),
                Message(role="assistant", tool_calls=tool_calls),
            ],
            source="xlam",
        )
    except Exception:
        return None


def to_trl_record(traj: Trajectory) -> dict[str, Any]:
    """Serialize canonical Trajectory to TRL conversational format with tools in system turn."""
    serialized_msgs: list[dict[str, Any]] = []
    if traj.tools:
        tools_block = "\n".join(json.dumps(t.model_dump()) for t in traj.tools)
        serialized_msgs.append(
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant with access to tools.\n\n"
                    f"Available tools:\n{tools_block}\n\n"
                    'To call a tool, wrap JSON in <tool_call>{"name": ..., "arguments": {...}}</tool_call>.'
                ),
            }
        )
    for m in traj.messages:
        if m.tool_calls:
            calls_text = "\n".join(
                f'<tool_call>\n{json.dumps({"name": c.name, "arguments": c.arguments})}\n</tool_call>'
                for c in m.tool_calls
            )
            content = f"{m.content}\n{calls_text}".strip() if m.content else calls_text
            serialized_msgs.append({"role": m.role, "content": content})
        else:
            serialized_msgs.append({"role": m.role, "content": m.content or ""})

    return {
        "task_id": traj.task_id,
        "source": traj.source,
        "messages": serialized_msgs,
    }


def build_sft_dataset(
    limit: int = 11300,
    push_repo: str | None = None,
) -> Dataset:
    """Download ToolACE, normalize, deduplicate, and optionally push praxis-sft-v1."""
    ds_raw = load_dataset("Team-ACE/ToolACE", split=f"train[:{limit}]")

    seen_hashes: set[str] = set()
    records: list[dict[str, Any]] = []

    for idx, row in enumerate(ds_raw):
        traj = adapt_toolace(row, idx)
        if traj is None:
            continue
        rec = to_trl_record(traj)
        h = _hash_messages(rec["messages"])
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        records.append(rec)

    dataset = Dataset.from_list(records).shuffle(seed=42)
    if push_repo:
        dataset.push_to_hub(push_repo)
    return dataset
