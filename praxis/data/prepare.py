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


def _parse_python_tool_calls(text: str) -> list[ToolCall] | None:
    """Parse ToolACE-style `[FuncName(arg1="val1", ...)]` into ToolCall objects."""
    stripped = text.strip()
    if not (stripped.startswith("[") and stripped.endswith("]")):
        return None
    try:
        # Tool names in ToolACE can have spaces (e.g. "SEC Filings(...)"); normalize only valid AST calls.
        tree = ast.parse(stripped, mode="eval")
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
        calls.append(ToolCall(name=elt.func.id, arguments=args))
    return calls


_TOOLS_JSON_RE = re.compile(r"(\[\s*\{.*\}\s*\])\s*$", re.DOTALL)


def adapt_toolace(row: dict[str, Any], idx: int) -> Trajectory | None:
    """Convert Team-ACE/ToolACE row into canonical Trajectory."""
    try:
        sys_text = row.get("system", "")
        tools: list[ToolDefinition] = []
        m_tools = _TOOLS_JSON_RE.search(sys_text)
        if m_tools:
            for t in json.loads(m_tools.group(1)):
                tools.append(
                    ToolDefinition(
                        name=t["name"],
                        description=t.get("description", ""),
                        parameters=t.get("parameters", {}),
                    )
                )

        messages: list[Message] = []
        for turn in row.get("conversations", []):
            role_raw = turn.get("from", "")
            val = turn.get("value", "")
            if role_raw == "user":
                messages.append(Message(role="user", content=val))
            elif role_raw == "tool":
                messages.append(Message(role="tool", content=val))
            elif role_raw == "assistant":
                parsed_calls = _parse_python_tool_calls(val)
                if parsed_calls:
                    messages.append(Message(role="assistant", tool_calls=parsed_calls))
                else:
                    messages.append(Message(role="assistant", content=val))

        if len(messages) < 2:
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
    """Serialize canonical Trajectory to TRL conversational tool-calling format."""
    serialized_msgs: list[dict[str, Any]] = []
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
        "tools": [t.model_dump() for t in traj.tools],
        "messages": serialized_msgs,
    }


def build_sft_dataset(
    limit: int = 10000,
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
