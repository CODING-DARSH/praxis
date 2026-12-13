"""Dataset ingestion, normalization, deduplication, and Hub upload for Praxis SFT."""

import hashlib
import json
from typing import Any
from datasets import Dataset, load_dataset

from praxis.data.schema import Message, ToolCall, ToolDefinition, Trajectory


def _hash_messages(messages: list[dict[str, Any]]) -> str:
    raw = json.dumps(messages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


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
    xlam_limit: int = 8000,
    push_repo: str | None = None,
) -> Dataset:
    """Download, normalize, deduplicate, and optionally push praxis-sft-v1."""
    ds_xlam = load_dataset("Salesforce/xlam-function-calling-60k", split=f"train[:{xlam_limit}]")

    seen_hashes: set[str] = set()
    records: list[dict[str, Any]] = []

    for idx, row in enumerate(ds_xlam):
        traj = adapt_xlam(row, idx)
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
