"""Multi-source dataset ingestion, normalization, deduplication, and Hub upload for Praxis SFT."""

import ast
import hashlib
import json
import random
import re
from typing import Any
from datasets import Dataset, load_dataset

from praxis.data.schema import Message, ToolCall, ToolDefinition, Trajectory


def _hash_messages(messages: list[dict[str, Any]]) -> str:
    raw = json.dumps(messages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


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


def _extract_tools_json(sys_text: str) -> list[dict[str, Any]]:
    """Extract the first JSON array of tool definitions from a system prompt."""
    start = sys_text.find("[{")
    if start == -1:
        return []
    try:
        parsed, _ = json.JSONDecoder().raw_decode(sys_text, start)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def _extract_json_objects(text: str) -> list[dict[str, Any]]:
    """Extract one or more sequential JSON objects from a string."""
    objs: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(text):
        pos = text.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, pos)
            if isinstance(obj, dict):
                objs.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = pos + 1
    return objs


def _parse_python_tool_calls(text: str, tool_names: list[str] | None = None) -> list[ToolCall] | None:
    """Parse ToolACE-style `[Tool Name(arg1="val1", ...)]` into ToolCall objects."""
    stripped = text.strip()
    if not (stripped.startswith("[") and stripped.endswith("]")):
        return None

    placeholder_map: dict[str, str] = {}
    sanitized = stripped
    if tool_names:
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


def adapt_toolace(row: dict[str, Any], idx: int) -> Trajectory | None:
    """Convert Team-ACE/ToolACE row into canonical Trajectory."""
    try:
        tools = [
            ToolDefinition(
                name=t["name"],
                description=t.get("description", ""),
                parameters=_normalize_parameters(t.get("parameters", {})),
            )
            for t in _extract_tools_json(row.get("system", ""))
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


_GLAIVE_TURN_RE = re.compile(r"(USER:|ASSISTANT:|FUNCTION RESPONSE:)")


def adapt_glaive(row: dict[str, Any], idx: int) -> Trajectory | None:
    """Convert glaiveai/glaive-function-calling-v2 row into canonical Trajectory."""
    try:
        raw_objs = _extract_json_objects(row.get("system", ""))
        tools = [
            ToolDefinition(
                name=t["name"],
                description=t.get("description", ""),
                parameters=_normalize_parameters(t.get("parameters", {})),
            )
            for t in raw_objs
            if "name" in t
        ]
        if not tools:
            return None

        parts = _GLAIVE_TURN_RE.split(row.get("chat", ""))
        messages: list[Message] = []
        has_tool_call = False
        i = 1
        while i + 1 < len(parts):
            marker = parts[i]
            body = parts[i + 1].replace("<|endoftext|>", "").strip()
            i += 2
            if marker == "USER:" and body:
                messages.append(Message(role="user", content=body))
            elif marker == "FUNCTION RESPONSE:" and body:
                messages.append(Message(role="tool", content=body))
            elif marker == "ASSISTANT:" and body:
                if "<functioncall>" in body:
                    fc_raw = body.split("<functioncall>", 1)[1].strip()
                    fc_objs = _extract_json_objects(fc_raw)
                    if not fc_objs:
                        try:
                            lit = ast.literal_eval(fc_raw.splitlines()[0].strip())
                            if isinstance(lit, dict):
                                fc_objs = [lit]
                        except Exception:
                            pass
                    if not fc_objs or "name" not in fc_objs[0]:
                        return None
                    args = fc_objs[0].get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = ast.literal_eval(args)
                    if not isinstance(args, dict):
                        return None
                    has_tool_call = True
                    messages.append(
                        Message(role="assistant", tool_calls=[ToolCall(name=fc_objs[0]["name"], arguments=args)])
                    )
                else:
                    messages.append(Message(role="assistant", content=body))

        if not has_tool_call or len(messages) < 2:
            return None
        return Trajectory(task_id=f"glaive_{idx}", tools=tools, messages=messages, source="glaive")
    except Exception:
        return None


_HERMES_TC_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def adapt_hermes(row: dict[str, Any], idx: int) -> Trajectory | None:
    """Convert NousResearch/hermes-function-calling-v1 row into canonical Trajectory."""
    try:
        tools_raw = row.get("tools") or _extract_tools_json(
            next((c["value"] for c in row.get("conversations", []) if c.get("from") == "system"), "")
        )
        if isinstance(tools_raw, str):
            tools_raw = json.loads(tools_raw)
        tools: list[ToolDefinition] = []
        for item in tools_raw or []:
            fn = item.get("function", item) if isinstance(item, dict) else {}
            if "name" in fn:
                tools.append(
                    ToolDefinition(
                        name=fn["name"],
                        description=fn.get("description", ""),
                        parameters=_normalize_parameters(fn.get("parameters", {})),
                    )
                )

        messages: list[Message] = []
        has_tool_call = False
        for turn in row.get("conversations", []):
            role_raw = turn.get("from", "")
            val = turn.get("value", "")
            if role_raw == "human":
                messages.append(Message(role="user", content=val))
            elif role_raw == "tool":
                messages.append(Message(role="tool", content=val))
            elif role_raw == "gpt":
                matches = _HERMES_TC_RE.findall(val)
                if matches:
                    calls: list[ToolCall] = []
                    for m in matches:
                        obj = json.loads(m)
                        args = obj.get("arguments", {})
                        if isinstance(args, str):
                            args = json.loads(args)
                        calls.append(ToolCall(name=obj["name"], arguments=args))
                    has_tool_call = True
                    messages.append(Message(role="assistant", tool_calls=calls))
                else:
                    messages.append(Message(role="assistant", content=val))

        if not has_tool_call or len(messages) < 2:
            return None
        return Trajectory(task_id=f"hermes_{idx}", tools=tools, messages=messages, source="hermes")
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
                parameters=_normalize_parameters(t.get("parameters", {})),
            )
            for t in tools_raw
        ]
        tool_calls = [ToolCall(name=a["name"], arguments=a.get("arguments", {})) for a in answers_raw]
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


def generate_praxis_native_trajectories(count: int = 800) -> list[Trajectory]:
    """Generate deterministic multi-turn Praxis sandbox, recovery, and fold_context trajectories."""
    praxis_tools = [
        ToolDefinition(name="execute_python", description="Run Python code in the workspace.", parameters=_normalize_parameters({"properties": {"code": {"type": "string", "description": "Python code"}}, "required": ["code"]})),
        ToolDefinition(name="read_file", description="Read a UTF-8 file in the workspace.", parameters=_normalize_parameters({"properties": {"path": {"type": "string", "description": "File path"}}, "required": ["path"]})),
        ToolDefinition(name="write_file", description="Write a UTF-8 file in the workspace.", parameters=_normalize_parameters({"properties": {"path": {"type": "string", "description": "File path"}, "content": {"type": "string", "description": "Content"}}, "required": ["path", "content"]})),
        ToolDefinition(name="list_files", description="List files in a workspace directory.", parameters=_normalize_parameters({"properties": {"subdir": {"type": "string", "description": "Subdir"}}, "required": []})),
        ToolDefinition(name="fold_context", description="Compress older tool outputs into a compact memory summary.", parameters=_normalize_parameters({"properties": {"summary": {"type": "string", "description": "Summary"}, "keep_last_turns": {"type": "integer", "description": "Turns to keep"}}, "required": ["summary"]})),
    ]

    rng = random.Random(42)
    trajs: list[Trajectory] = []
    for i in range(count):
        mode = i % 3
        if mode == 0:
            # Recovery trajectory: read missing file -> list_files -> read nested -> write output
            folder = rng.choice(["cfg", "secrets", "data", "env"])
            fname = rng.choice(["key.txt", "port.txt", "token.txt"])
            val = f"VAL-{rng.randint(1000, 9999)}"
            trajs.append(
                Trajectory(
                    task_id=f"praxis_rec_{i}",
                    tools=praxis_tools,
                    has_recovery=True,
                    source="praxis_native",
                    messages=[
                        Message(role="user", content=f"Read `{fname}` and save its contents to `out.txt`. If missing from root, list files to find it."),
                        Message(role="assistant", tool_calls=[ToolCall(name="read_file", arguments={"path": fname})]),
                        Message(role="tool", content=f"Error: execution failed: FileNotFoundError: File not found: {fname}"),
                        Message(role="assistant", tool_calls=[ToolCall(name="list_files", arguments={"subdir": "."})]),
                        Message(role="tool", content=f"{folder}/"),
                        Message(role="assistant", tool_calls=[ToolCall(name="read_file", arguments={"path": f"{folder}/{fname}"})]),
                        Message(role="tool", content=val),
                        Message(role="assistant", tool_calls=[ToolCall(name="write_file", arguments={"path": "out.txt", "content": val})]),
                        Message(role="tool", content=f"Wrote {len(val)} chars to out.txt"),
                        Message(role="assistant", content=f"Located `{folder}/{fname}` after the initial missing-file error and wrote `{val}` to `out.txt`."),
                    ],
                )
            )
        elif mode == 1:
            # Context-folding trajectory: read noisy log -> fold_context -> write extracted token
            tok = f"ERR-{rng.randint(100, 999)}"
            noisy = "\n".join([f"INFO ok latency={k}ms" for k in range(20)] + [f"CRITICAL code={tok}"])
            trajs.append(
                Trajectory(
                    task_id=f"praxis_fold_{i}",
                    tools=praxis_tools,
                    source="praxis_native",
                    messages=[
                        Message(role="user", content="Read `app.log`, extract the CRITICAL code, fold context, and write it to `err.txt`."),
                        Message(role="assistant", tool_calls=[ToolCall(name="read_file", arguments={"path": "app.log"})]),
                        Message(role="tool", content=noisy),
                        Message(role="assistant", tool_calls=[ToolCall(name="fold_context", arguments={"summary": f"Found CRITICAL code={tok} in app.log; next write err.txt", "keep_last_turns": 0})]),
                        Message(role="tool", content="Context folded."),
                        Message(role="assistant", tool_calls=[ToolCall(name="write_file", arguments={"path": "err.txt", "content": tok})]),
                        Message(role="tool", content=f"Wrote {len(tok)} chars to err.txt"),
                        Message(role="assistant", content=f"Extracted `{tok}` from `app.log`, folded the noisy logs, and saved it to `err.txt`."),
                    ],
                )
            )
        else:
            # Multi-step coding + execute_python verification
            a, b = rng.randint(3, 25), rng.randint(3, 25)
            trajs.append(
                Trajectory(
                    task_id=f"praxis_code_{i}",
                    tools=praxis_tools,
                    source="praxis_native",
                    messages=[
                        Message(role="user", content=f"Write `calc.py` defining `mul(x, y)` and verify `mul({a}, {b}) == {a*b}` with Python."),
                        Message(role="assistant", tool_calls=[ToolCall(name="write_file", arguments={"path": "calc.py", "content": f"def mul(x, y):\n    return x * y\n"})]),
                        Message(role="tool", content="Wrote 28 chars to calc.py"),
                        Message(role="assistant", tool_calls=[ToolCall(name="execute_python", arguments={"code": f"import calc; assert calc.mul({a}, {b}) == {a*b}; print('OK')"})]),
                        Message(role="tool", content="OK"),
                        Message(role="assistant", content=f"Created `calc.py` and verified `mul({a}, {b}) == {a*b}`."),
                    ],
                )
            )
    return trajs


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
    glaive_limit: int = 13000,
    hermes_limit: int = 1893,
    native_count: int = 800,
    multi_source: bool = False,
    push_repo: str | None = None,
) -> Dataset:
    """Normalize, deduplicate, and optionally push SFT dataset to Hugging Face Hub."""
    seen_hashes: set[str] = set()
    records: list[dict[str, Any]] = []

    def _add(trajs: list[Trajectory]) -> None:
        for traj in trajs:
            rec = to_trl_record(traj)
            if any(not (m["content"] or "").strip() for m in rec["messages"]):
                continue
            h = _hash_messages(rec["messages"])
            if h not in seen_hashes:
                seen_hashes.add(h)
                records.append(rec)

    ds_toolace = load_dataset("Team-ACE/ToolACE", split=f"train[:{limit}]")
    _add([t for i, r in enumerate(ds_toolace) if (t := adapt_toolace(r, i)) is not None])

    if multi_source:
        if glaive_limit > 0:
            ds_glaive = load_dataset("glaiveai/glaive-function-calling-v2", split=f"train[:{glaive_limit * 2}]")
            glaive_trajs: list[Trajectory] = []
            for i, r in enumerate(ds_glaive):
                t = adapt_glaive(r, i)
                if t is not None:
                    glaive_trajs.append(t)
                    if len(glaive_trajs) >= glaive_limit:
                        break
            _add(glaive_trajs)

        if hermes_limit > 0:
            ds_hermes = load_dataset("NousResearch/hermes-function-calling-v1", split=f"train[:{hermes_limit}]")
            _add([t for i, r in enumerate(ds_hermes) if (t := adapt_hermes(r, i)) is not None])

        if native_count > 0:
            _add(generate_praxis_native_trajectories(count=native_count))

    dataset = Dataset.from_list(records).shuffle(seed=42)
    if push_repo:
        dataset.push_to_hub(push_repo)
    return dataset
