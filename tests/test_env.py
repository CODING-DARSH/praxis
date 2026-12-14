"""Unit tests for Praxis environment tools, sandbox boundaries, and schemas."""

from pathlib import Path
from jinja2 import Template
from praxis.data.prepare import (
    _parse_python_tool_calls,
    adapt_glaive,
    adapt_hermes,
    adapt_xlam,
    generate_praxis_native_trajectories,
    to_trl_record,
)
from praxis.data.schema import Message, ToolCall, Trajectory
from praxis.env.registry import parse_tool_calls
from praxis.env.tasks import execution_reward, get_rl_tasks
from praxis.env.tools import build_default_registry
from praxis.eval.bfcl import score_bfcl_prediction
from praxis.eval.humaneval import evaluate_humaneval_sample, extract_python_code
from praxis.utils import BASE_TOOL_CHAT_TEMPLATE


def test_tool_registry_write_read_and_exec(tmp_path: Path) -> None:
    reg = build_default_registry(tmp_path)

    ok, _ = reg.execute("write_file", {"path": "hello.py", "content": "print(6 * 7)"})
    assert ok

    ok, content = reg.execute("read_file", {"path": "hello.py"})
    assert ok and "print(6 * 7)" in content

    ok, out = reg.execute("execute_python", {"code": "exec(open('hello.py').read())"})
    assert ok and out.strip() == "42"


def test_sandbox_blocks_path_escape(tmp_path: Path) -> None:
    reg = build_default_registry(tmp_path)
    ok, obs = reg.execute("read_file", {"path": "../outside.txt"})
    assert not ok
    assert "escapes sandbox" in obs


def test_parse_tool_calls() -> None:
    text = 'Let me check.\n<tool_call>\n{"name": "list_files", "arguments": {"subdir": "."}}\n</tool_call>'
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0]["name"] == "list_files"


def test_trajectory_schema() -> None:
    traj = Trajectory(
        task_id="t1",
        messages=[
            Message(role="user", content="Run test"),
            Message(
                role="assistant",
                tool_calls=[ToolCall(name="list_files", arguments={"subdir": "."})],
            ),
        ],
    )
    assert traj.task_id == "t1"
    assert len(traj.messages) == 2


def test_xlam_adapter_to_trl() -> None:
    row = {
        "query": "Check weather in Tokyo",
        "tools": '[{"name": "get_weather", "description": "Get weather", "parameters": {"type": "object"}}]',
        "answers": '[{"name": "get_weather", "arguments": {"city": "Tokyo"}}]',
    }
    traj = adapt_xlam(row, 0)
    assert traj is not None
    rec = to_trl_record(traj)
    assert len(rec["messages"]) == 3
    assert rec["messages"][0]["role"] == "system"
    assert "<tool_call>" in rec["messages"][2]["content"]


def test_base_chat_template_renders_tools_and_turns() -> None:
    import json
    tpl = Template(BASE_TOOL_CHAT_TEMPLATE)
    tpl.globals["tojson"] = json.dumps
    rendered = tpl.render(
        tools=[{"name": "list_files", "description": "List files"}],
        messages=[
            {"role": "user", "content": "List dir"},
            {"role": "assistant", "content": '<tool_call>\n{"name": "list_files", "arguments": {}}\n</tool_call>'},
            {"role": "tool", "content": "main.py"},
        ],
        add_generation_prompt=True,
    )
    assert "<|im_start|>system" in rendered
    assert "<|im_start|>assistant" in rendered
    assert "<tool_response>" in rendered


def test_parse_toolace_spaced_and_slashed_names() -> None:
    calls = _parse_python_tool_calls(
        '[SEC Filings(identifier="AAPL"), /madlibs-diceware(nphrase=2)]',
        tool_names=["SEC Filings", "/madlibs-diceware"],
    )
    assert calls is not None
    assert len(calls) == 2
    assert calls[0].name == "SEC Filings"
    assert calls[0].arguments == {"identifier": "AAPL"}
    assert calls[1].name == "/madlibs-diceware"


def test_execution_reward_scores_solve_vs_fail() -> None:
    tasks = {t.task_id: t for t in get_rl_tasks()}
    assert len(tasks) >= 8

    solve_completion = '<tool_call>\n{"name": "write_file", "arguments": {"path": "hello.py", "content": "print(\'praxis\')"}}\n</tool_call>'
    fail_completion = '<tool_call>\n{"name": "list_files", "arguments": {"subdir": "."}}\n</tool_call>'
    bad_completion = "I cannot do that."

    scores = execution_reward(
        [solve_completion, fail_completion, bad_completion],
        ["rl_write_hello", "rl_write_hello", "rl_write_hello"],
    )
    assert scores[0] == 1.5  # 0.2 format + 0.3 exec + 1.0 verified
    assert scores[1] == 0.5  # 0.2 format + 0.3 exec + 0.0 not solved
    assert scores[2] == 0.0  # no tool call

    # Also handle conversational list-of-dict completions defensively
    conv_scores = execution_reward([[{"role": "assistant", "content": solve_completion}]], ["rl_write_hello"])
    assert conv_scores[0] == 1.5


def test_bfcl_scoring() -> None:
    gt = [{"calculate_triangle_area": {"base": [10], "height": [5], "unit": ["units", ""]}}]
    good = '<tool_call>\n{"name": "calculate_triangle_area", "arguments": {"base": 10, "height": 5}}\n</tool_call>'
    wrong_arg = '<tool_call>\n{"name": "calculate_triangle_area", "arguments": {"base": 99, "height": 5}}\n</tool_call>'
    bad = "The area is 25."

    assert score_bfcl_prediction(good, gt) == {"parsed": True, "fn_match": True, "passed": True}
    assert score_bfcl_prediction(wrong_arg, gt) == {"parsed": True, "fn_match": True, "passed": False}
    assert score_bfcl_prediction(bad, gt) == {"parsed": False, "fn_match": False, "passed": False}


def test_humaneval_extraction_and_execution() -> None:
    prompt = "def add(a: int, b: int) -> int:\n    \"\"\"Add two ints.\"\"\"\n"
    test_code = "def check(candidate):\n    assert candidate(2, 3) == 5\n"

    fenced = "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"
    body_only = "    return a + b"
    wrong = "    return a - b"

    assert "def add" in extract_python_code(fenced)
    assert evaluate_humaneval_sample(prompt, fenced, test_code, "add") is True
    assert evaluate_humaneval_sample(prompt, body_only, test_code, "add") is True
    assert evaluate_humaneval_sample(prompt, wrong, test_code, "add") is False


def test_glaive_hermes_and_native_adapters() -> None:
    g_row = {
        "system": 'SYSTEM: functions:\n{"name": "get_news", "description": "Get news", "parameters": {"type": "object", "properties": {"country": {"type": "string"}}}}',
        "chat": 'USER: US news?\n\nASSISTANT: <functioncall> {"name": "get_news", "arguments": "{\\"country\\": \\"US\\"}"} <|endoftext|>\n\nFUNCTION RESPONSE: {"ok": true}\n\nASSISTANT: Here is US news. <|endoftext|>',
    }
    g_traj = adapt_glaive(g_row, 0)
    assert g_traj is not None and g_traj.messages[1].tool_calls[0].name == "get_news"

    h_row = {
        "tools": '[{"type": "function", "function": {"name": "ping", "description": "Ping", "parameters": {}}}]',
        "conversations": [
            {"from": "human", "value": "Ping"},
            {"from": "gpt", "value": '<tool_call>\n{"name": "ping", "arguments": {}}\n</tool_call>'},
        ],
    }
    h_traj = adapt_hermes(h_row, 0)
    assert h_traj is not None and h_traj.messages[1].tool_calls[0].name == "ping"

    native = generate_praxis_native_trajectories(6)
    assert len(native) == 6
    assert any(t.has_recovery for t in native)
