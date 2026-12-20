"""Benchmark Python regex/JSON parser vs. C++17 praxis_engine."""

import time
from praxis.env.registry import parse_tool_calls
from praxis.serving.cpp_engine import cpp_available, extract_tool_call_fast

SAMPLES = [
    'Let me write the file.\n<tool_call>\n{"name": "write_file", "arguments": {"path": "app.py", "content": "print(123)"}}\n</tool_call>',
    'Running tests.\n<tool_call>\n{"name": "execute_python", "arguments": {"code": "import pytest; pytest.main([\' -q\'])"}}\n</tool_call>',
    '{"name": "read_file", "arguments": {"path": "README.md"}}',
]


def main(iterations: int = 10000) -> None:
    print(f"C++17 engine loaded: {cpp_available()} | Iterations: {iterations * len(SAMPLES)}")

    t0 = time.perf_counter()
    for _ in range(iterations):
        for s in SAMPLES:
            parse_tool_calls(s)
    py_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(iterations):
        for s in SAMPLES:
            extract_tool_call_fast(s)
    cpp_s = time.perf_counter() - t1

    total = iterations * len(SAMPLES)
    print(f"Python regex+json : {py_s:.4f}s ({total / py_s:,.0f} calls/sec)")
    print(f"C++17 + ctypes    : {cpp_s:.4f}s ({total / cpp_s:,.0f} calls/sec)")
    print(f"Speedup           : {py_s / max(cpp_s, 1e-9):.2f}x")


if __name__ == "__main__":
    main()
