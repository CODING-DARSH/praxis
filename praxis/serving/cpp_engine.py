"""Python ctypes wrapper for the C++17 Praxis runtime engine (with pure-Python fallback)."""

import ctypes
import json
from pathlib import Path
from typing import Any

from praxis.env.registry import parse_tool_calls as _py_parse_tool_calls

_CPP_DIR = Path(__file__).resolve().parents[2] / "praxis_cpp"
_LIB_NAMES = ("praxis_engine.dll", "libpraxis_engine.so", "libpraxis_engine.dylib")


def _load_cpp_lib() -> ctypes.CDLL | None:
    for name in _LIB_NAMES:
        cand = _CPP_DIR / name
        if cand.is_file():
            try:
                lib = ctypes.CDLL(str(cand))
            except OSError:
                continue
            lib.praxis_extract_tool_call.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
            lib.praxis_extract_tool_call.restype = ctypes.c_int
            lib.praxis_estimate_turn_tokens.argtypes = [ctypes.c_char_p, ctypes.c_int]
            lib.praxis_estimate_turn_tokens.restype = ctypes.c_int
            lib.praxis_validate_tool_json.argtypes = [ctypes.c_char_p]
            lib.praxis_validate_tool_json.restype = ctypes.c_int
            return lib
    return None


_LIB = _load_cpp_lib()


def cpp_available() -> bool:
    return _LIB is not None


def extract_tool_call_fast(text: str) -> dict[str, Any] | None:
    """Extract first tool call using C++17 engine when compiled, else Python fallback."""
    if _LIB is None:
        calls = _py_parse_tool_calls(text)
        return calls[0] if calls else None

    raw = text.encode("utf-8", errors="replace")
    cap = max(4096, len(raw) + 1)
    buf = ctypes.create_string_buffer(cap)
    n = _LIB.praxis_extract_tool_call(raw, buf, cap)
    if n <= 0:
        return None
    try:
        payload = json.loads(buf.value.decode("utf-8"))
        return payload if isinstance(payload, dict) and "name" in payload else None
    except json.JSONDecodeError:
        return None


def estimate_turn_tokens_fast(content: str) -> int:
    if _LIB is None:
        return max(1, len(content) // 4) + 6
    raw = content.encode("utf-8", errors="replace")
    return int(_LIB.praxis_estimate_turn_tokens(raw, len(raw)))
