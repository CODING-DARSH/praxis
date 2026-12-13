"""Starter deterministic tools scoped to a sandboxed workspace directory."""

import subprocess
import sys
from pathlib import Path
from pydantic import BaseModel, Field

from praxis.env.registry import ToolRegistry


class ExecutePythonArgs(BaseModel):
    code: str = Field(..., description="Python code to execute in the sandbox.")


class ReadFileArgs(BaseModel):
    path: str = Field(..., description="Relative path to read inside workspace.")


class WriteFileArgs(BaseModel):
    path: str = Field(..., description="Relative path to write inside workspace.")
    content: str = Field(..., description="Text content to write.")


class ListFilesArgs(BaseModel):
    subdir: str = Field(default=".", description="Relative directory to list.")


class FoldContextArgs(BaseModel):
    summary: str = Field(..., description="Compact summary of key findings, file paths, and next step.")
    keep_last_turns: int = Field(default=1, ge=0, le=3, description="Recent turns to keep verbatim.")


def _safe_resolve(workspace: Path, rel_path: str) -> Path:
    target = (workspace / rel_path).resolve()
    root = workspace.resolve()
    if root != target and root not in target.parents:
        raise ValueError(f"Path escapes sandbox workspace: {rel_path}")
    return target


def build_default_registry(workspace: Path) -> ToolRegistry:
    """Create a ToolRegistry bound to an isolated workspace directory."""
    workspace.mkdir(parents=True, exist_ok=True)
    registry = ToolRegistry()

    def execute_python(code: str) -> str:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=10,
        )
        out = proc.stdout.strip()
        err = proc.stderr.strip()
        if proc.returncode != 0:
            return f"Exit {proc.returncode}\nSTDERR:\n{err}\nSTDOUT:\n{out}".strip()
        return out or "(no output)"

    def read_file(path: str) -> str:
        target = _safe_resolve(workspace, path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        return target.read_text(encoding="utf-8")

    def write_file(path: str, content: str) -> str:
        target = _safe_resolve(workspace, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {path}"

    def list_files(subdir: str = ".") -> str:
        target = _safe_resolve(workspace, subdir)
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {subdir}")
        items = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
        return "\n".join(items) if items else "(empty)"

    def fold_context(summary: str, keep_last_turns: int = 1) -> str:
        return f"Context folded ({len(summary)} chars, keep_last_turns={keep_last_turns})."

    registry.register("execute_python", "Run Python code in the workspace.", ExecutePythonArgs, execute_python)
    registry.register("read_file", "Read a UTF-8 file in the workspace.", ReadFileArgs, read_file)
    registry.register("write_file", "Write a UTF-8 file in the workspace.", WriteFileArgs, write_file)
    registry.register("list_files", "List files in a workspace directory.", ListFilesArgs, list_files)
    registry.register("fold_context", "Compress older tool outputs into a compact memory summary.", FoldContextArgs, fold_context)
    return registry
