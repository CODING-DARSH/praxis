"""Unit tests for Praxis-EC: predictive entropy, counterfactual sandbox forking, and rewards."""

from pathlib import Path
import pytest

torch = pytest.importorskip("torch")

from praxis.env.tasks import RLTask
from praxis.training.entropy_grpo import (
    compute_group_advantages,
    compute_token_entropy,
    fork_sandbox,
    score_rollout,
)


def test_compute_token_entropy_peaked_vs_uniform() -> None:
    uniform_logits = torch.zeros(2, 10)
    peaked_logits = torch.tensor([[10.0] + [-10.0] * 9, [10.0] + [-10.0] * 9])
    masked_logits = torch.tensor([[1.0, 1.0, float("-inf"), float("-inf")]])
    assert compute_token_entropy(uniform_logits) > 2.0
    assert compute_token_entropy(peaked_logits) < 1e-3
    assert abs(compute_token_entropy(masked_logits) - 0.6931) < 1e-2


def test_compute_group_advantages() -> None:
    assert compute_group_advantages([0.5, 0.5, 0.5]) is None
    adv = compute_group_advantages([0.0, 0.5, 1.5, 2.0])
    assert adv is not None
    assert abs(sum(adv)) < 1e-5
    assert adv[-1] > adv[0]


def test_fork_sandbox_isolates_state(tmp_path: Path) -> None:
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    (src / "app.py").write_text("x = 1\n", encoding="utf-8")

    fork_sandbox(src, dst)
    (dst / "app.py").write_text("x = 99\n", encoding="utf-8")
    assert "x = 1" in (src / "app.py").read_text(encoding="utf-8")


def test_score_rollout_rewards_and_overflow_penalty(tmp_path: Path) -> None:
    (tmp_path / "out.txt").write_text("ok", encoding="utf-8")
    task = RLTask(
        task_id="t_ok",
        category="test",
        prompt="write out.txt",
        verifier=lambda ws: (ws / "out.txt").is_file(),
    )
    assert score_rollout(tmp_path, task, any_tool_ok=True, fold_calls=1, peak_tokens=1000, overflowed=False, max_context_tokens=1536) == 2.0
    assert score_rollout(tmp_path, task, any_tool_ok=True, fold_calls=1, peak_tokens=1600, overflowed=True, max_context_tokens=1536) == -0.5
