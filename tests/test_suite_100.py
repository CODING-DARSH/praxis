"""Unit tests for Praxis-100 stratified benchmark suite."""

from pathlib import Path
from praxis.env.suite_100 import get_praxis_100_tasks
from praxis.env.tasks import get_long_horizon_train_tasks, get_rl_tasks


def test_praxis_100_counts_and_disjoint_from_training() -> None:
    tasks = get_praxis_100_tasks()
    assert len(tasks) == 100
    assert sum(1 for t in tasks if t.tier == "easy") == 25
    assert sum(1 for t in tasks if t.tier == "medium") == 50
    assert sum(1 for t in tasks if t.tier == "hard") == 25

    eval_ids = {t.task_id for t in tasks}
    assert len(eval_ids) == 100
    train_ids = {t.task_id for t in get_rl_tasks() + get_long_horizon_train_tasks()}
    assert eval_ids.isdisjoint(train_ids)


def test_praxis_100_setup_and_untouched_fails(tmp_path: Path) -> None:
    tasks = get_praxis_100_tasks()
    # Check one from each tier + category
    for idx in (0, 1, 25, 26, 27, 28, 75, 76, 77):
        t = tasks[idx]
        ws = tmp_path / t.task_id
        ws.mkdir(parents=True, exist_ok=True)
        t.setup(ws)
        assert t.verifier(ws) is False
