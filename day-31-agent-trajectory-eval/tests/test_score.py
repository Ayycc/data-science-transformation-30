from __future__ import annotations

from traj_eval.evaluate import evaluate_sessions
from traj_eval.score import naive_success, trajectory_success


def test_naive_scoring_credits_ungrounded_gold_answers(sessions):
    ungrounded = [s for s in sessions if s.gold_mode == "ungrounded_success"]
    assert ungrounded
    assert all(naive_success(s) for s in ungrounded)
    assert all(not trajectory_success(s) for s in ungrounded)


def test_trajectory_scoring_accepts_only_clean_success(sessions):
    for session in sessions:
        assert trajectory_success(session) is (session.gold_mode == "success")


def test_evaluate_reports_over_credit_and_perfect_mode_accuracy(sessions):
    metrics, rows = evaluate_sessions(sessions)
    assert len(rows) == len(sessions)
    assert metrics["mode_accuracy"] == 1.0
    assert metrics["over_credited_count"] > 0
    assert metrics["naive_success_rate"] > metrics["trajectory_success_rate"]
    for mode, row in metrics["per_mode"].items():
        assert row["f1"] == 1.0, mode
