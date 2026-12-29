"""Aggregate detector quality and the naive vs trajectory-aware comparison."""

from __future__ import annotations

from collections import Counter, defaultdict

from traj_eval.config import FAILURE_MODES
from traj_eval.schemas import TraceSession
from traj_eval.score import score_session


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}


def evaluate_sessions(sessions: list[TraceSession]) -> tuple[dict, list[dict]]:
    rows = [score_session(s) for s in sessions]
    n = len(rows)
    gold_counts = Counter(r["gold_mode"] for r in rows)
    pred_counts = Counter(r["predicted_mode"] for r in rows)

    per_mode = {}
    for mode in FAILURE_MODES:
        tp = sum(1 for r in rows if r["gold_mode"] == mode and r["predicted_mode"] == mode)
        fp = sum(1 for r in rows if r["gold_mode"] != mode and r["predicted_mode"] == mode)
        fn = sum(1 for r in rows if r["gold_mode"] == mode and r["predicted_mode"] != mode)
        per_mode[mode] = _prf(tp, fp, fn)
        per_mode[mode]["support"] = gold_counts[mode]

    confusion: dict[str, dict[str, int]] = {g: {p: 0 for p in FAILURE_MODES} for g in FAILURE_MODES}
    for r in rows:
        confusion[r["gold_mode"]][r["predicted_mode"]] += 1

    naive_n = sum(1 for r in rows if r["naive_success"])
    traj_n = sum(1 for r in rows if r["trajectory_success"])
    over_n = sum(1 for r in rows if r["over_credited"])
    mode_acc = sum(1 for r in rows if r["mode_correct"]) / n if n else 0.0

    by_mode_cost: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_mode_cost[r["gold_mode"]].append(r["cost"])

    metrics = {
        "n_sessions": n,
        "mode_accuracy": round(mode_acc, 4),
        "naive_success_rate": round(naive_n / n, 4) if n else 0.0,
        "trajectory_success_rate": round(traj_n / n, 4) if n else 0.0,
        "naive_success_count": naive_n,
        "trajectory_success_count": traj_n,
        "over_credited_count": over_n,
        "over_credited_rate": round(over_n / n, 4) if n else 0.0,
        "gold_mode_counts": dict(gold_counts),
        "predicted_mode_counts": dict(pred_counts),
        "per_mode": per_mode,
        "confusion": confusion,
        "mean_cost_by_gold_mode": {m: round(sum(v) / len(v), 6) for m, v in by_mode_cost.items()},
        "mean_tool_calls": round(sum(r["n_tool_calls"] for r in rows) / n, 3) if n else 0.0,
    }
    return metrics, rows
