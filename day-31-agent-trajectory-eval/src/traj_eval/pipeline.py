"""End-to-end run: generate, parse, evaluate, write committed results."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import pandas as pd

from traj_eval.config import DATA_RAW, DATA_SAMPLE, FIGURES, N_SESSIONS, RESULTS, SEED
from traj_eval.evaluate import evaluate_sessions
from traj_eval.generate import generate_sessions, write_jsonl, write_sample
from traj_eval.parse import load_jsonl
from traj_eval.plots import plot_confusion, plot_mode_f1, plot_scoring_comparison


def _report(metrics: dict) -> str:
    lines = [
        "# Agent trajectory evaluation report",
        "",
        "All traces are **SYNTHETIC**. Numbers below are produced by `make run`.",
        "",
        f"- Sessions: {metrics['n_sessions']}",
        f"- Mode classification accuracy: {metrics['mode_accuracy']:.1%}",
        f"- Naive success rate (final answer match): {metrics['naive_success_rate']:.1%} ({metrics['naive_success_count']}/{metrics['n_sessions']})",
        f"- Trajectory-aware success rate: {metrics['trajectory_success_rate']:.1%} ({metrics['trajectory_success_count']}/{metrics['n_sessions']})",
        f"- Over-credited sessions (naive success, trajectory fail): {metrics['over_credited_count']} ({metrics['over_credited_rate']:.1%})",
        "",
        "## Detector quality",
        "",
        "| Mode | Support | Precision | Recall | F1 |",
        "|---|---|---|---|---|",
    ]
    for mode, row in metrics["per_mode"].items():
        lines.append(f"| {mode} | {row['support']} | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} |")
    lines += ["", "Quarantined malformed rows are counted in `metrics.json` under `parse`.", ""]
    return "\n".join(lines)


def main(root: Path | None = None) -> dict:
    t0 = time.perf_counter()
    raw_dir = DATA_RAW if root is None else root / "data" / "raw"
    sample_dir = DATA_SAMPLE if root is None else root / "data" / "sample"
    results = RESULTS if root is None else root / "results"
    figures = FIGURES if root is None else results / "figures"
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    sessions_raw = generate_sessions(N_SESSIONS, SEED)
    raw_path = raw_dir / "traces.jsonl"
    write_jsonl(sessions_raw, raw_path)
    write_sample(sessions_raw, sample_dir)

    parsed, quarantined = load_jsonl(raw_path)
    metrics, rows = evaluate_sessions(parsed)
    metrics["seed"] = SEED
    metrics["python"] = platform.python_version()
    metrics["data"] = {
        "path_used": "synthetic_generator",
        "n_generated": len(sessions_raw),
        "sample_rows": sum(1 for _ in (sample_dir / "traces.jsonl").open(encoding="utf-8")),
    }
    metrics["parse"] = {"n_parsed": len(parsed), "n_quarantined": len(quarantined)}
    metrics["runtime"] = {"seconds": round(time.perf_counter() - t0, 3)}

    (results / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(results / "session_scores.csv", index=False)
    (results / "report.md").write_text(_report(metrics), encoding="utf-8")
    if quarantined:
        (results / "quarantine.json").write_text(json.dumps(quarantined, indent=2) + "\n", encoding="utf-8")

    plot_mode_f1(metrics["per_mode"], figures / "mode_f1.png")
    plot_scoring_comparison(metrics, figures / "scoring_comparison.png")
    plot_confusion(metrics["confusion"], figures / "mode_confusion.png")
    return metrics
