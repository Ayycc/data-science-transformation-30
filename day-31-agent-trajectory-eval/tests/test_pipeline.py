from __future__ import annotations

import json
from pathlib import Path

from traj_eval.pipeline import main


def test_pipeline_writes_metrics_figures_and_sample():
    # Run against the real project tree; make run is the contract.
    metrics = main()
    root = Path(__file__).resolve().parents[1]
    saved = json.loads((root / "results" / "metrics.json").read_text(encoding="utf-8"))
    assert saved["n_sessions"] == 400
    assert saved["data"]["path_used"] == "synthetic_generator"
    assert saved["parse"]["n_quarantined"] == 0
    assert (root / "results" / "figures" / "mode_f1.png").exists()
    assert (root / "results" / "session_scores.csv").exists()
    assert (root / "data" / "sample" / "traces.jsonl").exists()
    assert metrics["mode_accuracy"] == 1.0
