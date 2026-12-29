"""Shared constants. Every random process uses SEED."""

from __future__ import annotations

from pathlib import Path

SEED = 20261229
N_SESSIONS = 400
LOOP_REPEAT_THRESHOLD = 3
COST_BLOWUP_CALLS = 10
TOKEN_PRICE_PER_1K = 0.002  # SYNTHETIC unit price used only for relative cost comparisons

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_SAMPLE = ROOT / "data" / "sample"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

MODE_COUNTS: dict[str, int] = {
    "success": 160,
    "ungrounded_success": 40,
    "loop": 40,
    "schema_invalid": 30,
    "premature_stop": 30,
    "cost_blowup": 30,
    "tool_error_ignored": 30,
    "answer_mismatch": 40,
}

FAILURE_MODES = tuple(MODE_COUNTS)
assert sum(MODE_COUNTS.values()) == N_SESSIONS
