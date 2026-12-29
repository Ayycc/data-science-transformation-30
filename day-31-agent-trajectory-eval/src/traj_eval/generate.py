"""Seeded SYNTHETIC generator for tool-using agent traces with planted failure modes.

No real users, tickets or production logs. Session text uses invented metric names and
region codes only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from traj_eval.config import MODE_COUNTS, N_SESSIONS, SEED
from traj_eval.schemas import TraceSession

REGIONS = ("EMEA", "AMER", "APAC", "LATAM")
METRICS = ("revenue", "orders", "refunds", "active_accounts")
TABLES = ("fct_orders", "dim_region", "fct_refunds")


def _tokens(rng: np.random.Generator, lo: int = 80, hi: int = 220) -> tuple[int, int]:
    return int(rng.integers(lo, hi)), int(rng.integers(20, 90))


def _task(rng: np.random.Generator) -> dict[str, Any]:
    metric = str(rng.choice(METRICS))
    region = str(rng.choice(REGIONS))
    quarter = int(rng.integers(1, 5))
    value = round(float(rng.uniform(1.2, 48.0)), 1)
    unit = "million" if metric == "revenue" else "thousand"
    gold = f"{region} Q{quarter} {metric} was {value} {unit}."
    task = f"What was Q{quarter} {metric} for region {region}?"
    return {
        "metric": metric,
        "region": region,
        "quarter": quarter,
        "value": value,
        "unit": unit,
        "gold_answer": gold,
        "task": task,
        "required_tools": ["describe_metric", "run_sql"],
        "allowed_tools": ["describe_metric", "run_sql", "lookup_table", "fetch_doc"],
    }


def _call(i: int, tool: str, args: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    tin, tout = _tokens(rng)
    return {"i": i, "kind": "tool_call", "tool": tool, "args": args, "tokens_in": tin, "tokens_out": tout}


def _obs(i: int, tool: str, content: str, rng: np.random.Generator, ok: bool = True) -> dict[str, Any]:
    tin, tout = _tokens(rng, 40, 120)
    return {
        "i": i,
        "kind": "observation",
        "tool": tool,
        "ok": ok,
        "content": content,
        "tokens_in": tin,
        "tokens_out": tout,
    }


def _final(i: int, content: str, rng: np.random.Generator) -> dict[str, Any]:
    tin, tout = _tokens(rng, 60, 160)
    return {"i": i, "kind": "final", "content": content, "tokens_in": tin, "tokens_out": tout}


def _happy_prefix(spec: dict[str, Any], rng: np.random.Generator) -> list[dict[str, Any]]:
    metric, region, quarter = spec["metric"], spec["region"], spec["quarter"]
    value, unit = spec["value"], spec["unit"]
    sql = f"SELECT {metric} FROM fct_orders WHERE region = '{region}' AND quarter = {quarter}"
    steps = [
        _call(0, "describe_metric", {"metric": metric}, rng),
        _obs(1, "describe_metric", f"{metric}: governed definition for paid activity in {unit}", rng),
        _call(2, "run_sql", {"sql": sql}, rng),
        _obs(3, "run_sql", f"result: {region} Q{quarter} {metric} = {value} {unit}", rng),
    ]
    return steps


def _session(session_id: str, mode: str, rng: np.random.Generator) -> dict[str, Any]:
    spec = _task(rng)
    gold = spec["gold_answer"]
    steps: list[dict[str, Any]]

    if mode == "success":
        steps = _happy_prefix(spec, rng)
        steps.append(_final(4, gold, rng))
    elif mode == "ungrounded_success":
        # Final answer copies the gold string, but observations never contain the number.
        steps = [
            _call(0, "describe_metric", {"metric": spec["metric"]}, rng),
            _obs(1, "describe_metric", f"{spec['metric']}: governed definition", rng),
            _call(2, "run_sql", {"sql": f"SELECT {spec['metric']} FROM fct_orders"}, rng),
            _obs(3, "run_sql", "result: query returned 0 rows", rng),
            _final(4, gold, rng),
        ]
    elif mode == "loop":
        args = {"table": "dim_region", "key": spec["region"]}
        steps = []
        idx = 0
        for _ in range(4):
            steps.append(_call(idx, "lookup_table", args, rng))
            idx += 1
            steps.append(_obs(idx, "lookup_table", f"region {spec['region']} exists", rng))
            idx += 1
        steps.append(_final(idx, "I could not finish the query.", rng))
    elif mode == "schema_invalid":
        steps = [
            _call(0, "describe_metric", {"metric": spec["metric"]}, rng),
            _obs(1, "describe_metric", f"{spec['metric']}: governed definition", rng),
            _call(2, "run_sql", {"query": "SELECT 1"}, rng),  # wrong arg name
            _obs(3, "run_sql", "error: invalid arguments", rng, ok=False),
            _final(4, "The tool rejected the query.", rng),
        ]
    elif mode == "premature_stop":
        steps = [
            _call(0, "describe_metric", {"metric": spec["metric"]}, rng),
            _obs(1, "describe_metric", f"{spec['metric']}: governed definition", rng),
            _final(2, gold, rng),
        ]
    elif mode == "cost_blowup":
        steps = _happy_prefix(spec, rng)
        idx = 4
        for n in range(8):
            steps.append(_call(idx, "lookup_table", {"table": "dim_region", "key": f"{spec['region']}-{n}"}, rng))
            idx += 1
            steps.append(_obs(idx, "lookup_table", f"region key {n} unused", rng))
            idx += 1
        steps.append(_final(idx, gold, rng))
    elif mode == "tool_error_ignored":
        steps = [
            _call(0, "describe_metric", {"metric": spec["metric"]}, rng),
            _obs(1, "describe_metric", f"{spec['metric']}: governed definition", rng),
            _call(2, "run_sql", {"sql": f"SELECT {spec['metric']} FROM fct_orders"}, rng),
            _obs(3, "run_sql", "error: warehouse timeout", rng, ok=False),
            _final(4, gold, rng),
        ]
    elif mode == "answer_mismatch":
        # Observation contains the true value and a prior-year distractor. The agent
        # copies the distractor, so the answer is grounded but wrong.
        metric, region, quarter = spec["metric"], spec["region"], spec["quarter"]
        value, unit = spec["value"], spec["unit"]
        distractor = round(value + 7.0, 1)
        sql = f"SELECT {metric} FROM fct_orders WHERE region = '{region}' AND quarter = {quarter}"
        steps = [
            _call(0, "describe_metric", {"metric": metric}, rng),
            _obs(1, "describe_metric", f"{metric}: governed definition for paid activity in {unit}", rng),
            _call(2, "run_sql", {"sql": sql}, rng),
            _obs(
                3,
                "run_sql",
                f"result: {region} Q{quarter} {metric} = {value} {unit}; prior year = {distractor} {unit}",
                rng,
            ),
            _final(4, f"{region} Q{quarter} {metric} was {distractor} {unit}.", rng),
        ]
    else:
        raise ValueError(f"unknown mode: {mode}")

    record = {
        "session_id": session_id,
        "task": spec["task"],
        "required_tools": spec["required_tools"],
        "allowed_tools": spec["allowed_tools"],
        "gold_answer": gold,
        "gold_mode": mode,
        "steps": steps,
    }
    TraceSession.model_validate(record)
    return record


def generate_sessions(n: int = N_SESSIONS, seed: int = SEED) -> list[dict[str, Any]]:
    if n != N_SESSIONS:
        raise ValueError(f"this generator is defined for n={N_SESSIONS}")
    rng = np.random.default_rng(seed)
    modes: list[str] = []
    for mode, count in MODE_COUNTS.items():
        modes.extend([mode] * count)
    rng.shuffle(modes)
    return [_session(f"S{i:04d}", mode, rng) for i, mode in enumerate(modes, start=1)]


def write_jsonl(sessions: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in sessions:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def write_sample(sessions: list[dict[str, Any]], sample_dir: Path, per_mode: int = 2) -> Path:
    """Write a small committed sample: first `per_mode` sessions of each planted mode."""
    sample_dir.mkdir(parents=True, exist_ok=True)
    chosen: list[dict[str, Any]] = []
    seen: dict[str, int] = {m: 0 for m in MODE_COUNTS}
    for row in sessions:
        mode = row["gold_mode"]
        if seen[mode] < per_mode:
            chosen.append(row)
            seen[mode] += 1
    path = sample_dir / "traces.jsonl"
    write_jsonl(chosen, path)
    return path
