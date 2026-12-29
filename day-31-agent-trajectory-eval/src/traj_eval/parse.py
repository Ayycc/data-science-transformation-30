"""Load and validate JSONL agent traces. Malformed rows are quarantined, never silently dropped."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from traj_eval.schemas import TraceSession


def load_jsonl(path: Path) -> tuple[list[TraceSession], list[dict[str, Any]]]:
    sessions: list[TraceSession] = []
    quarantined: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                payload = json.loads(raw)
                sessions.append(TraceSession.model_validate(payload))
            except (json.JSONDecodeError, ValidationError) as exc:
                quarantined.append({"line": line_no, "error": str(exc), "raw": raw[:500]})
    return sessions, quarantined


def tool_calls(session: TraceSession) -> list:
    return [step for step in session.steps if step.kind == "tool_call"]


def observations(session: TraceSession) -> list:
    return [step for step in session.steps if step.kind == "observation"]


def final_step(session: TraceSession):
    finals = [step for step in session.steps if step.kind == "final"]
    return finals[-1] if finals else None
