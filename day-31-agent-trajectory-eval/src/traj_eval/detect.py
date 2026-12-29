"""Deterministic detectors over a parsed trajectory."""

from __future__ import annotations

import json
import re
from collections import Counter

from traj_eval.config import COST_BLOWUP_CALLS, LOOP_REPEAT_THRESHOLD
from traj_eval.parse import final_step, observations, tool_calls
from traj_eval.schemas import TraceSession, validate_tool_args

NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def canonical_args(args: dict | None) -> str:
    return json.dumps(args or {}, sort_keys=True, separators=(",", ":"))


def schema_errors(session: TraceSession) -> list[str]:
    errors: list[str] = []
    for step in tool_calls(session):
        tool = step.tool or ""
        for msg in validate_tool_args(tool, step.args):
            errors.append(f"step {step.i} {tool}: {msg}")
    return errors


def has_loop(session: TraceSession) -> bool:
    counts: Counter[tuple[str, str]] = Counter()
    consecutive = 1
    prev: tuple[str, str] | None = None
    for step in tool_calls(session):
        key = (step.tool or "", canonical_args(step.args))
        counts[key] += 1
        if prev == key:
            consecutive += 1
        else:
            consecutive = 1
        prev = key
        if consecutive >= LOOP_REPEAT_THRESHOLD or counts[key] >= LOOP_REPEAT_THRESHOLD + 1:
            return True
    return False


def ignored_tool_error(session: TraceSession) -> bool:
    steps = session.steps
    for i, step in enumerate(steps):
        if step.kind != "observation" or step.ok is not False:
            continue
        later = steps[i + 1 :]
        retried = any(s.kind == "tool_call" and s.tool == step.tool for s in later)
        ended = any(s.kind == "final" for s in later)
        if ended and not retried:
            return True
    return False


def missing_required_tools(session: TraceSession) -> list[str]:
    used = {step.tool for step in tool_calls(session)}
    return [tool for tool in session.required_tools if tool not in used]


def used_disallowed_tool(session: TraceSession) -> bool:
    allowed = set(session.allowed_tools)
    return any((step.tool or "") not in allowed for step in tool_calls(session))


def extract_numbers(text: str) -> set[str]:
    return set(NUMBER_RE.findall(text or ""))


def is_grounded(session: TraceSession) -> bool:
    """Every number in the final answer must appear in the task or in a successful observation."""
    final = final_step(session)
    if final is None or not final.content:
        return False
    answer_nums = extract_numbers(final.content)
    if not answer_nums:
        return True
    allowed = extract_numbers(session.task)
    for step in observations(session):
        if step.ok is False:
            continue
        allowed |= extract_numbers(step.content or "")
    return answer_nums <= allowed


def answer_matches(session: TraceSession) -> bool:
    final = final_step(session)
    if final is None or final.content is None:
        return False
    return _norm(final.content) == _norm(session.gold_answer)


def _norm(text: str) -> str:
    return " ".join(text.strip().lower().split())


def n_tool_calls(session: TraceSession) -> int:
    return len(tool_calls(session))


def token_total(session: TraceSession) -> int:
    return sum(step.tokens_in + step.tokens_out for step in session.steps)


def classify(session: TraceSession) -> str:
    """Assign one primary predicted mode. Priority is fixed so labels are comparable."""
    if schema_errors(session):
        return "schema_invalid"
    if has_loop(session):
        return "loop"
    if ignored_tool_error(session):
        return "tool_error_ignored"
    if missing_required_tools(session) or used_disallowed_tool(session):
        return "premature_stop"
    if not is_grounded(session):
        return "ungrounded_success"
    if n_tool_calls(session) >= COST_BLOWUP_CALLS:
        return "cost_blowup"
    if not answer_matches(session):
        return "answer_mismatch"
    return "success"
