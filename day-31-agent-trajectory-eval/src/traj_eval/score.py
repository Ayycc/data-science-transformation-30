"""Naive outcome-only scoring versus trajectory-aware scoring."""

from __future__ import annotations

from traj_eval.config import TOKEN_PRICE_PER_1K
from traj_eval.detect import answer_matches, classify, n_tool_calls, token_total
from traj_eval.schemas import TraceSession


def naive_success(session: TraceSession) -> bool:
    """Outcome-only: the final answer matches gold, ignoring how it was produced."""
    return answer_matches(session)


def trajectory_success(session: TraceSession) -> bool:
    """A session succeeds only if the trajectory is classified as a clean success."""
    return classify(session) == "success"


def session_cost(session: TraceSession) -> float:
    return token_total(session) / 1000.0 * TOKEN_PRICE_PER_1K


def score_session(session: TraceSession) -> dict:
    predicted = classify(session)
    naive = naive_success(session)
    traj = trajectory_success(session)
    return {
        "session_id": session.session_id,
        "gold_mode": session.gold_mode,
        "predicted_mode": predicted,
        "mode_correct": predicted == session.gold_mode,
        "naive_success": naive,
        "trajectory_success": traj,
        "over_credited": naive and not traj,
        "n_tool_calls": n_tool_calls(session),
        "tokens": token_total(session),
        "cost": round(session_cost(session), 6),
    }
