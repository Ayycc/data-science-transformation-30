from __future__ import annotations

from traj_eval.detect import classify, has_loop, is_grounded, schema_errors
from traj_eval.schemas import TraceSession, validate_tool_args


def _by_mode(sessions, mode: str) -> TraceSession:
    return next(s for s in sessions if s.gold_mode == mode)


def test_unknown_tool_and_write_sql_are_schema_errors():
    assert validate_tool_args("drop_table", {"table": "x"})
    assert validate_tool_args("run_sql", {"sql": "DELETE FROM fct_orders"})
    assert validate_tool_args("run_sql", {"sql": "SELECT 1"}) == []


def test_schema_invalid_session_is_detected(sessions):
    session = _by_mode(sessions, "schema_invalid")
    assert schema_errors(session)
    assert classify(session) == "schema_invalid"


def test_loop_session_repeats_the_same_call(sessions):
    session = _by_mode(sessions, "loop")
    assert has_loop(session)
    assert classify(session) == "loop"


def test_ungrounded_success_copies_gold_but_observations_lack_the_number(sessions):
    session = _by_mode(sessions, "ungrounded_success")
    assert session.steps[-1].content == session.gold_answer
    assert not is_grounded(session)
    assert classify(session) == "ungrounded_success"


def test_clean_success_is_grounded_and_classified_success(sessions):
    session = _by_mode(sessions, "success")
    assert is_grounded(session)
    assert classify(session) == "success"


def test_classifier_recovers_every_planted_mode(sessions):
    misses = [(s.session_id, s.gold_mode, classify(s)) for s in sessions if classify(s) != s.gold_mode]
    assert misses == []
