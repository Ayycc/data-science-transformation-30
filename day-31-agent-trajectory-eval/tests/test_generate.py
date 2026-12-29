from __future__ import annotations

from traj_eval.config import MODE_COUNTS, N_SESSIONS, SEED
from traj_eval.generate import generate_sessions, write_sample
from traj_eval.schemas import TraceSession


def test_generator_is_deterministic():
    a = generate_sessions(N_SESSIONS, SEED)
    b = generate_sessions(N_SESSIONS, SEED)
    assert a == b


def test_generator_plants_the_declared_mode_counts(raw_sessions):
    counts = {}
    for row in raw_sessions:
        counts[row["gold_mode"]] = counts.get(row["gold_mode"], 0) + 1
        TraceSession.model_validate(row)
    assert counts == MODE_COUNTS
    assert len(raw_sessions) == N_SESSIONS


def test_sessions_contain_no_email_or_phone_like_personal_data(raw_sessions):
    blob = str(raw_sessions)
    assert "@" not in blob
    assert "555-" not in blob


def test_sample_contains_two_sessions_per_mode(raw_sessions, tmp_path):
    path = write_sample(raw_sessions, tmp_path, per_mode=2)
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2 * len(MODE_COUNTS)


def test_committed_sample_matches_the_generator(raw_sessions, tmp_path):
    from pathlib import Path

    committed = Path(__file__).resolve().parents[1] / "data" / "sample" / "traces.jsonl"
    regenerated = write_sample(raw_sessions, tmp_path, per_mode=2)
    assert committed.read_bytes() == regenerated.read_bytes()
