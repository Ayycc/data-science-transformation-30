from __future__ import annotations

from traj_eval.generate import write_jsonl
from traj_eval.parse import load_jsonl


def test_malformed_rows_are_quarantined(tmp_path, raw_sessions):
    path = tmp_path / "traces.jsonl"
    write_jsonl(raw_sessions[:2], path)
    with path.open("a", encoding="utf-8") as fh:
        fh.write("{not json\n")
        fh.write('{"session_id": "bad"}\n')
    sessions, quarantined = load_jsonl(path)
    assert len(sessions) == 2
    assert len(quarantined) == 2


def test_committed_sample_parses():
    from pathlib import Path

    sample = Path(__file__).resolve().parents[1] / "data" / "sample" / "traces.jsonl"
    sessions, quarantined = load_jsonl(sample)
    assert quarantined == []
    assert len(sessions) == 16
