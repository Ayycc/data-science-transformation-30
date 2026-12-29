"""Write SYNTHETIC traces to data/raw and the committed sample."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traj_eval.config import DATA_RAW, DATA_SAMPLE, N_SESSIONS, SEED  # noqa: E402
from traj_eval.generate import generate_sessions, write_jsonl, write_sample  # noqa: E402

if __name__ == "__main__":
    sessions = generate_sessions(N_SESSIONS, SEED)
    write_jsonl(sessions, DATA_RAW / "traces.jsonl")
    path = write_sample(sessions, DATA_SAMPLE)
    print(f"wrote {len(sessions)} sessions; sample {path}")
