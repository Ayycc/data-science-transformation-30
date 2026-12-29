from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from traj_eval.config import N_SESSIONS, SEED  # noqa: E402
from traj_eval.generate import generate_sessions  # noqa: E402
from traj_eval.schemas import TraceSession  # noqa: E402


@pytest.fixture(scope="session")
def raw_sessions():
    return generate_sessions(N_SESSIONS, SEED)


@pytest.fixture(scope="session")
def sessions(raw_sessions):
    return [TraceSession.model_validate(row) for row in raw_sessions]
