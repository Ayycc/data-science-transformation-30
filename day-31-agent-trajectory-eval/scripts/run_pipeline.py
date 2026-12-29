"""make run entry point."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from traj_eval.pipeline import main  # noqa: E402

if __name__ == "__main__":
    metrics = main()
    print(
        json.dumps(
            {
                "mode_accuracy": metrics["mode_accuracy"],
                "naive_success_rate": metrics["naive_success_rate"],
                "trajectory_success_rate": metrics["trajectory_success_rate"],
                "over_credited_count": metrics["over_credited_count"],
                "runtime_s": metrics["runtime"]["seconds"],
            },
            indent=1,
        )
    )
