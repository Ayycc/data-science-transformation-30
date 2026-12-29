"""Figures written by make run. Matplotlib only, no display."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from traj_eval.config import FAILURE_MODES


def plot_mode_f1(per_mode: dict, path: Path) -> None:
    labels = list(FAILURE_MODES)
    values = [per_mode[m]["f1"] for m in labels]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(labels, values, color="#3b6ea5")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1")
    ax.set_title("Detector F1 by planted failure mode (SYNTHETIC traces)")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_scoring_comparison(metrics: dict, path: Path) -> None:
    labels = ["Naive\n(answer match)", "Trajectory-aware"]
    values = [metrics["naive_success_rate"], metrics["trajectory_success_rate"]]
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.bar(labels, values, color=["#b85c38", "#2f7d4a"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Success rate")
    ax.set_title("Outcome-only scoring over-credits failed trajectories")
    for i, v in enumerate(values):
        ax.text(i, v + 0.02, f"{v:.1%}", ha="center")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion(confusion: dict, path: Path) -> None:
    labels = list(FAILURE_MODES)
    mat = np.array([[confusion[g][p] for p in labels] for g in labels], dtype=float)
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted mode")
    ax.set_ylabel("Planted mode")
    ax.set_title("Mode confusion on SYNTHETIC traces")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, int(mat[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
