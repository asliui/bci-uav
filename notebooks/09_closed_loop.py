"""Closed-loop 2D replay. Does not fit or retune a classifier.

Session E is used only as a pool of stored left-versus-right predictions.
The frozen model is FBCSP + linear SVM (the session-T choice for this task).
CSP+LDA was the frozen 4-class model and is not refit here.

    python notebooks/09_closed_loop.py
    python notebooks/09_closed_loop.py --show
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, RANDOM_SEED, RESULTS_DIR, ensure_dirs
from src.protocol import FBCSP_BAND_LABEL
from src.sim2d import BASE, RADIUS_M, WAYPOINTS, fly, optimal_length_m, show_mission

N_REPS = 100
LABEL_OF = {"yaw_left": 1, "yaw_right": 2}
COMMAND_OF = {1: "yaw_left", 2: "yaw_right"}


def rank_subjects() -> dict[str, int]:
    """Best, median and worst by frozen left-versus-right session-T accuracy."""
    table = pd.read_csv(RESULTS_DIR / "ablation_T_cv.csv")
    part = table[
        (table["task"] == "left_right")
        & (table["pipeline"] == "fbcsp_svm")
        & (table["bands"] == FBCSP_BAND_LABEL)
        & np.isclose(table["tmin"], 2.5)
        & np.isclose(table["tmax"], 5.5)
        & (table["n_components"] == 6)
        & (table["csp_reg"] == "empirical")
    ].sort_values(["mean_accuracy", "subject"], ascending=[False, True])
    if len(part) != 9:
        raise RuntimeError(f"expected 9 T-accuracy rows, found {len(part)}")
    ordered = [int(subject) for subject in part["subject"]]
    choice = {"best": ordered[0], "median": ordered[4], "worst": ordered[-1]}
    print("Subjects ranked by session-T CV accuracy of the frozen left-versus-right model:")
    for _, row in part.iterrows():
        print(f"  subject {int(row['subject'])}: T accuracy={row['mean_accuracy']:.4f}")
    print(f"  selected {choice}")
    return choice


def trial_pools(subject: int) -> dict[int, np.ndarray]:
    """Stored session-E predictions for one subject, split by the true class."""
    frame = pd.read_csv(RESULTS_DIR / "e_predictions.csv")
    part = frame[(frame["task"] == "left_right") & (frame["subject"] == subject)]
    pools = {}
    for label in (1, 2):
        rows = part[part["y_true"] == label]
        if len(rows) != 72:
            raise RuntimeError(f"subject {subject} class {label}: {len(rows)} stored trials")
        pools[label] = rows[["y_pred", "confidence", "threshold"]].to_numpy(dtype=float)
    return pools


def decode_perfect(intended: str, _rng=None, _pool=None, _threshold=False) -> str:
    return intended


def decode_random(intended: str, rng, _pool=None, _threshold=False) -> str:
    """Each requested turn is correct with probability 1/2."""
    if intended == "keep":
        return "keep"
    if rng.rand() < 0.5:
        return intended
    return "yaw_right" if intended == "yaw_left" else "yaw_left"


def decode_stored(intended: str, rng, pool, use_threshold: bool) -> str:
    """Draw one stored E trial of the intended class and use its prediction."""
    if intended == "keep":
        return "keep"
    rows = pool[LABEL_OF[intended]]
    picked = rows[int(rng.randint(0, len(rows)))]
    predicted, confidence, threshold = picked
    if use_threshold and confidence < threshold:
        return "keep"
    return COMMAND_OF[int(predicted)]


def run_decoder(name: str, subject, decode, use_threshold: bool) -> list[dict]:
    rows = []
    example = None
    for rep in range(N_REPS):
        rng = np.random.RandomState(RANDOM_SEED + 1000 * (0 if subject == "" else int(subject)) + rep)
        flight = fly(lambda intended, rng=rng: decode(intended, rng))
        if rep == 0:
            example = flight
        rows.append(
            {
                "decoder": name,
                "subject": subject,
                "use_threshold": int(use_threshold),
                "repetition": rep,
                "completed": flight["completed"],
                "mission_time_s": flight["mission_time_s"],
                "n_commands": flight["n_commands"],
                "wrong_turns": flight["wrong_turns"],
                "rejected_turns": flight["rejected_turns"],
                "path_length_m": flight["path_length_m"],
                "optimal_length_m": flight["optimal_length_m"],
                "path_over_optimal": flight["path_over_optimal"],
            }
        )
    return rows, example


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["decoder", "subject", "use_threshold"]
    for labels, part in runs.groupby(keys, dropna=False):
        done = part[part["completed"] == 1]
        decoder, subject, flag = labels
        rows.append(
            {
                "decoder": decoder,
                "subject": subject,
                "use_threshold": int(flag),
                "n_reps": len(part),
                "completion_rate": float(part["completed"].mean()),
                "mission_time_s_mean": float(part["mission_time_s"].mean()),
                "mission_time_s_std": float(part["mission_time_s"].std(ddof=1)),
                "completed_time_s_mean": float(done["mission_time_s"].mean()) if len(done) else np.nan,
                "n_commands_mean": float(part["n_commands"].mean()),
                "wrong_turns_mean": float(part["wrong_turns"].mean()),
                "rejected_turns_mean": float(part["rejected_turns"].mean()),
                "path_length_m_mean": float(part["path_length_m"].mean()),
                "optimal_length_m": float(part["optimal_length_m"].iloc[0]),
                "path_over_optimal_mean": float(part["path_over_optimal"].mean()),
            }
        )
    return pd.DataFrame(rows)


def save_figure(examples: list[tuple[str, dict]]) -> None:
    fig, axes = plt.subplots(1, len(examples), figsize=(3.3 * len(examples), 3.8))
    if len(examples) == 1:
        axes = [axes]
    gates = np.vstack([WAYPOINTS, BASE])
    for ax, (name, flight) in zip(axes, examples):
        path = flight["path"]
        ax.plot(path[:, 0], path[:, 1], color="#1f4e79", linewidth=1.1)
        ax.scatter(gates[:, 0], gates[:, 1], c=["#1f4e79", "#1f4e79", "#1f4e79", "black"], s=28, zorder=3)
        ax.scatter([0], [0], c="black", s=18)
        for point, label in zip(gates, ("1", "2", "3", "base")):
            circle = plt.Circle(point, RADIUS_M, fill=False, linewidth=0.6, color="0.4")
            ax.add_patch(circle)
            ax.text(point[0] + 1.5, point[1] + 1.5, label, fontsize=8)
        ax.set_aspect("equal", adjustable="datalim")
        done = "done" if flight["completed"] else "timeout"
        ax.set_title(f"{name}\n{done}, {flight['n_commands']} commands", fontsize=9)
        ax.set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    fig.suptitle(
        f"Repetition 0. Straight-line route is {optimal_length_m():.0f} m. Radius {RADIUS_M:.0f} m."
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "closed_loop_trajectories.png", dpi=200)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    show = "--show" in sys.argv
    print("No classifier is fit. Session E supplies stored predictions only.")
    print(f"Straight-line route length: {optimal_length_m():.1f} m")
    roles = rank_subjects()
    pools = {subject: trial_pools(subject) for subject in roles.values()}

    jobs = [
        ("perfect", "", False, lambda intended, rng: decode_perfect(intended, rng)),
        ("random", "", False, lambda intended, rng: decode_random(intended, rng)),
    ]
    for role, subject in roles.items():
        pool = pools[subject]
        jobs.append(
            (
                role,
                subject,
                False,
                lambda intended, rng, pool=pool: decode_stored(intended, rng, pool, False),
            )
        )
    # Secondary: the same stored predictions, with the session-T threshold.
    for role, subject in roles.items():
        pool = pools[subject]
        jobs.append(
            (
                f"{role}_threshold",
                subject,
                True,
                lambda intended, rng, pool=pool: decode_stored(intended, rng, pool, True),
            )
        )

    run_rows = []
    examples = []
    shown = False
    for name, subject, flag, decode in jobs:
        rows, example = run_decoder(name, subject, decode, flag)
        run_rows.extend(rows)
        if not flag:
            examples.append((name if subject == "" else f"{name} s{subject}", example))
        if show and name == "median" and not shown:
            show_mission(example, f"Subject {subject}, stored predictions", close_when_done=True)
            shown = True
        print(
            f"{name} subject={subject or '-'} threshold={flag} "
            f"completion={np.mean([row['completed'] for row in rows]):.2f} "
            f"commands={np.mean([row['n_commands'] for row in rows]):.1f} "
            f"wrong={np.mean([row['wrong_turns'] for row in rows]):.1f}",
            flush=True,
        )

    runs = pd.DataFrame(run_rows)
    summary = summarize(runs)
    runs.to_csv(RESULTS_DIR / "closed_loop_runs.csv", index=False)
    summary.to_csv(RESULTS_DIR / "closed_loop_summary.csv", index=False)
    save_figure(examples)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
