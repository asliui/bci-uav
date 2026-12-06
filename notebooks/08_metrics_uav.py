"""Step 4.3 metrics and step 4.4 UAV replay.

The classifier is the frozen session-T choice. The rejection threshold is
chosen from session-T out-of-fold scores and then applied once to session E.

    python notebooks/08_metrics_uav.py
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold

from src.config import FIGURES_DIR, RANDOM_SEED, RESULTS_DIR, SUBJECTS, ensure_dirs
from src.mi import _subset_task, make_estimator, prepare_config
from src.protocol import CLASS_NAMES, FBCSP_BAND_LABEL, N_SPLITS
from src.uav import (
    THRESHOLD_RULE,
    WAYPOINT_RADIUS_M,
    WINDOW_LENGTH_S,
    apply_policy,
    choose_threshold,
    cycle_seconds,
    fly_metrics,
    map_command,
    simulate,
)

FROZEN = {
    "4class": {
        "task": "4class",
        "pipeline": "csp_lda",
        "bands": "8-30",
        "tmin": 2.5,
        "tmax": 5.5,
        "n_components": 6,
        "csp_reg": "ledoit_wolf",
    },
    "left_right": {
        "task": "left_right",
        "pipeline": "fbcsp_svm",
        "bands": FBCSP_BAND_LABEL,
        "tmin": 2.5,
        "tmax": 5.5,
        "n_components": 6,
        "csp_reg": "empirical",
    },
}
LABELS = {"4class": [1, 2, 3, 4], "left_right": [1, 2]}
CHANCE = {"4class": 0.25, "left_right": 0.50}
N_CLASSES = {"4class": 4, "left_right": 2}
POLICIES = ("direct", "reject", "majority3")
DPI = 200


def confidence_of(model, x, pipeline: str) -> np.ndarray:
    """LDA max probability, or the absolute SVM decision value."""
    if pipeline == "csp_lda":
        return model.predict_proba(x).max(axis=1)
    return np.atleast_1d(model.decision_function(x)).ravel().astype(float).__abs__()


def oof_scores(x, y, config: dict) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold predictions on session T. The estimator is fit on train folds only."""
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    predicted = np.empty(len(y), dtype=int)
    confidence = np.empty(len(y), dtype=float)
    for train, test in cv.split(np.zeros(len(y)), y):
        model = make_estimator(config["pipeline"], config["n_components"], config["csp_reg"])
        model.fit(x[train], y[train])
        predicted[test] = model.predict(x[test])
        confidence[test] = confidence_of(model, x[test], config["pipeline"])
    return predicted, confidence


def fit_predict(x_train, y_train, x_test, config: dict):
    model = make_estimator(config["pipeline"], config["n_components"], config["csp_reg"])
    model.fit(x_train, y_train)
    model.predict(x_test[:1])
    timed = min(20, len(x_test))
    started = time.perf_counter()
    for index in range(timed):
        model.predict(x_test[index:index + 1])
    processing_s = (time.perf_counter() - started) / timed
    predicted = model.predict(x_test)
    confidence = confidence_of(model, x_test, config["pipeline"])
    return predicted, confidence, processing_s


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm adjusted p-values, family size = len(p_values)."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * float(p_values[index]))
        adjusted[index] = min(1.0, running)
    return adjusted


def wolpaw_bits(n_classes: int, accuracy: float) -> float:
    """Wolpaw bit per trial. At perfect accuracy the error term is zero."""
    accuracy = float(accuracy)
    if accuracy >= 1.0:
        return math.log2(n_classes)
    if accuracy <= 0.0:
        return float("nan")
    return (
        math.log2(n_classes)
        + accuracy * math.log2(accuracy)
        + (1.0 - accuracy) * math.log2((1.0 - accuracy) / (n_classes - 1))
    )


def per_class_recall(y_true, y_pred, labels: list[int]) -> tuple[np.ndarray, np.ndarray]:
    counts = confusion_matrix(y_true, y_pred, labels=labels)
    recall = counts.diagonal() / np.maximum(counts.sum(axis=1), 1)
    return counts, recall


def representative_subjects() -> dict[str, int]:
    """Best, median and worst subject by frozen 4-class session-T kappa."""
    table = pd.read_csv(RESULTS_DIR / "ablation_T_cv.csv")
    config = FROZEN["4class"]
    part = table[
        (table["task"] == config["task"])
        & (table["pipeline"] == config["pipeline"])
        & (table["bands"] == config["bands"])
        & (np.isclose(table["tmin"], config["tmin"]))
        & (np.isclose(table["tmax"], config["tmax"]))
        & (table["n_components"] == config["n_components"])
        & (table["csp_reg"] == config["csp_reg"])
    ].sort_values(["mean_kappa", "subject"], ascending=[False, True])
    if len(part) != 9:
        raise RuntimeError(f"expected 9 T-kappa rows, found {len(part)}")
    ordered = [int(subject) for subject in part["subject"]]
    choice = {"best": ordered[0], "median": ordered[4], "worst": ordered[-1]}
    print("Subjects chosen by 4-class session-T kappa only:", flush=True)
    for _, row in part.iterrows():
        print(f"  subject {int(row['subject'])}: T kappa={row['mean_kappa']:.4f}", flush=True)
    print(f"  selected {choice}", flush=True)
    return choice


def load_task_arrays(subject: int, session: str, config: dict):
    x, y, art, _gap = prepare_config(subject, session, config)
    return _subset_task(x, y, art, config["task"])


def evaluate_subjects() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Fit the frozen model. Thresholds come from T. E is predicted once per fit."""
    metric_rows = []
    prediction_rows = []
    confusion_rows = []
    bundles = {task: {} for task in FROZEN}
    for task, config in FROZEN.items():
        labels = LABELS[task]
        print(f"TASK {task}", flush=True)
        for subject in SUBJECTS:
            print(f"  subject {subject}", flush=True)
            x_t, y_t, art_t = load_task_arrays(subject, "T", config)
            x_e, y_e, art_e = load_task_arrays(subject, "E", config)
            oof_pred, oof_conf = oof_scores(x_t, y_t, config)
            threshold = choose_threshold(y_t, oof_pred, oof_conf)
            accepted = oof_conf >= threshold
            print(
                f"    T threshold={threshold:.4f} "
                f"accept={accepted.mean():.3f} "
                f"accepted_acc={np.mean(oof_pred[accepted] == y_t[accepted]):.3f}",
                flush=True,
            )
            pred, conf, processing_s = fit_predict(x_t, y_t, x_e, config)
            print(
                f"    E acc={float(np.mean(pred == y_e)):.4f} processing_s={processing_s:.4f}",
                flush=True,
            )
            keep = art_t == 0
            if len(np.unique(y_t[keep])) < len(labels):
                raise RuntimeError(f"subject {subject} {task}: secondary training lost a class")
            pred_s, conf_s, _ = fit_predict(x_t[keep], y_t[keep], x_e, config)
            counts, recall = per_class_recall(y_e, pred, labels)
            n_correct = int(np.sum(pred == y_e))
            accuracy = float(accuracy_score(y_e, pred))
            kappa = float(cohen_kappa_score(y_e, pred))
            f1 = float(f1_score(y_e, pred, average="macro", labels=labels))
            sec_acc = float(accuracy_score(y_e, pred_s))
            sec_kappa = float(cohen_kappa_score(y_e, pred_s))
            sec_f1 = float(f1_score(y_e, pred_s, average="macro", labels=labels))
            bits = wolpaw_bits(N_CLASSES[task], accuracy)
            cycle = cycle_seconds(0.0)
            row = {
                "subject": subject,
                "task": task,
                "n_test": int(len(y_e)),
                "n_correct": n_correct,
                "accuracy": accuracy,
                "kappa": kappa,
                "macro_f1": f1,
                "processing_s": processing_s,
                "threshold": threshold,
                "t_accept_rate": float(accepted.mean()),
                "t_accepted_accuracy": float(np.mean(oof_pred[accepted] == y_t[accepted])),
                "n_train_removed": int(np.sum(art_t != 0)),
                "secondary_accuracy": sec_acc,
                "secondary_kappa": sec_kappa,
                "secondary_macro_f1": sec_f1,
                "delta_accuracy": sec_acc - accuracy,
                "delta_kappa": sec_kappa - kappa,
                "delta_macro_f1": sec_f1 - f1,
                "itr_bits_per_trial": bits,
                "itr_window_3s_bits_per_min": bits * 60.0 / WINDOW_LENGTH_S,
                "itr_cycle_4_5s_bits_per_min": bits * 60.0 / cycle,
            }
            for code, value in zip(labels, recall):
                row[f"recall_{CLASS_NAMES[code].replace(' ', '_')}"] = float(value)
            for code in (1, 2, 3, 4):
                row.setdefault(f"recall_{CLASS_NAMES[code].replace(' ', '_')}", np.nan)
            metric_rows.append(row)
            for index, (truth, guess, score, truth_s) in enumerate(zip(y_e, pred, conf, pred_s)):
                prediction_rows.append(
                    {
                        "subject": subject,
                        "task": task,
                        "trial": index,
                        "y_true": int(truth),
                        "y_pred": int(guess),
                        "confidence": float(score),
                        "y_pred_secondary": int(truth_s),
                        "threshold": threshold,
                    }
                )
            for i, truth in enumerate(labels):
                for j, guess in enumerate(labels):
                    confusion_rows.append(
                        {
                            "subject": subject,
                            "task": task,
                            "y_true": truth,
                            "y_pred": guess,
                            "count": int(counts[i, j]),
                        }
                    )
            bundles[task][subject] = {
                "y_true": y_e.copy(),
                "y_pred": pred.copy(),
                "confidence": conf.copy(),
                "threshold": threshold,
                "processing_s": processing_s,
                "counts": counts,
            }
            del x_t, x_e
    metrics = pd.DataFrame(metric_rows)
    for task in FROZEN:
        mask = metrics["task"] == task
        metrics.loc[mask, "binom_p"] = [
            float(binomtest(int(k), int(n), CHANCE[task], alternative="greater").pvalue)
            for k, n in zip(metrics.loc[mask, "n_correct"], metrics.loc[mask, "n_test"])
        ]
        metrics.loc[mask, "holm_p"] = holm(metrics.loc[mask, "binom_p"].to_numpy())
        metrics.loc[mask, "above_chance_holm_0.05"] = metrics.loc[mask, "holm_p"] < 0.05
    return metrics, pd.DataFrame(prediction_rows), pd.DataFrame(confusion_rows), bundles


def add_mean_std(metrics: pd.DataFrame) -> pd.DataFrame:
    numeric = [
        "accuracy", "kappa", "macro_f1",
        "recall_left_hand", "recall_right_hand", "recall_feet", "recall_tongue",
        "itr_bits_per_trial", "itr_window_3s_bits_per_min", "itr_cycle_4_5s_bits_per_min",
        "secondary_accuracy", "secondary_kappa", "secondary_macro_f1",
        "delta_accuracy", "delta_kappa", "delta_macro_f1", "processing_s",
        "n_train_removed",
    ]
    rows = [metrics]
    for task, part in metrics.groupby("task"):
        for name, reducer in (("mean", np.mean), ("std", lambda v: np.std(v, ddof=1))):
            row = {"subject": name, "task": task}
            for column in numeric:
                row[column] = float(reducer(part[column].to_numpy(dtype=float)))
            row["n_test"] = int(part["n_test"].iloc[0])
            row["above_chance_holm_0.05"] = int(part["above_chance_holm_0.05"].sum()) if name == "mean" else ""
            rows.append(pd.DataFrame([row]))
    return pd.concat(rows, ignore_index=True)


def wilcoxon_row(metrics: pd.DataFrame) -> dict:
    """Exploratory paired test of the two tasks' kappas. Not a selection step."""
    wide = metrics.pivot(index="subject", columns="task", values="kappa").loc[list(SUBJECTS)]
    statistic, p_value = wilcoxon(wide["4class"], wide["left_right"], alternative="two-sided")
    return {
        "subject": "wilcoxon",
        "task": "4class_vs_left_right_kappa",
        "wilcoxon_statistic": float(statistic),
        "wilcoxon_p": float(p_value),
        "notes": "exploratory Wilcoxon signed-rank on the 9 paired kappas; not used for selection",
    }


def write_latex(summary: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\hline",
        r"Task & Accuracy & Kappa & Macro F1 & ITR 3.0 s & ITR 4.5 s & Holm sig. \\",
        r"\hline",
    ]
    for task in ("4class", "left_right"):
        mean = summary[(summary["task"] == task) & (summary["subject"] == "mean")].iloc[0]
        std = summary[(summary["task"] == task) & (summary["subject"] == "std")].iloc[0]
        lines.append(
            f"{task} & "
            f"{mean['accuracy']:.3f} $\\pm$ {std['accuracy']:.3f} & "
            f"{mean['kappa']:.3f} $\\pm$ {std['kappa']:.3f} & "
            f"{mean['macro_f1']:.3f} $\\pm$ {std['macro_f1']:.3f} & "
            f"{mean['itr_window_3s_bits_per_min']:.2f} $\\pm$ {std['itr_window_3s_bits_per_min']:.2f} & "
            f"{mean['itr_cycle_4_5s_bits_per_min']:.2f} $\\pm$ {std['itr_cycle_4_5s_bits_per_min']:.2f} & "
            f"{int(mean['above_chance_holm_0.05'])}/9 \\\\"
        )
    lines.extend([
        r"\hline",
        r"\end{tabular}",
        "",
        r"% ITR 3.0 s uses the epoch length only (2.5--5.5 s after STI).",
        r"% ITR 4.5 s uses 3.5 s from the cue to the end of the window plus a 1.0 s pause.",
        r"% Processing time is excluded from both ITR columns and is logged separately.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_metrics(metrics: pd.DataFrame, path: Path) -> None:
    subjects = list(SUBJECTS)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(subjects))
    width = 0.36
    for ax, column, chance_lines, ylabel in (
        (axes[0], "accuracy", CHANCE, "Accuracy"),
        (axes[1], "kappa", {"4class": 0.0, "left_right": 0.0}, "Cohen's kappa"),
    ):
        for offset, task, color in ((-width / 2, "4class", "#1f4e79"), (width / 2, "left_right", "#c0392b")):
            part = metrics[(metrics["task"] == task) & (metrics["subject"].isin(subjects))]
            part = part.set_index("subject").loc[subjects]
            ax.bar(x + offset, part[column], width, label=task, color=color)
            if column == "accuracy":
                ax.axhline(chance_lines[task], color=color, linestyle="--", linewidth=0.8)
            for index, subject in enumerate(subjects):
                if bool(part.loc[subject, "above_chance_holm_0.05"]):
                    ax.text(x[index] + offset, float(part.loc[subject, column]) + 0.02, "*", ha="center", fontsize=9)
        ax.set_xticks(x, [str(subject) for subject in subjects])
        ax.set_xlabel("Subject")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
    axes[0].set_title("Session E accuracy (dashed = chance)")
    axes[1].set_title("Session E kappa")
    fig.suptitle("Frozen configuration. A star marks Holm-adjusted p < 0.05 against chance.")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def mean_confusion(bundles: dict, task: str) -> np.ndarray:
    labels = LABELS[task]
    normalized = []
    for subject in SUBJECTS:
        counts = bundles[task][subject]["counts"].astype(float)
        totals = counts.sum(axis=1, keepdims=True)
        totals[totals == 0] = 1.0
        normalized.append(counts / totals)
    return np.mean(normalized, axis=0)


def replay_subject(bundle: dict, task: str, policy: str) -> dict:
    y_true = bundle["y_true"]
    y_pred = bundle["y_pred"]
    confidence = bundle["confidence"]
    order = np.random.RandomState(RANDOM_SEED).permutation(len(y_true))
    y_true = y_true[order]
    y_pred = y_pred[order]
    confidence = confidence[order]
    dt = cycle_seconds(bundle["processing_s"])
    commands, rejected, reasons = apply_policy(y_pred, confidence, task, policy, bundle["threshold"])
    true_commands = [map_command(int(label), task) for label in y_true]
    reference = simulate(true_commands, dt, task)
    decoded = simulate(commands, dt, task)
    metrics = fly_metrics(decoded, reference, commands, true_commands, dt)
    metrics.update(
        {
            "rejection_rate": float(rejected.mean()) if policy == "reject" else 0.0,
            "dt_s": dt,
            "path_decoded": decoded,
            "path_reference": reference,
            "commands": commands,
            "true_commands": true_commands,
            "y_true": y_true,
            "y_pred": y_pred,
            "confidence": confidence,
            "rejected": rejected,
            "reasons": reasons,
            "order": order,
        }
    )
    return metrics


def synthetic_runs(task: str, bundles: dict, threshold: float, processing_s: float) -> list[dict]:
    """100 flights. Classes come from the mean session-E confusion matrix.

    A draw's confidence is a session-E score from the same (true, predicted)
    cell, pooled across subjects. The threshold is the median of the nine
    session-T thresholds. It is not adjusted to these runs.
    """
    labels = LABELS[task]
    matrix = mean_confusion(bundles, task)
    cells: dict[tuple[int, int], list[float]] = {}
    for subject in SUBJECTS:
        bundle = bundles[task][subject]
        for truth_i, pred_i, score in zip(bundle["y_true"], bundle["y_pred"], bundle["confidence"]):
            cells.setdefault((int(truth_i), int(pred_i)), []).append(float(score))
    repeats = 72
    truth = np.repeat(labels, repeats)
    rng_truth = np.random.RandomState(RANDOM_SEED)
    rng_truth.shuffle(truth)
    dt = cycle_seconds(processing_s)
    true_commands = [map_command(int(label), task) for label in truth]
    reference = simulate(true_commands, dt, task)
    rows = []
    rng = np.random.RandomState(RANDOM_SEED + 1)
    for run in range(100):
        predicted = np.empty(len(truth), dtype=int)
        confidence = np.empty(len(truth), dtype=float)
        for index, label in enumerate(truth):
            row = matrix[labels.index(int(label))]
            guess = int(rng.choice(labels, p=row / row.sum()))
            predicted[index] = guess
            pool = cells.get((int(label), guess))
            if not pool:
                pool = [score for (truth_i, _), scores in cells.items() if truth_i == int(label) for score in scores]
            confidence[index] = float(rng.choice(pool))
        for policy in POLICIES:
            commands, rejected, _reasons = apply_policy(predicted, confidence, task, policy, threshold)
            decoded = simulate(commands, dt, task)
            metrics = fly_metrics(decoded, reference, commands, true_commands, dt)
            rows.append(
                {
                    "run": run,
                    "task": task,
                    "policy": policy,
                    "command_success_rate": metrics["command_success_rate"],
                    "rejection_rate": float(rejected.mean()) if policy == "reject" else 0.0,
                    "mission_completed": metrics["mission_completed"],
                    "mission_time_s": metrics["mission_time_s"],
                    "path_error_m": metrics["path_error_m"],
                    "wrong_turns": metrics["wrong_turns"],
                }
            )
    return rows


def plot_trajectories(stored: dict, path: Path, task: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (name, subject) in zip(axes, stored["roles"].items()):
        flight = stored["flights"][(subject, task, "direct")]
        reference = flight["path_reference"]
        decoded = flight["path_decoded"]
        rejected = stored["flights"][(subject, task, "reject")]["path_decoded"]
        ax.plot(reference[:, 0], reference[:, 1], color="black", linewidth=1.2, label="true labels")
        ax.plot(decoded[:, 0], decoded[:, 1], color="#1f4e79", linewidth=1.0, label="direct")
        ax.plot(rejected[:, 0], rejected[:, 1], color="#c0392b", linewidth=1.0, label="rejection")
        ax.scatter(reference[0, 0], reference[0, 1], color="black", s=18)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f"{name} subject {subject}")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.legend(fontsize=7)
    fig.suptitle(f"{task}: true-label route vs decoded commands. Radius = {WAYPOINT_RADIUS_M:.0f} m")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_timeline(stored: dict, path: Path) -> None:
    subject = stored["roles"]["median"]
    flight = stored["flights"][(subject, "4class", "direct")]
    n = min(40, len(flight["true_commands"]))
    codes = {"hover": 0, "forward": 1, "yaw_left": 2, "yaw_right": 3}
    fig, ax = plt.subplots(figsize=(10, 3.4))
    x = np.arange(n)
    ax.step(x, [codes[item] for item in flight["true_commands"][:n]], where="mid", color="black", label="true")
    ax.step(x, [codes[item] for item in flight["commands"][:n]], where="mid", color="#1f4e79", label="direct")
    reject_commands = stored["flights"][(subject, "4class", "reject")]["commands"]
    ax.step(x, [codes[item] for item in reject_commands[:n]], where="mid", color="#c0392b", label="rejection")
    vote_commands = stored["flights"][(subject, "4class", "majority3")]["commands"]
    ax.step(x, [codes[item] for item in vote_commands[:n]], where="mid", color="#1e8449", label="majority of 3")
    ax.set_yticks([0, 1, 2, 3], ["hover", "forward", "yaw left", "yaw right"])
    ax.set_xlabel("Replay index (first 40 session-E trials)")
    ax.set_title(f"Subject {subject}, 4-class command timeline")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def public_flight_row(role: str, subject, task: str, policy: str, flight: dict) -> dict:
    return {
        "role": role,
        "subject": subject,
        "task": task,
        "policy": policy,
        "command_success_rate": flight["command_success_rate"],
        "rejection_rate": flight["rejection_rate"],
        "mission_completed": flight["mission_completed"],
        "mission_time_s": flight["mission_time_s"],
        "path_error_m": flight["path_error_m"],
        "wrong_turns": flight["wrong_turns"],
        "gates_reached": flight.get("gates_reached", ""),
        "dt_s": flight.get("dt_s", ""),
        "decision_latency_s": (
            flight["dt_s"] * (3.0 if policy == "majority3" else 1.0)
            if flight.get("dt_s", "") != "" else ""
        ),
        "n_runs": 1,
    }


def main() -> None:
    ensure_dirs()
    (RESULTS_DIR / "threshold_rule.txt").write_text(THRESHOLD_RULE + "\n", encoding="utf-8")
    print(THRESHOLD_RULE, flush=True)
    roles = representative_subjects()

    metrics, predictions, confusions, bundles = evaluate_subjects()
    saved = pd.read_csv(RESULTS_DIR / "final_T_to_E.csv")
    saved = saved[saved["subject"].astype(str).str.isdigit()]
    mismatches = []
    for _, row in metrics.iterrows():
        match = saved[(saved["task"] == row["task"]) & (saved["subject"].astype(int) == int(row["subject"]))]
        delta = abs(float(match["accuracy"].iloc[0]) - float(row["accuracy"]))
        if delta > 0.001:
            mismatches.append(
                f"subject {int(row['subject'])} {row['task']}: "
                f"refit {row['accuracy']:.4f} vs saved {float(match['accuracy'].iloc[0]):.4f}"
            )
    if mismatches:
        print("REFIT MISMATCH", flush=True)
        for line in mismatches:
            print(" ", line, flush=True)
    summary = add_mean_std(metrics)
    paired = wilcoxon_row(metrics)
    summary = pd.concat([summary, pd.DataFrame([paired])], ignore_index=True)
    summary.to_csv(RESULTS_DIR / "metrics_summary.csv", index=False)
    predictions.to_csv(RESULTS_DIR / "e_predictions.csv", index=False)
    mean_confusion_rows = []
    for task, part in confusions.groupby("task"):
        for (truth, guess), group in part.groupby(["y_true", "y_pred"]):
            mean_confusion_rows.append(
                {
                    "subject": "mean",
                    "task": task,
                    "y_true": int(truth),
                    "y_pred": int(guess),
                    "count": float(group["count"].mean()),
                }
            )
    confusions = pd.concat([confusions, pd.DataFrame(mean_confusion_rows)], ignore_index=True)
    confusions.to_csv(RESULTS_DIR / "confusion_counts.csv", index=False)
    write_latex(summary, RESULTS_DIR / "metrics_summary.tex")
    plot_metrics(metrics, FIGURES_DIR / "metrics_per_subject.png")
    print(summary[summary["subject"].isin(["mean", "std", "wilcoxon"])].to_string(index=False), flush=True)
    large = []
    for _, row in metrics.iterrows():
        match = saved[(saved["task"] == row["task"]) & (saved["subject"].astype(int) == int(row["subject"]))]
        delta = abs(float(match["accuracy"].iloc[0]) - float(row["accuracy"]))
        if delta > 0.02:
            large.append(f"subject {int(row['subject'])} {row['task']} delta={delta:.3f}")
    if large:
        raise RuntimeError("refit accuracy disagrees with final_T_to_E.csv: " + "; ".join(large))

    flights = {}
    log_rows = []
    summary_rows = []
    for task in FROZEN:
        for role, subject in roles.items():
            for policy in POLICIES:
                flight = replay_subject(bundles[task][subject], task, policy)
                flights[(subject, task, policy)] = flight
                summary_rows.append(public_flight_row(role, subject, task, policy, flight))
                for index in range(len(flight["commands"])):
                    log_rows.append(
                        {
                            "subject": subject,
                            "role": role,
                            "task": task,
                            "policy": policy,
                            "replay_index": index,
                            "source_trial": int(flight["order"][index]),
                            "y_true": int(flight["y_true"][index]),
                            "y_pred": int(flight["y_pred"][index]),
                            "confidence": float(flight["confidence"][index]),
                            "threshold": bundles[task][subject]["threshold"],
                            "rejected": bool(flight["rejected"][index]),
                            "reason": flight["reasons"][index],
                            "true_command": flight["true_commands"][index],
                            "command": flight["commands"][index],
                            "latency_s": flight["dt_s"] * (3.0 if policy == "majority3" else 1.0),
                        }
                    )
            true_commands = flights[(subject, task, "direct")]["true_commands"]
            reference = flights[(subject, task, "direct")]["path_reference"]
            upper = fly_metrics(
                reference,
                reference,
                true_commands,
                true_commands,
                flights[(subject, task, "direct")]["dt_s"],
            )
            upper["rejection_rate"] = 0.0
            upper["dt_s"] = flights[(subject, task, "direct")]["dt_s"]
            summary_rows.append(public_flight_row(role, subject, task, "true_label", upper))
    stored = {"roles": roles, "flights": flights}
    plot_trajectories(stored, FIGURES_DIR / "uav_trajectories_4class.png", "4class")
    plot_trajectories(stored, FIGURES_DIR / "uav_trajectories_2class.png", "left_right")
    plot_timeline(stored, FIGURES_DIR / "uav_command_timeline.png")

    processing = {
        task: float(np.mean([bundles[task][s]["processing_s"] for s in SUBJECTS]))
        for task in FROZEN
    }
    mc_rows = []
    for task in FROZEN:
        threshold = float(np.median([bundles[task][s]["threshold"] for s in SUBJECTS]))
        runs = synthetic_runs(task, bundles, threshold, processing[task])
        mc_rows.extend(runs)
        frame = pd.DataFrame(runs)
        for policy, part in frame.groupby("policy"):
            summary_rows.append(
                {
                    "role": "confusion_monte_carlo",
                    "subject": "mean_cm",
                    "task": task,
                    "policy": policy,
                    "command_success_rate": float(part["command_success_rate"].mean()),
                    "rejection_rate": float(part["rejection_rate"].mean()),
                    "mission_completed": float(part["mission_completed"].mean()),
                    "mission_time_s": float(part["mission_time_s"].mean()),
                    "path_error_m": float(part["path_error_m"].mean()),
                    "wrong_turns": float(part["wrong_turns"].mean()),
                    "dt_s": cycle_seconds(processing[task]),
                    "decision_latency_s": cycle_seconds(processing[task]) * (3.0 if policy == "majority3" else 1.0),
                    "n_runs": 100,
                    "threshold": threshold,
                }
            )
    pd.DataFrame(log_rows).to_csv(RESULTS_DIR / "uav_decision_log.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(RESULTS_DIR / "uav_simulation_summary.csv", index=False)
    pd.DataFrame(mc_rows).to_csv(RESULTS_DIR / "uav_monte_carlo_runs.csv", index=False)
    print("Saved metrics and UAV summary.", flush=True)


if __name__ == "__main__":
    main()
