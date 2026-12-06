"""Step 4.1-4.2: session-T ablation, then one T-to-E evaluation.

The selection rule is printed and saved before any score is computed.
Session E is opened only after the winner has been chosen from session T.

    python notebooks/07_protocol_ablation.py
    python notebooks/07_protocol_ablation.py --smoke
"""

from __future__ import annotations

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
from sklearn.metrics import confusion_matrix

from src.config import FIGURES_DIR, RESULTS_DIR, SUBJECTS, ensure_dirs
from src.mi import (
    count_session_artifacts,
    crop_window,
    evaluate_once,
    kernel_seconds,
    mean_std_rows,
    prepare_config,
    prepare_subject,
    score_config,
)
from src.protocol import (
    CLASS_NAMES,
    CONFIG_COLUMNS,
    FBCSP_BANDS,
    FILTER,
    SELECTION_RULE,
    TASKS,
    USE_CAR,
    WIDE_BANDS,
    iter_configs,
    selection_sort_key,
)

DPI = 200


def _print_margins() -> None:
    print("Filter: causal minimum-phase FIR. CAR =", USE_CAR, flush=True)
    print("Edge margin is the kernel length at the start of each continuous run.", flush=True)
    for low, high in list(WIDE_BANDS) + list(FBCSP_BANDS):
        print(f"  {low:.0f}-{high:.0f} Hz kernel_s={kernel_seconds(low, high):.3f}", flush=True)


def _select(table: pd.DataFrame) -> dict[str, dict]:
    winners = {}
    for task in TASKS:
        part = table[table["task"] == task]
        grouped = (
            part.groupby(CONFIG_COLUMNS, as_index=False)
            .agg(
                mean_kappa=("mean_kappa", "mean"),
                mean_accuracy=("mean_accuracy", "mean"),
                n_subjects=("subject", "nunique"),
            )
        )
        if int(grouped["n_subjects"].min()) != len(SUBJECTS):
            raise RuntimeError(f"{task}: a configuration is missing a subject")
        grouped["key"] = grouped.apply(lambda row: selection_sort_key(row), axis=1)
        grouped = grouped.sort_values("key", ascending=False)
        print(f"TOP {task}", flush=True)
        for _, row in grouped.head(5).iterrows():
            print(
                f"  kappa={row['mean_kappa']:.4f} acc={row['mean_accuracy']:.4f} "
                f"{row['pipeline']} {row['bands']} {row['tmin']}-{row['tmax']} "
                f"n={int(row['n_components'])} {row['csp_reg']}",
                flush=True,
            )
        winners[task] = grouped.iloc[0].to_dict()
    return winners


def _config_from_winner(row: dict) -> dict:
    return {
        "task": str(row["task"]),
        "pipeline": str(row["pipeline"]),
        "bands": str(row["bands"]),
        "tmin": float(row["tmin"]),
        "tmax": float(row["tmax"]),
        "n_components": int(row["n_components"]),
        "csp_reg": str(row["csp_reg"]),
    }


def _plot_ablation(table: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 12))
    image = None
    for ax, task in zip(axes, TASKS):
        part = table[table["task"] == task].copy()
        part["row"] = part.apply(
            lambda r: (
                f"{r['pipeline']} | {r['bands']} | n={int(r['n_components'])} | {r['csp_reg']}"
            ),
            axis=1,
        )
        part["column"] = part.apply(
            lambda r: f"{float(r['tmin']):.1f}–{float(r['tmax']):.1f} s after STI",
            axis=1,
        )
        pivot = part.pivot_table(
            index="row",
            columns="column",
            values="mean_kappa",
            aggfunc="mean",
        )
        pivot = pivot.reindex(sorted(pivot.index))
        image = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis")
        ax.set_xticks(range(pivot.shape[1]), list(pivot.columns), rotation=20, ha="right")
        ax.set_yticks(range(pivot.shape[0]), list(pivot.index), fontsize=7)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                value = pivot.to_numpy()[i, j]
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6, color="black")
        ax.set_title(f"{task}, mean kappa on session T")
    fig.colorbar(image, ax=axes, fraction=0.03)
    fig.suptitle("Ablation on session T only. Session E was not used.")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def _mean_cm(results: list[dict]) -> tuple[np.ndarray, list[int]]:
    labels = results[0]["labels"]
    normalized = []
    for result in results:
        counts = confusion_matrix(
            result["y_true"], result["y_pred"], labels=labels
        ).astype(float)
        totals = counts.sum(axis=1, keepdims=True)
        totals[totals == 0] = 1.0
        normalized.append(counts / totals)
    return np.mean(normalized, axis=0), labels


def _plot_confusion(by_task: dict[str, list[dict]], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, task in zip(axes, TASKS):
        matrix, labels = _mean_cm(by_task[task])
        ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        names = [CLASS_NAMES[code] for code in labels]
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
        ax.set_yticks(range(len(names)), names)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(task)
    fig.suptitle("Session E, mean of per-subject row-normalized confusion matrices")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def _public_row(subject, protocol: str, config: dict, result: dict) -> dict:
    return {
        "protocol": protocol,
        "subject": subject,
        "task": config["task"],
        "pipeline": config["pipeline"],
        "bands": config["bands"],
        "tmin": config["tmin"],
        "tmax": config["tmax"],
        "n_components": config["n_components"],
        "csp_reg": config["csp_reg"],
        "car": USE_CAR,
        "filter_phase": FILTER["phase"],
        "accuracy": result["accuracy"],
        "kappa": result["kappa"],
        "macro_f1": result["macro_f1"],
        "n_test": result["n_test"],
        "n_artifact_in_test": result["n_artifact_in_test"],
    }


def _evaluate_saved_config(config: dict, protocol: str) -> list[dict]:
    stored = []
    public = []
    for subject in SUBJECTS:
        print(f"  {protocol} subject {subject} {config['task']}", flush=True)
        x_train, y_train, _, _ = prepare_config(subject, "T", config)
        x_test, y_test, art_test, _ = prepare_config(subject, "E", config)
        result = evaluate_once(x_train, y_train, x_test, y_test, art_test, config)
        print(
            f"    acc={result['accuracy']:.4f} kappa={result['kappa']:.4f} "
            f"f1={result['macro_f1']:.4f}",
            flush=True,
        )
        stored.append(result)
        public.append(_public_row(subject, protocol, config, result))
        del x_train, x_test
    return stored, public


def _loso(config: dict) -> list[dict]:
    prepared = {}
    for subject in SUBJECTS:
        print(f"  LOSO load T subject {subject} {config['task']}", flush=True)
        prepared[subject] = prepare_config(subject, "T", config)
    public = []
    for held in SUBJECTS:
        x_parts = [prepared[subject][0] for subject in SUBJECTS if subject != held]
        y_parts = [prepared[subject][1] for subject in SUBJECTS if subject != held]
        x_train = np.concatenate(x_parts, axis=0)
        y_train = np.concatenate(y_parts, axis=0)
        x_test, y_test, art_test, _ = prepare_config(held, "E", config)
        result = evaluate_once(x_train, y_train, x_test, y_test, art_test, config)
        print(
            f"  LOSO held-out {held}: acc={result['accuracy']:.4f} "
            f"kappa={result['kappa']:.4f}",
            flush=True,
        )
        public.append(_public_row(held, "loso_train_T_test_E", config, result))
        del x_train, y_train, x_test
    del prepared
    return public


def main() -> None:
    ensure_dirs()
    smoke = "--smoke" in sys.argv
    rule_path = RESULTS_DIR / "selection_rule.txt"
    rule_path.write_text(SELECTION_RULE + "\n", encoding="utf-8")
    print(SELECTION_RULE, flush=True)
    _print_margins()
    print("Session E is not opened during the ablation.", flush=True)

    configs = list(iter_configs())
    subjects = [1] if smoke else list(SUBJECTS)
    if smoke:
        configs = [configs[0], configs[2]]
        print("SMOKE: subject 1 and two configurations, no session E.", flush=True)

    rows = []
    artifact_rows = []
    for subject in subjects:
        if not smoke:
            artifact_rows.extend(count_session_artifacts(subject, "T"))
        started = time.perf_counter()
        store, y, art, times, onset = prepare_subject(subject, "T")
        print(
            f"SUBJECT {subject} session T epochs={len(y)} "
            f"first_epoch_onset_s={onset:.3f} n_times={store[WIDE_BANDS[0]].shape[-1]}",
            flush=True,
        )
        # Touch the short window once so a bad time base fails before the grid.
        crop_window(store[WIDE_BANDS[0]], times, 2.5, 4.5)
        for index, config in enumerate(configs, start=1):
            row = score_config(store, y, art, times, config)
            row["subject"] = subject
            row.pop("l_freq", None)
            row.pop("h_freq", None)
            rows.append(row)
            if index == 1 or index % 8 == 0 or index == len(configs):
                print(
                    f"  {index}/{len(configs)} {config['task']} {config['pipeline']} "
                    f"{config['bands']} kappa={row['mean_kappa']:.4f}",
                    flush=True,
                )
        del store
        print(f"  subject {subject} finished in {time.perf_counter() - started:.1f}s", flush=True)
        if not smoke:
            pd.DataFrame(rows).to_csv(RESULTS_DIR / "ablation_T_cv.partial.csv", index=False)

    if smoke:
        print("SMOKE done. Session E was not opened.", flush=True)
        return

    table = pd.DataFrame(rows)
    ablation_path = RESULTS_DIR / "ablation_T_cv.csv"
    table.to_csv(ablation_path, index=False)
    _plot_ablation(table, FIGURES_DIR / "ablation_T_cv.png")
    print(f"Saved {ablation_path}", flush=True)

    winners = _select(table)
    chosen = {task: _config_from_winner(row) for task, row in winners.items()}
    print("SELECTED FROM SESSION T", flush=True)
    for task, config in chosen.items():
        print(f"  {task}: {config}", flush=True)

    print("OPENING SESSION E for the single within-subject evaluation.", flush=True)
    (RESULTS_DIR / "final_evaluation_log.txt").write_text(
        "within_subject_T_to_E is the only configuration-selection evaluation on E.\n"
        "The configuration was chosen from session T before this point.\n"
        f"4class: {chosen['4class']}\n"
        f"left_right: {chosen['left_right']}\n"
        "LOSO is a separate secondary protocol and was not used to choose the configuration.\n"
        "Artifact flags stay in every test set.\n",
        encoding="utf-8",
    )
    for subject in SUBJECTS:
        artifact_rows.extend(count_session_artifacts(subject, "E"))
    pd.DataFrame(artifact_rows).to_csv(RESULTS_DIR / "artifact_removal_counts.csv", index=False)

    by_task = {}
    public_rows = []
    for task in TASKS:
        stored, public = _evaluate_saved_config(chosen[task], "within_subject_T_to_E")
        by_task[task] = stored
        public_rows.extend(mean_std_rows(public))
    final_path = RESULTS_DIR / "final_T_to_E.csv"
    pd.DataFrame(public_rows).to_csv(final_path, index=False)
    _plot_confusion(by_task, FIGURES_DIR / "confusion_T_to_E.png")
    print(f"Saved {final_path}", flush=True)

    print("SECONDARY LOSO after the within-subject evaluation.", flush=True)
    loso_rows = []
    for task in TASKS:
        loso_rows.extend(mean_std_rows(_loso(chosen[task])))
    pd.DataFrame(loso_rows).to_csv(RESULTS_DIR / "loso_T_to_E.csv", index=False)
    print("Saved LOSO results.", flush=True)


if __name__ == "__main__":
    main()
