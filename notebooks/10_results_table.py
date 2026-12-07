"""Build a visual and CSV report from the saved T-to-E evaluation results.

Run from the project root:

    python notebooks/10_results_table.py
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

from src.config import FIGURES_DIR, RESULTS_DIR, SUBJECTS, ensure_dirs
from src.protocol import N_SPLITS

TASK_LABELS = {"4class": "4 sinif", "left_right": "Sol-sag"}
MODEL_LABELS = {"csp_lda": "CSP + LDA", "fbcsp_svm": "FBCSP + Lin. SVM"}


def _format_percent(value: float) -> str:
    return f"{100.0 * float(value):.2f}%"


def _format_mean_std(mean: float, std: float, percent: bool = False) -> str:
    if pd.isna(std):
        return _format_percent(mean) if percent else f"{mean:.3f}"
    if percent:
        return f"{100.0 * mean:.2f} +/- {100.0 * std:.2f}%"
    return f"{mean:.3f} +/- {std:.3f}"


def _metric_rows(
    metrics: pd.DataFrame, configs: pd.DataFrame, cv_results: pd.DataFrame
) -> pd.DataFrame:
    subjects = metrics[metrics["subject"].astype(str).str.fullmatch(r"\d+")].copy()
    subjects["subject"] = subjects["subject"].astype(int)
    rows = []

    for task in ("4class", "left_right"):
        task_rows = subjects[subjects["task"] == task].sort_values("subject")
        config = configs.loc[task]
        cv_rows = cv_results[
            (cv_results["task"] == task)
            & (cv_results["pipeline"] == config["pipeline"])
            & (cv_results["bands"] == config["bands"])
            & np.isclose(cv_results["tmin"], float(config["tmin"]))
            & np.isclose(cv_results["tmax"], float(config["tmax"]))
            & (cv_results["n_components"] == int(config["n_components"]))
            & (cv_results["csp_reg"] == config["csp_reg"])
        ].set_index("subject")
        if len(cv_rows) != len(SUBJECTS):
            raise RuntimeError(f"{task}: expected selected T-CV rows for all subjects")

        for _, result in task_rows.iterrows():
            cv_result = cv_rows.loc[int(result["subject"])]
            rows.append(
                {
                    "subject": str(int(result["subject"])),
                    "task": task,
                    "model": MODEL_LABELS.get(str(config["pipeline"]), str(config["pipeline"])),
                    "pipeline": str(config["pipeline"]),
                    "bands_hz": str(config["bands"]),
                    "window_s": f"{float(config['tmin']):.1f}-{float(config['tmax']):.1f}",
                    "csp_components": int(config["n_components"]),
                    "csp_regularization": str(config["csp_reg"]),
                    "validation_folds": N_SPLITS,
                    "n_train": int(result["n_test"]),
                    "n_test": int(result["n_test"]),
                    "t_cv_accuracy": float(cv_result["mean_accuracy"]),
                    "t_cv_macro_f1": float(cv_result["mean_macro_f1"]),
                    "accuracy": float(result["accuracy"]),
                    "macro_f1": float(result["macro_f1"]),
                    "kappa": float(result["kappa"]),
                    "t_confidence_threshold": float(result["threshold"]),
                    "t_accept_rate": float(result["t_accept_rate"]),
                    "t_accepted_accuracy": float(result["t_accepted_accuracy"]),
                    "processing_ms_per_trial": 1000.0 * float(result["processing_s"]),
                    "t_flagged_trials": int(result["n_train_removed"]),
                }
            )

        cv_task_rows = cv_rows.loc[task_rows["subject"].astype(int).tolist()]
        means = task_rows[["accuracy", "macro_f1", "kappa", "threshold", "t_accept_rate",
                   "t_accepted_accuracy", "processing_s"]].mean()
        stds = task_rows[["accuracy", "macro_f1", "kappa", "threshold", "t_accept_rate",
                  "t_accepted_accuracy", "processing_s"]].std(ddof=1)
        rows.append(
            {
                "subject": "mean",
                "task": task,
                "model": MODEL_LABELS.get(str(config["pipeline"]), str(config["pipeline"])),
                "pipeline": str(config["pipeline"]),
                "bands_hz": str(config["bands"]),
                "window_s": f"{float(config['tmin']):.1f}-{float(config['tmax']):.1f}",
                "csp_components": int(config["n_components"]),
                "csp_regularization": str(config["csp_reg"]),
                "validation_folds": N_SPLITS,
                "n_train": int(task_rows["n_test"].mean()),
                "n_test": int(task_rows["n_test"].mean()),
                "t_cv_accuracy": float(cv_task_rows["mean_accuracy"].mean()),
                "t_cv_accuracy_std": float(cv_task_rows["mean_accuracy"].std(ddof=1)),
                "t_cv_macro_f1": float(cv_task_rows["mean_macro_f1"].mean()),
                "t_cv_macro_f1_std": float(cv_task_rows["mean_macro_f1"].std(ddof=1)),
                "accuracy": float(means["accuracy"]),
                "accuracy_std": float(stds["accuracy"]),
                "macro_f1": float(means["macro_f1"]),
                "macro_f1_std": float(stds["macro_f1"]),
                "kappa": float(means["kappa"]),
                "kappa_std": float(stds["kappa"]),
                "t_confidence_threshold": float(means["threshold"]),
                "t_confidence_threshold_std": float(stds["threshold"]),
                "t_accept_rate": float(means["t_accept_rate"]),
                "t_accept_rate_std": float(stds["t_accept_rate"]),
                "t_accepted_accuracy": float(means["t_accepted_accuracy"]),
                "t_accepted_accuracy_std": float(stds["t_accepted_accuracy"]),
                "processing_ms_per_trial": 1000.0 * float(means["processing_s"]),
                "processing_ms_per_trial_std": 1000.0 * float(stds["processing_s"]),
                "t_flagged_trials": int(task_rows["t_train_removed"].mean())
                if "t_train_removed" in task_rows
                else int(task_rows["n_train_removed"].mean()),
            }
        )

    return pd.DataFrame(rows)


def _display_table(table: pd.DataFrame) -> pd.DataFrame:
    band_labels = table["bands_hz"].map(
        lambda value: "4-36 (8 bant)" if ";" in str(value) else str(value)
    )
    display = pd.DataFrame(
        {
            "Denek": table["subject"].replace({"mean": "Ort. +/- SS"}),
            "Model": table["model"],
            "Bant (Hz)": band_labels,
            "Pencere (s)": table["window_s"],
            "CSP": table["csp_components"].map(str) + " / " + table["csp_regularization"],
            "Kat": table["validation_folds"].map(lambda value: f"{value}-fold"),
            "T örnek": table["n_train"].astype(int),
            "E test N": table["n_test"].astype(int),
            "T-CV Acc": table.apply(
                lambda row: _format_mean_std(
                    row["t_cv_accuracy"], row.get("t_cv_accuracy_std", np.nan), True
                ), axis=1
            ),
            "T-CV F1": table.apply(
                lambda row: _format_mean_std(
                    row["t_cv_macro_f1"], row.get("t_cv_macro_f1_std", np.nan), True
                ), axis=1
            ),
            "E-Test Acc": table.apply(
                lambda row: _format_mean_std(row["accuracy"], row.get("accuracy_std", 0.0), True), axis=1
            ),
            "E-Test F1": table.apply(
                lambda row: _format_mean_std(row["macro_f1"], row.get("macro_f1_std", 0.0), True), axis=1
            ),
            "E-Test Kappa": table.apply(
                lambda row: _format_mean_std(row["kappa"], row.get("kappa_std", 0.0)), axis=1
            ),
        }
    )
    return display


def _write_figure(display: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(20, 14))
    fig.subplots_adjust(top=0.91, bottom=0.31, hspace=0.24)
    fig.suptitle("BCI Model Sonuçları | T oturumunda 5-fold doğrulama, E oturumunda bağımsız test", fontsize=17)
    for ax, task in zip(axes, ("4class", "left_right")):
        ax.axis("off")
        part = display[display["task"] == task].drop(columns=["task"])
        ax.set_title(TASK_LABELS[task], fontsize=13, pad=10)
        table = ax.table(
            cellText=part.values,
            colLabels=part.columns,
            cellLoc="center",
            colLoc="center",
            loc="center",
            bbox=[0.005, 0.04, 0.99, 0.84],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1.0, 1.5)
        for (row, _column), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor("#17324d")
                cell.set_text_props(color="white", weight="bold")
            elif row % 2 == 0:
                cell.set_facecolor("#edf2f5")
            else:
                cell.set_facecolor("#ffffff")
            if row > 0 and part.iloc[row - 1]["Denek"] == "Ort. +/- SS":
                cell.set_facecolor("#d9e8dc")
                cell.set_text_props(weight="bold")

    notes = (
        "E-Test: ayrı E oturumundaki accuracy, Macro F1 ve Kappa. Ort. +/- SS: 9 denek ortalaması ve standart sapması.\n"
        "T CV Acc/F1: Oturum T'deki 5-fold validation ortalamaları. Eğitim skoru ayrıca hesaplanıp raporlanmamıştır.\n"
        "T örnek: oturum T'deki tüm eğitim denemeleri; doğrulama her fold'da yaklaşık %80 train / %20 validation.\n"
        "YÖNTEMLERİN AMACI (özellik çıkarımı -> sınıflandırma):\n"
        "CSP (4 sınıf): kanallar arasındaki sınıf ayırıcı uzamsal güç farklarını bulur; 6 log-güç özelliği çıkarır.\n"
        "LDA: bu özelliklerle sol el, sağ el, ayak ve dil sınıflarından birini seçer.\n"
        "FBCSP (sol-sağ): EEG'yi 8 frekans bandına ayırıp her bantta CSP uygular; böylece farklı ritim bantlarındaki\n"
        "sınıf bilgisini yakalar. Mutual information en ayırt edici 6 özelliği seçer; Linear SVM bu özelliklerle\n"
        "sol veya sağ tahmini yapar (C=1). Öğrenilen dönüşümler her fold'da yalnız eğitim bölümünden fit edilir.\n"
        "Bantlar: 4-8, 8-12, 12-16, 16-20, 20-24, 24-28, 28-32, 32-36 Hz.\n"
        "Ek eşik, kabul oranı, kabul doğruluğu ve işlem süresi ayrıntıları detailed_metrics_table.csv dosyasında."
    )
    fig.text(0.02, 0.025, notes, fontsize=9, va="bottom", linespacing=1.35)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    metrics_path = RESULTS_DIR / "metrics_summary.csv"
    config_path = RESULTS_DIR / "final_T_to_E.csv"
    if not metrics_path.exists() or not config_path.exists():
        raise FileNotFoundError(
            "Sonuç dosyaları bulunamadı. Önce notebooks/08_metrics_uav.py çalıştırılmalı."
        )

    metrics = pd.read_csv(metrics_path)
    saved_config = pd.read_csv(config_path)
    cv_results = pd.read_csv(RESULTS_DIR / "ablation_T_cv.csv")
    saved_config = saved_config[saved_config["subject"].astype(str).str.fullmatch(r"\d+")]
    configs = saved_config.groupby("task").first()
    table = _metric_rows(metrics, configs, cv_results)
    display = _display_table(table)
    display["task"] = table["task"].to_numpy()

    csv_path = RESULTS_DIR / "detailed_metrics_table.csv"
    image_path = FIGURES_DIR / "detailed_metrics_table.png"
    table.to_csv(csv_path, index=False)
    _write_figure(display, image_path)
    print(f"CSV: {csv_path}")
    print(f"Görsel tablo: {image_path}")
    print(display.to_string(index=False))


if __name__ == "__main__":
    main()