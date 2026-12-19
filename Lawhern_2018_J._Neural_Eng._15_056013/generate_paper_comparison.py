"""Generate publication-vs-run comparison charts and a protocol report."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results" / "paper_smr"
DEFAULT_RUN_DIR = RESULTS_DIR / "paper_20261219_031440"

# Approximate values read visually from figure 3 of Lawhern et al. (2018).
PAPER_FIGURE_ESTIMATES = {
    "EEGNet-4,2": 0.63,
    "EEGNet-8,2": 0.68,
    "DeepConvNet": 0.51,
    "ShallowConvNet": 0.70,
    "FBCSP": 0.68,
}
MODEL_ORDER = tuple(PAPER_FIGURE_ESTIMATES)

ALIGNMENT_ROWS = (
    (
        "Dataset",
        "BCI Competition IV-2a SMR; 9 subjects, 22 EEG channels, 4 classes",
        "Same dataset and class setup",
        "SAME",
    ),
    (
        "Resampling",
        "250 Hz data resampled to 128 Hz",
        "250 -> 128 Hz before filtering",
        "SAME",
    ),
    (
        "SMR filtering",
        "Causal 3rd-order Butterworth, 4-40 Hz",
        "Same filter family, order, band, and causal direction",
        "SAME",
    ),
    (
        "Standardization",
        "Exponential moving standardization, decay 0.999",
        "Same decay; epsilon 1e-4 is an undocumented implementation choice",
        "PARTIAL",
    ),
    (
        "Epoch",
        "0.5-2.5 s after cue",
        "Same cue-relative interval",
        "SAME",
    ),
    (
        "EEGNet",
        "EEGNet-4,2 and EEGNet-8,2; SMR temporal kernel 32",
        "Both variants, 32-sample kernel, within-subject dropout 0.5",
        "SAME",
    ),
    (
        "CNN training",
        "Adam, categorical cross-entropy, 500 epochs; minimum validation loss",
        "Same; batch size 16 and CPU/framework versions differ",
        "PARTIAL",
    ),
    (
        "Within-subject CV",
        "4 blocks: 2 train, 1 validation, 1 test",
        "Same fold sizes; four consecutive 72-trial block boundaries chosen here",
        "PARTIAL",
    ),
    (
        "Reported metric",
        "SMR accuracy; figure error bars are 2 standard errors",
        "Four folds averaged per subject; 2SE across 9 subject means",
        "SAME",
    ),
    (
        "Reference models",
        "DeepConvNet, ShallowConvNet, FBCSP",
        "Implemented; FBCSP grid and filtering of already-epoched samples are choices",
        "PARTIAL",
    ),
    (
        "Cross-subject",
        "5 train subjects, 3 validation subjects, target official test set; 10 repeats",
        "Implemented in runner, but not included in this completed run",
        "NOT RUN",
    ),
)


def _read_summary(
    summary_path: Path, fold_scores_path: Path
) -> dict[str, dict[str, float]]:
    with summary_path.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    selected = {
        row["model"]: row
        for row in rows
        if row["analysis"] == "within"
    }
    missing = set(MODEL_ORDER) - set(selected)
    if missing:
        raise ValueError(f"Run summary is missing models: {sorted(missing)}")
    subject_scores: dict[str, dict[str, list[float]]] = {
        model: {} for model in MODEL_ORDER
    }
    with fold_scores_path.open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["analysis"] != "within" or row["model"] not in subject_scores:
                continue
            subject_scores[row["model"]].setdefault(row["subject"], []).append(
                float(row["accuracy"])
            )

    scores = {}
    for model in MODEL_ORDER:
        per_subject = subject_scores[model]
        expected_subjects = int(selected[model]["subjects_or_targets"])
        if len(per_subject) != expected_subjects:
            raise ValueError(f"Unexpected subject count for {model}")
        if any(len(values) != 4 for values in per_subject.values()):
            raise ValueError(f"Expected four within-subject folds for {model}")
        subject_means = np.asarray(
            [np.mean(values) for values in per_subject.values()], dtype=float
        )
        scores[model] = {
            "accuracy": float(np.mean(subject_means)),
            "two_se": float(
                2 * np.std(subject_means, ddof=1) / np.sqrt(subject_means.size)
            ),
            "folds": int(selected[model]["folds"]),
            "subjects": int(subject_means.size),
        }
    return scores


def _write_comparison_csv(path: Path, scores: dict[str, dict[str, float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "model",
                "paper_figure3_accuracy_estimate",
                "our_accuracy",
                "our_2se_across_subjects",
                "difference_percentage_points",
                "our_fold_count",
                "our_subject_count",
            ),
        )
        writer.writeheader()
        for name in MODEL_ORDER:
            ours = scores[name]["accuracy"]
            paper = PAPER_FIGURE_ESTIMATES[name]
            writer.writerow(
                {
                    "model": name,
                    "paper_figure3_accuracy_estimate": paper,
                    "our_accuracy": ours,
                    "our_2se_across_subjects": scores[name]["two_se"],
                    "difference_percentage_points": round((ours - paper) * 100, 2),
                    "our_fold_count": scores[name]["folds"],
                    "our_subject_count": scores[name]["subjects"],
                }
            )


def _plot_accuracy(path: Path, scores: dict[str, dict[str, float]]) -> None:
    names = list(MODEL_ORDER)
    positions = np.arange(len(names))
    ours = np.asarray([scores[name]["accuracy"] for name in names])
    errors = np.asarray([scores[name]["two_se"] for name in names])
    paper = np.asarray([PAPER_FIGURE_ESTIMATES[name] for name in names])

    fig, ax = plt.subplots(figsize=(11, 6.5))
    bars = ax.barh(
        positions,
        ours,
        xerr=errors,
        color="#3478a8",
        edgecolor="white",
        capsize=4,
        label="Our within-subject run (mean +/- 2SE)",
        zorder=2,
    )
    ax.scatter(
        paper,
        positions,
        marker="D",
        s=64,
        color="#d97706",
        edgecolor="white",
        linewidth=0.7,
        label="Paper Fig. 3 (visual estimate)",
        zorder=4,
    )
    for bar, value, paper_value in zip(bars, ours, paper):
        ax.text(
            value + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            fontsize=9,
            color="#1f2937",
        )
        ax.text(
            paper_value,
            bar.get_y() + bar.get_height() / 2 + 0.19,
            f"~{paper_value:.2f}",
            ha="center",
            va="center",
            fontsize=8,
            color="#9a4f00",
        )

    ax.set_yticks(positions, names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Classification accuracy")
    ax.set_title("Within-subject SMR: our run vs. Lawhern et al. (2018), Fig. 3")
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
    ax.legend(loc="lower right", frameon=True)
    fig.text(
        0.5,
        0.015,
        "Paper values are approximate visual readings, not tabled exact results. "
        "Our error bars show 2SE across 9 subject means (4 folds averaged per subject).",
        ha="center",
        fontsize=8.5,
        color="#4b5563",
    )
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_alignment(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(15, 8.5))
    ax.axis("off")
    status_colors = {
        "SAME": "#d9ead3",
        "PARTIAL": "#fff2cc",
        "NOT RUN": "#e6e6e6",
    }
    cell_text = [list(row) for row in ALIGNMENT_ROWS]
    table = ax.table(
        cellText=cell_text,
        colLabels=("Stage", "Paper", "Our implementation", "Status"),
        colWidths=(0.16, 0.36, 0.38, 0.10),
        cellLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 2.15)
    for (row_index, column_index), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if row_index == 0:
            cell.set_facecolor("#1f4e79")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        else:
            status = ALIGNMENT_ROWS[row_index - 1][3]
            cell.set_facecolor(
                status_colors[status] if column_index == 3 else "white"
            )
            if column_index == 3:
                cell.get_text().set_weight("bold")
                cell.get_text().set_ha("center")
    ax.set_title(
        "Protocol alignment with Lawhern et al. (2018), SMR analysis",
        fontsize=15,
        weight="bold",
        pad=22,
    )
    fig.text(
        0.5,
        0.035,
        "SAME = directly specified and followed; PARTIAL = method aligned but "
        "includes an undocumented choice; NOT RUN = not in this completed run.",
        ha="center",
        fontsize=9,
        color="#4b5563",
    )
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _write_report(
    path: Path,
    run_dir: Path,
    state: dict,
    scores: dict[str, dict[str, float]],
) -> None:
    table_rows = []
    for name in MODEL_ORDER:
        ours = scores[name]["accuracy"]
        paper = PAPER_FIGURE_ESTIMATES[name]
        delta = (ours - paper) * 100
        table_rows.append(
            f"| {name} | ~{paper:.2f} | {ours:.3f} | "
            f"{delta:+.1f} puan | {scores[name]['folds']} |"
        )

    alignment = [
        f"| {stage} | {paper} | {ours} | **{status}** |"
        for stage, paper, ours, status in ALIGNMENT_ROWS
    ]
    report = f"""# Makale ve deney karşılaştırması

## Sonuç grafikleri

- [Doğruluk karşılaştırma grafiği](figures/accuracy_comparison.png)
- [Protokol aşamaları uyum tablosu](figures/protocol_alignment.png)
- [Makale tahmini ve deney skorları CSV](paper_comparison.csv)

Deney klasörü: `{run_dir.name}`. Durum: **{state['status']}**.
Bu koşu denek-içi analizde 9 denek, 4 fold ve 5 modelden oluşur.

## Sonuçlar

Makalenin Şekil 3'ünde sayısal sonuç tablosu yoktur; makale değerleri grafikten
yaklaşık görsel okumalardır. Bu yüzden `~` ile gösterilmiştir ve puan farkları
kesin replikasyon farkı olarak yorumlanmamalıdır.

| Model | Makale Şekil 3 yaklaşık doğruluk | Bizim doğruluk | Bizim - makale | Fold |
|---|---:|---:|---:|---:|
{chr(10).join(table_rows)}

Grafikteki deney hata çubukları, her deneğin dört fold doğruluğu önce
ortalandıktan sonra dokuz denek üzerinden hesaplanan 2 standart hatayı (2SE)
gösterir. Makaledeki şeklin hata çubukları da 2SE olarak tanımlanmıştır;
ancak özgün fold sınırları bilinmediğinden birebir istatistiksel eşdeğerlik
iddiası yapmıyoruz. Bu rapor anlamlılık testi sonucu değildir.

## Hangi aşamalar aynı, hangileri bizim seçimimiz?

| Aşama | Makaledeki yöntem | Bu çalışmadaki uygulama | Durum |
|---|---|---|---|
{chr(10).join(alignment)}

## Önemli yorum

- En yakın sonuç FBCSP'de; EEGNet ve ShallowConvNet sonuçları makale grafiğine
  birkaç yüzde puan uzakta. DeepConvNet belirgin düşük ve ayrıca incelenmeye
  değer.
- Dört bloğun sınırları makalede tanımlanmamış. Bu deney, 288 denemeyi kayıt
  sırasıyla dört ardışık 72'lik bloğa bölüyor; başka sınırlar başka skor
  üretebilir.
- EMA epsilonu (`1e-4`), batch size (`16`), rastgele tohum ve FBCSP
  regularizasyon aralığı makalede belirtilmediği için açık uygulama
  tercihleridir.
- FBCSP kodu dokuz alt-bant filtresini çıkarılmış epoch'lara uygular; sürekli
  kayıt üzerinde filtreleme ile filtre kenar davranışı farklı olabilir.
- Denekler-arası 90 tekrar protokolü çalıştırıcıda uygulanmıştır fakat bu
  tamamlanmış denek-içi koşunun sonuçlarına dahil değildir.
- Paylaşılan `src/data.py` eski proje-özel hattır; bu sonuçları üreten kaynak
  `src/paper_smr.py` olmuştur.

## Kaynak

Lawhern et al., *EEGNet: a compact convolutional neural network for EEG-based
brain-computer interfaces*, J. Neural Eng. 15 (2018) 056013. SMR preprocessing
and EEGNet are described in journal pages 4-5; analysis protocol and Figure 3
in journal pages 7-8.
"""
    path.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    if not run_dir.is_relative_to(RESULTS_DIR.resolve()):
        raise ValueError("run directory must be inside results/paper_smr")
    state_path = run_dir / "run_state.json"
    summary_path = run_dir / "summary.csv"
    fold_scores_path = run_dir / "fold_scores.csv"
    if not state_path.is_file() or not summary_path.is_file() or not fold_scores_path.is_file():
        raise FileNotFoundError(
            "Run must contain run_state.json, summary.csv, and fold_scores.csv"
        )

    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state["status"] != "complete" or "within" not in state["analysis"]:
        raise ValueError("The selected run must be complete and include within analysis")

    scores = _read_summary(summary_path, fold_scores_path)
    figures_dir = run_dir / "figures"
    figures_dir.mkdir(exist_ok=True)
    _write_comparison_csv(run_dir / "paper_comparison.csv", scores)
    _plot_accuracy(figures_dir / "accuracy_comparison.png", scores)
    _plot_alignment(figures_dir / "protocol_alignment.png")
    _write_report(run_dir / "paper_comparison.md", run_dir, state, scores)
    print(f"Generated paper comparison in {run_dir}")


if __name__ == "__main__":
    main()
