"""Steps 3.4-3.6: raw EEG, class/artifact counts, and a timing check.

No classifier is trained. No trial is deleted. Session E is counted only.
The PSD and the mu-band time course use subject 1, session T.

Run from the project root:

    python notebooks/04_signal_figures.py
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
import mne
import numpy as np
import pandas as pd
from scipy.io import loadmat

from src.config import FIGURES_DIR, RESULTS_DIR, ensure_dirs
from src.data_loading import (
    align_mat_runs_to_moabb,
    create_dataset,
    inspect_mat_runs,
    load_session_mat,
    moabb_session_report,
)

CLASS_NAMES = {1: "left hand", 2: "right hand", 3: "feet", 4: "tongue"}
CLASS_ORDER = ["left hand", "right hand", "feet", "tongue"]
PSD_PICKS = ["C3", "Cz", "C4"]
MU_PICKS = ["C3", "C4"]
# 0.5-2.5 s after the cue, with the cue at STI + 2 s.
PSD_TMIN = 2.5
PSD_TMAX = 4.5
DPI = 200


def _subject_data(dataset, subject: int):
    data = dataset.get_data(subjects=[subject])
    if subject in data:
        return data[subject]
    if str(subject) in data:
        return data[str(subject)]
    raise KeyError(f"Subject {subject} not in {list(data)}")


def _artifact_samples(raw) -> set[int]:
    """0-based STI samples whose trials carry a bnci_artifact annotation.

    MOABB places that annotation 2 s after the STI sample.
    """
    marked = set()
    sfreq = float(raw.info["sfreq"])
    for onset, _duration, description in zip(
        raw.annotations.onset,
        raw.annotations.duration,
        raw.annotations.description,
    ):
        if str(description) != "bnci_artifact":
            continue
        marked.add(int(round((float(onset) - 2.0) * sfreq)))
    return marked


def _events(raw) -> np.ndarray:
    return mne.find_events(raw, stim_channel="STI", verbose="error")


def _choose_segment(events: np.ndarray, artifact_samples: set[int], sfreq: float) -> tuple[float, float]:
    """A 12 s window with an artifact trial and at least one other trial."""
    times = events[:, 0] / sfreq
    artifact_times = [sample / sfreq for sample in events[:, 0] if int(sample) in artifact_samples]
    width = 12.0
    for art_t in artifact_times:
        start = max(0.0, art_t - 1.5)
        end = start + width
        inside = (times >= start) & (times < end - 1.0)
        if int(inside.sum()) >= 2:
            return float(start), float(end)
    start = max(0.0, float(times[0]) - 1.0)
    return start, start + width


def plot_raw_segment(raw, out: Path) -> dict:
    events = _events(raw)
    sfreq = float(raw.info["sfreq"])
    artifact_samples = _artifact_samples(raw)
    start, end = _choose_segment(events, artifact_samples, sfreq)
    picks = ["C3", "Cz", "C4", "EOG1"]
    data = raw.get_data(picks=picks) * 1e6
    i0 = int(round(start * sfreq))
    i1 = int(round(end * sfreq))
    time = np.arange(i0, i1) / sfreq

    fig, axes = plt.subplots(len(picks), 1, figsize=(11, 8), sharex=True)
    visible = [
        (int(sample), int(code))
        for sample, _prev, code in events
        if start <= sample / sfreq <= end
    ]
    for ax, series, name in zip(axes, data, picks):
        ax.plot(time, series[i0:i1], color="#1f4e79", linewidth=0.8)
        for sample, code in visible:
            trial_t = sample / sfreq
            cue_t = trial_t + 2.0
            flagged = sample in artifact_samples
            if flagged and start <= trial_t <= end:
                ax.axvspan(trial_t, min(end, trial_t + 6.0), color="#f4c7c3", zorder=0)
            if start <= trial_t <= end:
                ax.axvline(trial_t, color="black", linestyle="--", linewidth=0.9)
            if start <= cue_t <= end:
                ax.axvline(cue_t, color="#c0392b", linestyle="-", linewidth=0.9)
        ax.set_ylabel(f"{name}\n(µV)")
        ax.grid(True, axis="x", alpha=0.3)
    for sample, code in visible:
        cue_t = sample / sfreq + 2.0
        if start <= cue_t <= end:
            label = CLASS_NAMES.get(code, str(code))
            if sample in artifact_samples:
                label += " (artifact)"
            axes[0].text(cue_t, axes[0].get_ylim()[1], label, rotation=90, va="top", ha="right", fontsize=8)
    axes[-1].set_xlabel("Time (s)")
    axes[0].set_title(
        "Subject 1, session T, first motor-imagery run — raw EEG\n"
        "Black dashed: trial start (STI). Red: cue onset (STI + 2 s). "
        "Pink span: trial flagged bnci_artifact."
    )
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    described = []
    for sample, code in visible:
        described.append(
            {
                "sti_s": round(sample / sfreq, 3),
                "cue_s": round(sample / sfreq + 2.0, 3),
                "class": CLASS_NAMES.get(code, str(code)),
                "artifact": sample in artifact_samples,
            }
        )
    return {"start": start, "end": end, "trials": described, "path": str(out)}


def _mat_class_artifact_row(path: Path, subject: int, session: str) -> dict:
    runs = load_session_mat(path)
    counts = {name: 0 for name in CLASS_ORDER}
    artifacts = {name: 0 for name in CLASS_ORDER}
    for run in runs:
        y = np.asarray(run.y).astype(float).ravel()
        art = np.asarray(run.artifacts).astype(float).ravel()
        classes = [str(item).strip() for item in np.atleast_1d(run.classes)]
        if y.size == 0:
            continue
        y = np.rint(y).astype(int)
        art = np.rint(art).astype(int) if art.size else np.zeros(y.size, dtype=int)
        for code, flag in zip(y, art):
            name = classes[int(code) - 1]
            counts[name] += 1
            if int(flag) != 0:
                artifacts[name] += 1
        del y, art
    del runs
    row = {"subject": subject, "session": session}
    for name, key in (
        ("left hand", "n_left_hand"),
        ("right hand", "n_right_hand"),
        ("feet", "n_feet"),
        ("tongue", "n_tongue"),
    ):
        row[key] = counts[name]
        row[key.replace("n_", "n_artifact_")] = artifacts[name]
    row["n_trials"] = sum(counts.values())
    row["n_artifacts"] = sum(artifacts.values())
    return row


def write_count_table(mat_dir: Path) -> pd.DataFrame:
    rows = []
    for subject in range(1, 10):
        for session in ("T", "E"):
            path = mat_dir / f"A{subject:02d}{session}.mat"
            rows.append(_mat_class_artifact_row(path, subject, session))
    table = pd.DataFrame(rows)
    out = RESULTS_DIR / "class_artifact_counts.csv"
    table.to_csv(out, index=False)
    return table


def plot_subject1_bars(table: pd.DataFrame) -> None:
    part = table[table["subject"] == 1]
    sessions = ["T", "E"]
    x = np.arange(len(CLASS_ORDER))
    width = 0.36
    count_keys = ["n_left_hand", "n_right_hand", "n_feet", "n_tongue"]
    art_keys = [
        "n_artifact_left_hand",
        "n_artifact_right_hand",
        "n_artifact_feet",
        "n_artifact_tongue",
    ]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for offset, session, color in ((-width / 2, "T", "#1f4e79"), (width / 2, "E", "#7f8c8d")):
        values = [int(part.loc[part["session"] == session, key].iloc[0]) for key in count_keys]
        ax.bar(x + offset, values, width, label=f"session {session}", color=color)
    ax.set_xticks(x, CLASS_ORDER)
    ax.set_ylabel("Trials")
    ax.set_title("Subject 1 — class counts per session (no trial removed)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution_subject1.png", dpi=DPI)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for offset, session, color in ((-width / 2, "T", "#a04000"), (width / 2, "E", "#b9770e")):
        values = [int(part.loc[part["session"] == session, key].iloc[0]) for key in art_keys]
        ax.bar(x + offset, values, width, label=f"session {session}", color=color)
    ax.set_xticks(x, CLASS_ORDER)
    ax.set_ylabel("Trials flagged as artifact")
    ax.set_title("Subject 1 — artifact flags per class and session")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "artifact_by_class_subject1.png", dpi=DPI)
    plt.close(fig)


def _epoch_runs(raws, picks, tmin, tmax):
    epochs = []
    n_artifact = {1: 0, 2: 0}
    n_kept = {1: 0, 2: 0}
    for raw in raws:
        events = _events(raw)
        wanted = np.isin(events[:, 2], [1, 2])
        events = events[wanted]
        marked = _artifact_samples(raw)
        for sample, code in zip(events[:, 0], events[:, 2]):
            n_kept[int(code)] += 1
            if int(sample) in marked:
                n_artifact[int(code)] += 1
        ep = mne.Epochs(
            raw,
            events,
            event_id={"left_hand": 1, "right_hand": 2},
            tmin=tmin,
            tmax=tmax,
            baseline=None,
            picks=picks,
            preload=True,
            reject_by_annotation=False,
            verbose="error",
        )
        epochs.append(ep)
    return mne.concatenate_epochs(epochs, verbose="error"), n_kept, n_artifact


def plot_psd(raws, out: Path) -> dict:
    epochs, n_kept, n_artifact = _epoch_runs(raws, PSD_PICKS, PSD_TMIN, PSD_TMAX)
    spectrum = epochs.compute_psd(method="welch", fmin=1.0, fmax=40.0, n_fft=250, verbose="error")
    freqs = spectrum.freqs
    # Volts^2/Hz -> microvolts^2/Hz.
    psd = spectrum.get_data() * 1e12
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    band_means = {}
    for ax, channel in zip(axes, PSD_PICKS):
        ch = PSD_PICKS.index(channel)
        ax.axvspan(8, 12, color="#d5f5e3", label="mu (8–12 Hz)")
        ax.axvspan(13, 30, color="#d6eaf8", label="beta (13–30 Hz)")
        for code, name, color in ((1, "left hand", "#1f4e79"), (2, "right hand", "#c0392b")):
            curve = psd[epochs.events[:, 2] == code, ch, :].mean(axis=0)
            ax.plot(freqs, curve, color=color, label=name, linewidth=1.2)
            mu = float(curve[(freqs >= 8) & (freqs <= 12)].mean())
            beta = float(curve[(freqs >= 13) & (freqs <= 30)].mean())
            band_means[f"{channel}_{name}_mu"] = mu
            band_means[f"{channel}_{name}_beta"] = beta
        ax.set_ylabel("PSD (µV²/Hz)")
        ax.set_title(channel)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Frequency (Hz)")
    fig.suptitle(
        "Subject 1, session T — PSD of left vs right hand\n"
        "Epochs 2.5–4.5 s after STI (0.5–2.5 s after the cue). Artifact trials kept."
    )
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return {"kept": n_kept, "artifact_included": n_artifact, "bands": band_means, "path": str(out)}


def plot_mu_timecourse(raws, out: Path) -> dict:
    filtered = []
    for raw in raws:
        copy = raw.copy().filter(8.0, 12.0, picks=MU_PICKS, verbose="error")
        filtered.append(copy)
    epochs, n_kept, n_artifact = _epoch_runs(filtered, MU_PICKS, 0.0, 6.0)
    envelope = epochs.apply_hilbert(envelope=True, verbose="error")
    power = envelope.get_data() ** 2 * 1e12
    times = epochs.times
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    curves = {}
    for ax, channel in zip(axes, MU_PICKS):
        ch = MU_PICKS.index(channel)
        for code, name, color in ((1, "left hand", "#1f4e79"), (2, "right hand", "#c0392b")):
            mean = power[epochs.events[:, 2] == code, ch, :].mean(axis=0)
            curves[f"{channel}_{name}"] = mean
            ax.plot(times, mean, color=color, label=name, linewidth=1.2)
        ax.axvline(2.0, color="black", linestyle="--", linewidth=1.0, label="cue (STI + 2 s)")
        ax.axvspan(2.0, 6.0, color="#fdebd0", alpha=0.5, zorder=0)
        ax.set_ylabel("Mu power (µV²)")
        ax.set_title(channel)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Time after trial start / STI (s)")
    fig.suptitle(
        "Subject 1, session T — 8–12 Hz power, averaged over trials\n"
        "Shaded region is 2–6 s after STI. Artifact trials kept."
    )
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)

    pre = (times >= 0.5) & (times <= 1.5)
    post = (times >= 2.5) & (times <= 4.5)
    comparison = {}
    for key, mean in curves.items():
        pre_mean = float(mean[pre].mean())
        post_mean = float(mean[post].mean())
        after_cue = times >= 2.0
        trough_t = float(times[after_cue][int(np.argmin(mean[after_cue]))])
        comparison[key] = {
            "pre_0.5_1.5": pre_mean,
            "post_2.5_4.5": post_mean,
            "post_over_pre": post_mean / pre_mean if pre_mean else None,
            "trough_after_cue_s": trough_t,
        }
    return {
        "kept": n_kept,
        "artifact_included": n_artifact,
        "comparison": comparison,
        "path": str(out),
    }


def check_subject4_alignment(dataset) -> None:
    """Show that A04T is not forced to the subject-1 run numbers."""
    report = moabb_session_report(dataset, subject=4)
    mat_dir = ROOT / "data" / "mne_data" / "MNE-bnci-data" / "~bci" / "database" / "001-2014"
    for letter, filename in (("T", "A04T.mat"), ("E", "A04E.mat")):
        mat_runs = inspect_mat_runs(mat_dir / filename)
        moabb_runs = next(
            session["runs"]
            for session in report["sessions"].values()
            if session["letter"] == letter
        )
        align_mat_runs_to_moabb(mat_runs, moabb_runs)
        pairs = [
            f"{run['original_run']}->{run['moabb_run'] or '-'}"
            for run in mat_runs
        ]
        print(f"A04{letter} alignment: {', '.join(pairs)}")
    del report


def main() -> None:
    ensure_dirs()
    mat_dir = ROOT / "data" / "mne_data" / "MNE-bnci-data" / "~bci" / "database" / "001-2014"
    table = write_count_table(mat_dir)
    plot_subject1_bars(table)
    print(table[table["subject"] == 1].to_string(index=False))

    dataset = create_dataset()
    subject = _subject_data(dataset, 1)
    train = subject["0train"]
    raws = [train[key] for key in train]
    segment = plot_raw_segment(raws[0], FIGURES_DIR / "raw_eeg_subject1.png")
    print("RAW_SEGMENT", segment["start"], segment["end"])
    for trial in segment["trials"]:
        print(" ", trial)
    psd = plot_psd(raws, FIGURES_DIR / "psd_left_right_subject1.png")
    print("PSD_KEPT", psd["kept"], "ARTIFACTS_INCLUDED", psd["artifact_included"])
    for key, value in psd["bands"].items():
        print(f"  {key}: {value:.4f}")
    timing = plot_mu_timecourse(raws, FIGURES_DIR / "mu_power_timecourse_subject1.png")
    print("MU_KEPT", timing["kept"], "ARTIFACTS_INCLUDED", timing["artifact_included"])
    for key, value in timing["comparison"].items():
        print(
            f"  {key}: pre={value['pre_0.5_1.5']:.3f} post={value['post_2.5_4.5']:.3f} "
            f"ratio={value['post_over_pre']:.3f} trough_after_cue={value['trough_after_cue_s']:.3f}s"
        )
    del subject, train, raws
    check_subject4_alignment(dataset)


if __name__ == "__main__":
    main()
