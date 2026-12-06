"""Check A (which file MOABB reads) and check B (pre-cue vs post-cue CSP).

No trial is deleted. Session E is not used for the classifier or the ERD
figure. CSP is fitted only on the training indices of each fold.

Run from the project root:

    python notebooks/05_timing_diagnostic.py
"""

from __future__ import annotations

import hashlib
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
from mne.decoding import CSP
from mne.filter import create_filter
from scipy.ndimage import uniform_filter1d
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import FIGURES_DIR, RANDOM_SEED, RESULTS_DIR, ensure_dirs
from src.data_loading import create_dataset, load_session_mat


EEG_NAMES = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2",
    "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz",
]
SFREQ = 250.0
N_CSP = 6
N_SPLITS = 5
N_PERM = 50
PRE = (0.0, 2.0)
POST = (2.5, 4.5)
BASELINE = (0.5, 1.5)
SMOOTH_S = 0.25
DPI = 200


def _source_label(path: Path) -> str:
    text = str(path).replace("\\", "/")
    if "/NEMAR/" in text:
        return "NEMAR"
    if "/MNE-bnci-data/" in text:
        return "BNCI"
    return "other"


def resolved_session_paths(dataset) -> list[dict]:
    """Paths ``_load_data_001_2014`` passes to ``loadmat`` under the active store.

    ``get_data`` wraps the load in ``active_sourcedata_store``. Asking for
    filenames only still calls ``data_dl``, which is the function that chooses
    the file, and it does not convert the recordings.
    """
    from moabb.datasets.bnci.bnci_2014 import _load_data_001_2014
    from moabb.datasets.download import active_sourcedata_store
    from moabb.utils import get_download_provider

    provider = get_download_provider()
    store = dataset._sourcedata_store()
    rows = []
    with active_sourcedata_store(store):
        for subject in range(1, 10):
            paths = _load_data_001_2014(
                subject,
                path=None,
                force_update=False,
                update_path=False,
                only_filenames=True,
                artifact_handling="annotate",
                verbose="error",
            )
            for path in paths:
                file_path = Path(str(path))
                letter = "T" if file_path.name.endswith("T.mat") else "E"
                rows.append(
                    {
                        "subject": subject,
                        "session": letter,
                        "path": str(file_path),
                        "source": _source_label(file_path),
                        "exists": file_path.is_file(),
                        "provider": provider,
                        "store": str(store),
                    }
                )
    return rows


def _session_signature(path: Path) -> dict:
    """Shape, rate, trial indices, class counts, artifact flags, EEG checksum."""
    runs = load_session_mat(path)
    trial_all = []
    y_all = []
    art_all = []
    shapes = []
    rates = []
    digest = hashlib.sha256()
    for run in runs:
        x = np.asarray(run.X)
        trial = np.asarray(run.trial).astype(int).ravel()
        y = np.asarray(run.y).astype(int).ravel()
        art = np.asarray(run.artifacts).astype(int).ravel()
        shapes.append(tuple(int(v) for v in x.shape))
        rates.append(float(np.asarray(run.fs).ravel()[0]))
        if y.size:
            trial_all.append(trial)
            y_all.append(y)
            art_all.append(art)
        eeg = np.ascontiguousarray(x[:, :22], dtype=np.float64)
        digest.update(eeg.tobytes())
        del x, eeg
    trials = np.concatenate(trial_all) if trial_all else np.array([], dtype=int)
    labels = np.concatenate(y_all) if y_all else np.array([], dtype=int)
    flags = np.concatenate(art_all) if art_all else np.array([], dtype=int)
    counts = {code: int(np.sum(labels == code)) for code in (1, 2, 3, 4)}
    return {
        "n_runs": len(runs),
        "shapes": shapes,
        "sfreq": rates,
        "trial_first5": trials[:5].tolist(),
        "trial_last5": trials[-5:].tolist(),
        "class_counts": counts,
        "n_artifacts": int(np.count_nonzero(flags)) if flags.size else 0,
        "artifact_sum_by_class": {
            code: int(np.sum(flags[labels == code])) for code in (1, 2, 3, 4)
        },
        "eeg_sha256": digest.hexdigest(),
    }


def compare_with_bnci(read_path: Path, bnci_path: Path) -> dict:
    read_sig = _session_signature(read_path)
    bnci_sig = _session_signature(bnci_path)
    identical = read_sig == bnci_sig
    return {"identical": identical, "read": read_sig, "bnci": bnci_sig}


def _events_from_run(run) -> np.ndarray:
    trial = np.asarray(run.trial).astype(int).ravel()
    y = np.rint(np.asarray(run.y).astype(float)).astype(int).ravel()
    if trial.size == 0 or y.size == 0:
        return np.empty((0, 3), dtype=int)
    return np.column_stack(
        [trial - 1, np.zeros(trial.size, dtype=int), y]
    )


def load_filtered_epochs(path: Path, tmax: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Band-pass each continuous motor-imagery run, then epoch relative to STI.

    Returns X (n_epochs, 22, n_times) in volts, y, the time vector, and the
    number of non-zero artifact flags kept. Runs with an empty ``trial``
    array are not class trials; they are skipped rather than deleted.
    """
    runs = load_session_mat(path)
    chunks = []
    labels = []
    n_flagged = 0
    times = None
    info = mne.create_info(EEG_NAMES, SFREQ, ch_types="eeg")
    for run in runs:
        events = _events_from_run(run)
        if len(events) == 0:
            continue
        art = np.asarray(run.artifacts).astype(int).ravel()
        n_flagged += int(np.count_nonzero(art))
        eeg = np.ascontiguousarray(np.asarray(run.X, dtype=np.float64)[:, :22].T * 1e-6)
        raw = mne.io.RawArray(eeg, info, verbose="error")
        raw.filter(
            8.0,
            30.0,
            method="fir",
            phase="zero",
            fir_design="firwin",
            verbose="error",
        )
        last_needed = int(events[:, 0].max()) + int(round(tmax * SFREQ))
        if last_needed >= raw.n_times:
            raise RuntimeError(
                f"{path.name}: trial sample {int(events[:, 0].max())} "
                f"does not leave {tmax} s inside the run ({raw.n_times} samples)."
            )
        epochs = mne.Epochs(
            raw,
            events,
            tmin=0.0,
            tmax=tmax,
            baseline=None,
            preload=True,
            reject_by_annotation=False,
            proj=False,
            verbose="error",
        )
        if len(epochs) != len(events):
            raise RuntimeError(
                f"{path.name}: epochs kept {len(epochs)} of {len(events)} trials."
            )
        chunks.append(epochs.get_data(copy=False))
        labels.append(epochs.events[:, 2].copy())
        times = epochs.times.copy()
        del raw, epochs, eeg
    if not chunks or times is None:
        raise RuntimeError(f"{path.name}: no class trials.")
    return np.concatenate(chunks, axis=0), np.concatenate(labels), times, n_flagged


def _window(x: np.ndarray, times: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
    keep = (times >= bounds[0]) & (times <= bounds[1])
    return x[:, :, keep]


def _pipeline() -> Pipeline:
    # log=True is the usual CSP feature (log band power). The covariance
    # uses MNE's default reg=None. Both steps see only the training fold
    # because the pipeline is fit on train indices.
    return Pipeline(
        [
            (
                "csp",
                CSP(
                    n_components=N_CSP,
                    reg=None,
                    log=True,
                    component_order="mutual_info",
                ),
            ),
            ("lda", LinearDiscriminantAnalysis()),
        ]
    )


def cv_scores(x: np.ndarray, y: np.ndarray, seed: int = RANDOM_SEED) -> np.ndarray:
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    scores = []
    for train, test in cv.split(np.zeros(len(y)), y):
        model = _pipeline()
        model.fit(x[train], y[train])
        scores.append(float(model.score(x[test], y[test])))
    return np.asarray(scores, dtype=float)


def permutation_means(x: np.ndarray, y: np.ndarray, observed: float) -> dict:
    rng = np.random.RandomState(RANDOM_SEED)
    means = np.empty(N_PERM, dtype=float)
    for index in range(N_PERM):
        shuffled = rng.permutation(y)
        means[index] = float(cv_scores(x, shuffled).mean())
        if (index + 1) % 10 == 0:
            print(f"    permutation {index + 1}/{N_PERM}", flush=True)
    n_ge = int(np.sum(means >= observed))
    return {
        "perm_mean": float(means.mean()),
        "perm_std": float(means.std(ddof=1)),
        "perm_n_ge_observed": n_ge,
        "perm_p": (1 + n_ge) / (1 + N_PERM),
    }


def evaluate_task(x: np.ndarray, y: np.ndarray, task: str, chance: float, permute: bool) -> dict:
    if task == "left_right":
        keep = np.isin(y, [1, 2])
        x = x[keep]
        y = y[keep]
    scores = cv_scores(x, y)
    row = {
        "task": task,
        "n_trials": int(len(y)),
        "mean_accuracy": float(scores.mean()),
        "std_accuracy": float(scores.std(ddof=1)),
        "chance": chance,
        "fold_scores": scores.tolist(),
    }
    if permute:
        print(f"    permuting {task}", flush=True)
        row.update(permutation_means(x, y, row["mean_accuracy"]))
    else:
        row.update(
            {
                "perm_mean": np.nan,
                "perm_std": np.nan,
                "perm_n_ge_observed": np.nan,
                "perm_p": np.nan,
            }
        )
    return row


def plot_erd(x: np.ndarray, y: np.ndarray, times: np.ndarray, out: Path) -> None:
    """Percent power change in 8-30 Hz versus the [0.5, 1.5] s baseline."""
    width = max(1, int(round(SMOOTH_S * SFREQ)))
    base = (times >= BASELINE[0]) & (times <= BASELINE[1])

    def curve(channel: int, code: int) -> np.ndarray:
        power = (x[y == code, channel, :] ** 2).mean(axis=0)
        smooth = uniform_filter1d(power, size=width, mode="nearest")
        reference = float(smooth[base].mean())
        return (smooth - reference) / reference * 100.0

    c3, c4 = EEG_NAMES.index("C3"), EEG_NAMES.index("C4")
    c3_left, c3_right = curve(c3, 1), curve(c3, 2)
    c4_left, c4_right = curve(c4, 1), curve(c4, 2)
    # Class difference of the C4-C3 contrast.
    lateral = (c4_right - c3_right) - (c4_left - c3_left)

    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    panels = (
        (axes[0], c3_left, c3_right, "C3"),
        (axes[1], c4_left, c4_right, "C4"),
    )
    for ax, left, right, name in panels:
        ax.axvspan(0.5, 1.5, color="#fdebd0", zorder=0, label="baseline 0.5–1.5 s")
        ax.axvline(2.0, color="black", linestyle="--", linewidth=1.0, label="cue (STI + 2 s)")
        ax.axhline(0.0, color="#7f8c8d", linewidth=0.8)
        ax.plot(times, left, color="#1f4e79", label="left hand", linewidth=1.2)
        ax.plot(times, right, color="#c0392b", label="right hand", linewidth=1.2)
        ax.set_ylabel("Power change (%)")
        ax.set_title(name)
        ax.legend(loc="upper right", fontsize=8)
    axes[2].axvspan(0.5, 1.5, color="#fdebd0", zorder=0)
    axes[2].axvline(2.0, color="black", linestyle="--", linewidth=1.0)
    axes[2].axhline(0.0, color="#7f8c8d", linewidth=0.8)
    axes[2].plot(times, lateral, color="#1a5276", linewidth=1.2)
    axes[2].set_ylabel("Percent points")
    axes[2].set_title("Lateralization: (C4 − C3)_right − (C4 − C3)_left")
    axes[2].set_xlabel("Time after trial start / STI (s)")
    fig.suptitle(
        "Subject 1, session T — 8–30 Hz ERD/ERS, artifact trials kept\n"
        "Percent change vs 0.5–1.5 s. Curves use a 0.25 s moving average."
    )
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def bnci_copy(subject: int, session: str) -> Path:
    name = f"A{subject:02d}{session}.mat"
    return (
        ROOT
        / "data"
        / "mne_data"
        / "MNE-bnci-data"
        / "~bci"
        / "database"
        / "001-2014"
        / name
    )


def main() -> None:
    ensure_dirs()
    dataset = create_dataset()
    print("CHECK A", flush=True)
    rows = resolved_session_paths(dataset)
    for row in rows:
        print(
            f"  subject {row['subject']} session {row['session']}: "
            f"{row['source']} exists={row['exists']} {row['path']}",
            flush=True,
        )
    print(f"  provider={rows[0]['provider']} store={rows[0]['store']}", flush=True)
    nemar_root = ROOT / "data" / "mne_data" / "NEMAR" / "nm000139" / "sourcedata"
    for row in rows:
        if row["source"] == "NEMAR":
            other = bnci_copy(row["subject"], row["session"])
            print(f"  READ_FROM_NEMAR comparing with {other}", flush=True)
            result = compare_with_bnci(Path(row["path"]), other)
            print("  identical", result["identical"], flush=True)
            print("  READ", result["read"], flush=True)
            print("  BNCI", result["bnci"], flush=True)
            continue
        duplicate = nemar_root / f"A{row['subject']:02d}{row['session']}.mat"
        if not duplicate.is_file():
            continue
        print(f"  on-disk NEMAR copy not selected by the loader: {duplicate.name}", flush=True)
        result = compare_with_bnci(duplicate, Path(row["path"]))
        print(
            "  identical_to_bnci_copy",
            result["identical"],
            "eeg_sha256",
            result["read"]["eeg_sha256"],
            result["bnci"]["eeg_sha256"],
            flush=True,
        )
        if not result["identical"]:
            print("  NEMAR", result["read"], flush=True)
            print("  BNCI", result["bnci"], flush=True)

    kernel = create_filter(
        None,
        SFREQ,
        l_freq=8.0,
        h_freq=30.0,
        method="fir",
        phase="zero",
        fir_design="firwin",
        verbose="error",
    )
    print(
        f"CHECK B filter kernel taps={len(kernel)} "
        f"duration_s={(len(kernel) - 1) / SFREQ:.3f} phase=zero",
        flush=True,
    )

    table_rows = []
    out_csv = RESULTS_DIR / "timing_diagnostic.csv"
    for subject in range(1, 10):
        path = bnci_copy(subject, "T")
        # The classifier uses the file the resolver returned for session T.
        resolved = next(
            row["path"] for row in rows if row["subject"] == subject and row["session"] == "T"
        )
        if Path(resolved) != path:
            path = Path(resolved)
        print(f"SUBJECT {subject} {path}", flush=True)
        x, y, times, n_flagged = load_filtered_epochs(path, tmax=6.0)
        print(
            f"  epochs={len(y)} flagged_kept={n_flagged} "
            f"times={times[0]:.3f}..{times[-1]:.3f} n_times={len(times)}",
            flush=True,
        )
        if subject == 1:
            plot_erd(x, y, times, FIGURES_DIR / "erd_lateralization_subject1.png")
            print("  saved ERD figure", flush=True)
        windows = {
            "pre_cue_0.0_2.0": _window(x, times, PRE),
            "post_cue_2.5_4.5": _window(x, times, POST),
        }
        for window_name, window in windows.items():
            for task, chance in (("4class", 0.25), ("left_right", 0.50)):
                permute = window_name.startswith("pre_cue")
                print(f"  {window_name} {task}", flush=True)
                result = evaluate_task(window, y, task, chance, permute)
                print(
                    f"    acc={result['mean_accuracy']:.4f} "
                    f"std={result['std_accuracy']:.4f} folds={result['fold_scores']}",
                    flush=True,
                )
                table_rows.append(
                    {
                        "subject": subject,
                        "session": "T",
                        "window": window_name,
                        "task": task,
                        "n_trials": result["n_trials"],
                        "n_artifact_flags_in_session": n_flagged,
                        "mean_accuracy": result["mean_accuracy"],
                        "std_accuracy": result["std_accuracy"],
                        "chance": chance,
                        "n_splits": N_SPLITS,
                        "csp_components": N_CSP,
                        "perm_n": N_PERM if permute else 0,
                        "perm_mean": result["perm_mean"],
                        "perm_std": result["perm_std"],
                        "perm_n_ge_observed": result["perm_n_ge_observed"],
                        "perm_p": result["perm_p"],
                    }
                )
        pd.DataFrame(table_rows).to_csv(out_csv, index=False)
        del x, y, times
    print(f"Saved {out_csv}", flush=True)


if __name__ == "__main__":
    main()
