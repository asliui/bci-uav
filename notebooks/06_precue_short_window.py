"""Pre-cue check on [0.0, 1.0] s for subjects 7 and 9.

Same zero-phase 8-30 Hz CSP(6)+LDA pipeline as the timing diagnostic.
200 label permutations. Session T only. No trial is removed.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mne
import numpy as np

mne.set_log_level("ERROR")

SPEC = importlib.util.spec_from_file_location(
    "timing_diagnostic",
    ROOT / "notebooks" / "05_timing_diagnostic.py",
)
timing = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(timing)

N_PERM = 200
WINDOW = (0.0, 1.0)


def permutation_test(x: np.ndarray, y: np.ndarray, observed: float) -> dict:
    rng = np.random.RandomState(timing.RANDOM_SEED)
    means = np.empty(N_PERM, dtype=float)
    for index in range(N_PERM):
        shuffled = rng.permutation(y)
        means[index] = float(timing.cv_scores(x, shuffled).mean())
        if (index + 1) % 40 == 0:
            print(f"    permutation {index + 1}/{N_PERM}", flush=True)
    n_ge = int(np.sum(means >= observed - 1e-12))
    return {
        "perm_mean": float(means.mean()),
        "perm_std": float(means.std(ddof=1)),
        "perm_n_ge_observed": n_ge,
        "perm_p": (1 + n_ge) / (1 + N_PERM),
    }


def main() -> None:
    for subject in (7, 9):
        path = timing.bnci_copy(subject, "T")
        x, y, times, n_flagged = timing.load_filtered_epochs(path, tmax=6.0)
        window = timing._window(x, times, WINDOW)
        print(
            f"SUBJECT {subject} window={WINDOW} samples={window.shape[-1]} "
            f"epochs={len(y)} flagged_kept={n_flagged}",
            flush=True,
        )
        for task, chance in (("4class", 0.25), ("left_right", 0.50)):
            result = timing.evaluate_task(window, y, task, chance, permute=False)
            perm = permutation_test(
                window if task == "4class" else window[np.isin(y, [1, 2])],
                y if task == "4class" else y[np.isin(y, [1, 2])],
                result["mean_accuracy"],
            )
            print(
                f"  {task}: acc={result['mean_accuracy']:.4f} "
                f"std={result['std_accuracy']:.4f} "
                f"perm_mean={perm['perm_mean']:.4f} "
                f"perm_std={perm['perm_std']:.4f} "
                f"n_ge={perm['perm_n_ge_observed']} p={perm['perm_p']:.4f}",
                flush=True,
            )
        del x, y, window


if __name__ == "__main__":
    main()
