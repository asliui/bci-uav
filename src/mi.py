"""Session-T features, fold-wise CSP/FBCSP, and the single T-to-E evaluation.

Every object that learns from labels is created inside the training fold
or, for the final evaluation, fit on session T and applied once to session E.
"""

from __future__ import annotations

import numpy as np
import mne
from mne.decoding import CSP
from mne.filter import create_filter
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import DATA_DIR, RANDOM_SEED
from src.data_loading import load_session_mat
from src.protocol import (
    CLASS_NAMES,
    EEG_NAMES,
    EPOCH_TMAX,
    EPOCH_TMIN,
    FBCSP_BANDS,
    FILTER,
    N_EXPECTED_TRIALS,
    N_SPLITS,
    SVM_C,
    USE_CAR,
    WIDE_BANDS,
    reg_value,
)

SFREQ = 250.0
mne.set_log_level("ERROR")


def mat_path(subject: int, session: str):
    """BNCI copy for one subject and one session letter."""
    if session not in ("T", "E"):
        raise ValueError(session)
    return (
        DATA_DIR
        / "mne_data"
        / "MNE-bnci-data"
        / "~bci"
        / "database"
        / "001-2014"
        / f"A{subject:02d}{session}.mat"
    )


def kernel_seconds(l_freq: float, h_freq: float) -> float:
    """Duration of the causal FIR. This is the run-start edge margin."""
    kernel = create_filter(
        None,
        SFREQ,
        l_freq=l_freq,
        h_freq=h_freq,
        method=FILTER["method"],
        phase=FILTER["phase"],
        fir_design=FILTER["fir_design"],
        verbose="error",
    )
    return (len(kernel) - 1) / SFREQ


def _events_and_artifacts(run):
    trial = np.asarray(run.trial).astype(int).ravel()
    y = np.rint(np.asarray(run.y).astype(float)).astype(int).ravel()
    art = np.asarray(run.artifacts).astype(int).ravel()
    if trial.size == 0 or y.size == 0:
        return np.empty((0, 3), dtype=int), np.empty(0, dtype=int)
    if art.size != y.size:
        raise RuntimeError("artifact flags and labels differ in length")
    events = np.column_stack([trial - 1, np.zeros(trial.size, dtype=int), y])
    return events, art


def load_band_epochs(subject: int, session: str, l_freq: float, h_freq: float):
    """Filter one continuous band, then epoch from 2.5 s to 5.5 s after STI.

    Returns X (n_epochs, 22, n_times) in volts, labels, artifact flags, the
    time vector, and the smallest gap between run start and the first sample
    of an epoch. A non-positive gap means that epoch still sits inside the
    filter startup; the trial is kept.
    """
    path = mat_path(subject, session)
    info = mne.create_info(EEG_NAMES, SFREQ, ch_types="eeg")
    chunks = []
    labels = []
    flags = []
    times = None
    min_gap = np.inf
    for run in load_session_mat(path):
        events, art = _events_and_artifacts(run)
        if len(events) == 0:
            continue
        eeg = np.ascontiguousarray(np.asarray(run.X, dtype=np.float64)[:, :22].T * 1e-6)
        raw = mne.io.RawArray(eeg, info.copy(), verbose="error")
        raw.filter(
            l_freq,
            h_freq,
            method=FILTER["method"],
            phase=FILTER["phase"],
            fir_design=FILTER["fir_design"],
            verbose="error",
        )
        if USE_CAR:
            raw.set_eeg_reference("average", projection=False, verbose="error")
        last = int(events[:, 0].max()) + int(round(EPOCH_TMAX * SFREQ))
        if last >= raw.n_times:
            raise RuntimeError(f"{path.name}: an epoch would pass the end of the run")
        onset = float(events[:, 0].min()) / SFREQ + EPOCH_TMIN
        min_gap = min(min_gap, onset)
        epochs = mne.Epochs(
            raw,
            events,
            tmin=EPOCH_TMIN,
            tmax=EPOCH_TMAX,
            baseline=None,
            preload=True,
            reject_by_annotation=False,
            proj=False,
            verbose="error",
        )
        if len(epochs) != len(events):
            raise RuntimeError(
                f"{path.name}: kept {len(epochs)} of {len(events)} trials"
            )
        chunks.append(epochs.get_data(copy=True))
        labels.append(epochs.events[:, 2].copy())
        flags.append(art.copy())
        times = epochs.times.copy()
        del raw, epochs, eeg
    if not chunks or times is None:
        raise RuntimeError(f"{path.name}: no class trials")
    x = np.concatenate(chunks, axis=0)
    y = np.concatenate(labels)
    art = np.concatenate(flags)
    if len(y) != N_EXPECTED_TRIALS:
        raise RuntimeError(f"{path.name}: {len(y)} trials, expected {N_EXPECTED_TRIALS}")
    return x, y, art, times, float(min_gap)


def crop_window(x: np.ndarray, times: np.ndarray, tmin: float, tmax: float) -> np.ndarray:
    """Keep samples with tmin <= t <= tmax. Works for 3D and 4D epoch arrays."""
    keep = (times >= tmin - 1e-8) & (times <= tmax + 1e-8)
    if x.ndim == 3:
        return x[:, :, keep]
    if x.ndim == 4:
        return x[:, :, :, keep]
    raise ValueError(f"unexpected epoch ndim {x.ndim}")


def count_session_artifacts(subject: int, session: str) -> list[dict]:
    """Read labels and artifact flags only. This does not train or score."""
    labels = []
    flags = []
    for run in load_session_mat(mat_path(subject, session)):
        events, art = _events_and_artifacts(run)
        if len(events) == 0:
            continue
        labels.append(events[:, 2])
        flags.append(art)
    return artifact_rows(
        subject,
        session,
        np.concatenate(labels),
        np.concatenate(flags),
    )


def artifact_rows(subject: int, session: str, y: np.ndarray, art: np.ndarray) -> list[dict]:
    """How many flagged trials a training-only removal would drop.

    The test set is unchanged under the secondary policy, so the removed-from-test
    count is zero. These counts are not a model score.
    """
    rows = []
    for code, name in CLASS_NAMES.items():
        mask = y == code
        flagged = int(np.sum(art[mask] != 0))
        rows.append(
            {
                "subject": subject,
                "session": session,
                "class_code": code,
                "class_name": name,
                "n_trials": int(mask.sum()),
                "n_flagged": flagged,
                "removed_from_training_if_secondary": flagged,
                "removed_from_test": 0,
            }
        )
    return rows


class FilterBankCSP(BaseEstimator, TransformerMixin):
    """CSP on each band, then mutual-information selection, all fit on y."""

    def __init__(self, n_components=4, reg=None, n_select=None, random_state=RANDOM_SEED):
        self.n_components = n_components
        self.reg = reg
        self.n_select = n_select
        self.random_state = random_state

    def fit(self, x, y):
        if x.ndim != 4:
            raise ValueError("FBCSP expects (epochs, bands, channels, times)")
        parts = []
        self.csps_ = []
        for band in range(x.shape[1]):
            csp = CSP(
                n_components=self.n_components,
                reg=self.reg,
                log=True,
                component_order="mutual_info",
            )
            csp.fit(x[:, band], y)
            self.csps_.append(csp)
            parts.append(csp.transform(x[:, band]))
        stacked = np.hstack(parts)
        k = self.n_components if self.n_select is None else self.n_select
        self.selector_ = SelectKBest(
            score_func=lambda features, labels: mutual_info_classif(
                features,
                labels,
                random_state=self.random_state,
            ),
            k=k,
        )
        self.selector_.fit(stacked, y)
        return self

    def transform(self, x):
        parts = [csp.transform(x[:, band]) for band, csp in enumerate(self.csps_)]
        return self.selector_.transform(np.hstack(parts))


def make_estimator(pipeline: str, n_components: int, csp_reg: str):
    """A new, unfitted pipeline. Call this inside each training fold."""
    reg = reg_value(csp_reg)
    if pipeline == "csp_lda":
        return Pipeline(
            [
                (
                    "csp",
                    CSP(
                        n_components=n_components,
                        reg=reg,
                        log=True,
                        component_order="mutual_info",
                    ),
                ),
                ("lda", LinearDiscriminantAnalysis()),
            ]
        )
    features = FilterBankCSP(
        n_components=n_components,
        reg=reg,
        n_select=n_components,
        random_state=RANDOM_SEED,
    )
    if pipeline == "fbcsp_lda":
        clf = LinearDiscriminantAnalysis()
    elif pipeline == "fbcsp_svm":
        clf = LinearSVC(C=SVM_C, dual="auto", max_iter=10000, random_state=RANDOM_SEED)
    else:
        raise ValueError(pipeline)
    return Pipeline([("fbcsp", features), ("clf", clf)])


def _subset_task(x, y, art, task: str):
    if task == "4class":
        return x, y, art
    if task == "left_right":
        keep = np.isin(y, [1, 2])
        return x[keep], y[keep], art[keep]
    raise ValueError(task)


def fold_scores(pipeline: str, n_components: int, csp_reg: str, x, y) -> dict:
    """Five stratified folds. The estimator is fit on the training indices only."""
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    accs, kappas, f1s = [], [], []
    for train, test in cv.split(np.zeros(len(y)), y):
        model = make_estimator(pipeline, n_components, csp_reg)
        model.fit(x[train], y[train])
        pred = model.predict(x[test])
        accs.append(float(accuracy_score(y[test], pred)))
        kappas.append(float(cohen_kappa_score(y[test], pred)))
        f1s.append(float(f1_score(y[test], pred, average="macro")))
    return {
        "mean_accuracy": float(np.mean(accs)),
        "std_accuracy": float(np.std(accs, ddof=1)),
        "mean_kappa": float(np.mean(kappas)),
        "std_kappa": float(np.std(kappas, ddof=1)),
        "mean_macro_f1": float(np.mean(f1s)),
        "std_macro_f1": float(np.std(f1s, ddof=1)),
        "n_trials": int(len(y)),
    }


def stack_bands(band_data: dict, times: np.ndarray, tmin: float, tmax: float) -> np.ndarray:
    """Stack FBCSP bands into (epochs, bands, channels, times)."""
    crops = [crop_window(band_data[band], times, tmin, tmax) for band in FBCSP_BANDS]
    return np.stack(crops, axis=1)


def prepare_subject(subject: int, session: str):
    """All bands needed by the ablation, for one session. Does not score E."""
    store = {}
    y_ref = art_ref = times = None
    min_gap = np.inf
    bands = list(WIDE_BANDS) + list(FBCSP_BANDS)
    for low, high in bands:
        x, y, art, times_band, gap = load_band_epochs(subject, session, low, high)
        if y_ref is None:
            y_ref, art_ref, times = y, art, times_band
        elif not (np.array_equal(y_ref, y) and np.array_equal(times, times_band)):
            raise RuntimeError(f"subject {subject} session {session}: band epochs differ")
        store[(low, high)] = x
        min_gap = min(min_gap, gap)
    if times[0] > EPOCH_TMIN + 1e-6 or times[-1] < EPOCH_TMAX - 1e-6:
        raise RuntimeError(
            f"subject {subject} session {session}: times {times[0]}..{times[-1]}"
        )
    return store, y_ref, art_ref, times, min_gap


def prepare_config(subject: int, session: str, config: dict):
    """Load only the bands of one already chosen configuration."""
    tmin, tmax = float(config["tmin"]), float(config["tmax"])
    if config["pipeline"] == "csp_lda":
        low, high = csp_band(config["bands"])
        x, y, art, times, gap = load_band_epochs(subject, session, low, high)
        return crop_window(x, times, tmin, tmax), y, art, gap
    store = {}
    y = art = times = None
    gap_min = np.inf
    for low, high in FBCSP_BANDS:
        x_band, y, art, times, gap = load_band_epochs(subject, session, low, high)
        store[(low, high)] = x_band
        gap_min = min(gap_min, gap)
    return stack_bands(store, times, tmin, tmax), y, art, gap_min


def csp_band(label: str) -> tuple[float, float]:
    """``8-30`` -> ``(8.0, 30.0)``. The filter-bank label is not a single band."""
    low, high = str(label).split("-")
    return float(low), float(high)


def features_for_config(store, times, config: dict):
    """Slice the already filtered epochs. No fitting happens here."""
    tmin, tmax = float(config["tmin"]), float(config["tmax"])
    if config["pipeline"] == "csp_lda":
        return crop_window(store[csp_band(config["bands"])], times, tmin, tmax)
    return stack_bands(store, times, tmin, tmax)


def score_config(store, y, art, times, config: dict) -> dict:
    x = features_for_config(store, times, config)
    x, y_task, art_task = _subset_task(x, y, art, config["task"])
    scores = fold_scores(config["pipeline"], config["n_components"], config["csp_reg"], x, y_task)
    row = dict(config)
    row.update(scores)
    row["n_artifact_flags"] = int(np.sum(art_task != 0))
    row["car"] = USE_CAR
    row["filter_phase"] = FILTER["phase"]
    return row


def evaluate_once(x_train, y_train, x_test, y_test, art_test, config: dict) -> dict:
    x_train, y_train, _ = _subset_task(x_train, y_train, np.zeros(len(y_train), dtype=int), config["task"])
    x_test, y_test, art_test = _subset_task(
        x_test, y_test, art_test, config["task"]
    )
    model = make_estimator(config["pipeline"], config["n_components"], config["csp_reg"])
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    labels = [1, 2, 3, 4] if config["task"] == "4class" else [1, 2]
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "kappa": float(cohen_kappa_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro", labels=labels)),
        "n_test": int(len(y_test)),
        "n_artifact_in_test": int(np.sum(art_test != 0)),
        "y_true": y_test,
        "y_pred": pred,
        "labels": labels,
    }


def mean_std_rows(rows: list[dict]) -> list[dict]:
    """Append the unweighted mean and sample std across subjects."""
    out = list(rows)
    summary_keys = ("accuracy", "kappa", "macro_f1")
    mean_row = dict(rows[0])
    std_row = dict(rows[0])
    mean_row["subject"] = "mean"
    std_row["subject"] = "std"
    for key in summary_keys:
        values = np.asarray([row[key] for row in rows], dtype=float)
        mean_row[key] = float(values.mean())
        std_row[key] = float(values.std(ddof=1))
    for row in (mean_row, std_row):
        row["row_type"] = row["subject"]
        row["n_test"] = ""
        row["n_artifact_in_test"] = ""
    for row in out:
        row["row_type"] = "subject"
    out.extend([mean_row, std_row])
    return out


def pooled_confusion(results: list[dict]) -> np.ndarray:
    """Sum of per-subject count matrices, so the figure is not a single subject."""
    labels = results[0]["labels"]
    total = np.zeros((len(labels), len(labels)), dtype=float)
    for result in results:
        total += confusion_matrix(result["y_true"], result["y_pred"], labels=labels)
    return total
