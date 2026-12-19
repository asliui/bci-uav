"""SMR data preparation and evaluation settings from the EEGNet paper."""

from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, lfilter, sosfilt

from src.protocol import (
    CLASS_NAMES,
    DATASET_DIR,
    EEG_CHANNELS,
    RESULTS_DIR,
    SUBJECTS,
)

PAPER_RESULTS_DIR = RESULTS_DIR / "paper_smr"
EPOCH_CACHE_DIR = PAPER_RESULTS_DIR / "epoch_cache"

RAW_SFREQ = 250.0
MODEL_SFREQ = 128.0
LOW_HZ = 4.0
HIGH_HZ = 40.0
CUE_DELAY_SECONDS = 2.0
EPOCH_TMIN_AFTER_CUE = 0.5
EPOCH_TMAX_AFTER_CUE = 2.5
EPOCH_TMIN_FROM_MARKER = CUE_DELAY_SECONDS + EPOCH_TMIN_AFTER_CUE
EPOCH_TMAX_FROM_MARKER = CUE_DELAY_SECONDS + EPOCH_TMAX_AFTER_CUE
N_CLASSES = len(CLASS_NAMES)

N_BLOCKS = 4
MAX_EPOCHS = 500
BATCH_SIZE = 16
RANDOM_SEED = 42
TEMPORAL_KERNEL_LENGTH = 32
WITHIN_DROPOUT = 0.5
CROSS_SUBJECT_DROPOUT = 0.25
N_CROSS_SUBJECT_REPEATS = 10
BUTTERWORTH_ORDER = 3
EMA_DECAY = 0.999
EMA_FACTOR_NEW = 1.0 - EMA_DECAY
EMA_EPSILON = 1e-4
PREPROCESSING_VERSION = "causal-butterworth-ema-v2"


def source_file(subject: int, session: str) -> Path:
    if subject not in SUBJECTS:
        raise ValueError(f"subject must be in {SUBJECTS}, got {subject}")
    if session not in ("T", "E"):
        raise ValueError("session must be T or E")
    return DATASET_DIR / f"A{subject:02d}{session}.mat"


def _runs_from_mat(path: Path) -> list:
    contents = loadmat(path, struct_as_record=False, squeeze_me=True)
    if "data" not in contents:
        raise KeyError(f"{path} has no 'data' field")
    return list(np.atleast_1d(contents["data"]).ravel())


def _signature(path: Path) -> str:
    stat = path.stat()
    return (
        f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}:"
        f"{PREPROCESSING_VERSION}:{RAW_SFREQ}:{MODEL_SFREQ}:"
        f"{LOW_HZ}:{HIGH_HZ}:{BUTTERWORTH_ORDER}:{EMA_DECAY}:{EMA_EPSILON}:"
        f"{EPOCH_TMIN_FROM_MARKER}:{EPOCH_TMAX_FROM_MARKER}:{len(EEG_CHANNELS)}"
    )


def exponential_moving_standardize(
    data: np.ndarray,
    factor_new: float = EMA_FACTOR_NEW,
    epsilon: float = EMA_EPSILON,
) -> np.ndarray:
    """Causally standardize each channel using exponential moving moments."""
    if data.ndim != 2 or data.shape[1] == 0:
        raise ValueError("data must have shape (channels, non-empty time)")
    if not np.isfinite(data).all():
        raise ValueError("data must contain only finite values")
    if not 0.0 < factor_new <= 1.0:
        raise ValueError("factor_new must be in (0, 1]")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")

    denominator = lfilter(
        [1.0],
        [1.0, -(1.0 - factor_new)],
        np.ones(data.shape[1], dtype=np.float64),
    )
    mean = lfilter(
        [1.0],
        [1.0, -(1.0 - factor_new)],
        data,
        axis=-1,
    ) / denominator
    demeaned = data - mean
    variance = lfilter(
        [1.0],
        [1.0, -(1.0 - factor_new)],
        demeaned * demeaned,
        axis=-1,
    ) / denominator
    return demeaned / np.maximum(epsilon, np.sqrt(variance))


def load_paper_smr_session(
    subject: int,
    session: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load one session as 128-Hz, 4-40-Hz SMR epochs.

    The cue occurs two seconds after the trial marker in this dataset. Returned
    epochs therefore span 2.5-4.5 seconds after the marker, i.e. 0.5-2.5
    seconds after the cue, as in the paper. All competition trials are kept;
    artifact flags are returned for transparent reporting.
    """
    path = source_file(subject, session)
    if not path.is_file():
        raise FileNotFoundError(f"Missing BCI IV-2a session file: {path}")

    EPOCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = EPOCH_CACHE_DIR / (
        f"A{subject:02d}{session}_{PREPROCESSING_VERSION}.npz"
    )
    signature = _signature(path)
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cache:
            if str(cache["signature"].item()) != signature:
                raise RuntimeError(f"Stale paper-SMR cache: {cache_path}")
            return cache["x"], cache["y"], cache["artifacts"], cache["runs"]

    info = mne.create_info(EEG_CHANNELS, sfreq=RAW_SFREQ, ch_types="eeg")
    epoch_parts = []
    label_parts = []
    artifact_parts = []
    run_parts = []

    for run_number, run in enumerate(_runs_from_mat(path), start=1):
        labels = np.asarray(getattr(run, "y", [])).astype(int).ravel()
        trials = np.asarray(getattr(run, "trial", [])).astype(int).ravel()
        if labels.size == 0 and trials.size == 0:
            continue
        if labels.size != trials.size:
            raise ValueError(f"{path.name}, run {run_number}: trial/label count mismatch")
        if np.any((labels < 1) | (labels > N_CLASSES)):
            raise ValueError(f"{path.name}, run {run_number}: invalid class labels")

        flags = np.asarray(
            getattr(run, "artifacts", np.zeros(labels.size)),
            dtype=int,
        ).ravel()
        if flags.size != labels.size:
            raise ValueError(f"{path.name}, run {run_number}: artifact count mismatch")
        signal = np.asarray(run.X, dtype=np.float64)
        if signal.ndim != 2 or signal.shape[1] < len(EEG_CHANNELS):
            raise ValueError(f"{path.name}, run {run_number}: invalid signal shape")
        if not np.isclose(float(np.asarray(run.fs).ravel()[0]), RAW_SFREQ):
            raise ValueError(f"{path.name}, run {run_number}: expected 250-Hz source")

        raw = mne.io.RawArray(
            np.ascontiguousarray(signal[:, :len(EEG_CHANNELS)].T * 1e-6),
            info.copy(),
            verbose="error",
        )
        events = np.column_stack(
            (trials - 1, np.zeros(trials.size, dtype=int), labels)
        )
        raw, events = raw.resample(
            MODEL_SFREQ,
            events=events,
            npad="auto",
            verbose="error",
        )
        filter_sos = butter(
            BUTTERWORTH_ORDER,
            [LOW_HZ, HIGH_HZ],
            btype="bandpass",
            fs=MODEL_SFREQ,
            output="sos",
        )
        filtered = sosfilt(filter_sos, raw.get_data(), axis=-1)
        standardized = exponential_moving_standardize(filtered)
        normalized_raw = mne.io.RawArray(
            np.ascontiguousarray(standardized),
            raw.info.copy(),
            verbose="error",
        )
        del raw
        epochs = mne.Epochs(
            normalized_raw,
            events,
            event_id={
                "left_hand": 1,
                "right_hand": 2,
                "feet": 3,
                "tongue": 4,
            },
            tmin=EPOCH_TMIN_FROM_MARKER,
            tmax=EPOCH_TMAX_FROM_MARKER,
            baseline=None,
            preload=True,
            reject_by_annotation=False,
            proj=False,
            verbose="error",
        )
        if len(epochs) != len(labels):
            raise RuntimeError(
                f"{path.name}, run {run_number}: kept {len(epochs)} "
                f"of {len(labels)} labeled trials"
            )
        epoch_parts.append(epochs.get_data(copy=True))
        label_parts.append(epochs.events[:, 2] - 1)
        artifact_parts.append(flags)
        run_parts.append(np.full(len(labels), run_number, dtype=np.int16))
        del normalized_raw, epochs

    if not epoch_parts:
        raise ValueError(f"{path.name}: no labeled SMR trials")
    x = np.concatenate(epoch_parts, axis=0).astype(np.float32)
    y = np.concatenate(label_parts).astype(np.int64)
    artifacts = np.concatenate(artifact_parts).astype(np.int64)
    runs = np.concatenate(run_parts).astype(np.int16)
    expected_samples = int(round(
        (EPOCH_TMAX_AFTER_CUE - EPOCH_TMIN_AFTER_CUE) * MODEL_SFREQ
    )) + 1
    if x.shape != (288, len(EEG_CHANNELS), expected_samples):
        raise RuntimeError(
            f"{path.name}: expected (288, {len(EEG_CHANNELS)}, "
            f"{expected_samples}), received {x.shape}"
        )
    if not np.array_equal(np.bincount(y, minlength=N_CLASSES), [72, 72, 72, 72]):
        raise RuntimeError(f"{path.name}: expected 72 trials per class")
    if not np.isfinite(x).all():
        raise RuntimeError(f"{path.name}: non-finite preprocessed data")

    temporary_path = cache_path.with_suffix(".npz.tmp")
    with temporary_path.open("wb") as stream:
        np.savez_compressed(
            stream,
            x=x,
            y=y,
            artifacts=artifacts,
            runs=runs,
            signature=np.asarray(signature),
        )
    temporary_path.replace(cache_path)
    return x, y, artifacts, runs


def make_within_subject_blocks(n_trials: int) -> list[np.ndarray]:
    """Four consecutive equal trial blocks, preserving the recorded order."""
    if n_trials % N_BLOCKS:
        raise ValueError(f"{n_trials} trials cannot be split into {N_BLOCKS} equal blocks")
    return [
        block.astype(np.int64)
        for block in np.array_split(np.arange(n_trials), N_BLOCKS)
    ]
