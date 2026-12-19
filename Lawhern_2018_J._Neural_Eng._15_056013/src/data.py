"""Load, filter, and epoch the existing BCI IV-2a MATLAB session files."""

from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
from scipy.io import loadmat

from src.protocol import (
    CACHE_DIR,
    EEG_CHANNELS,
    EPOCH_TMAX,
    EPOCH_TMIN,
    FILTER_HIGH_HZ,
    FILTER_LOW_HZ,
    FILTER_PHASE,
    N_CLASSES,
    SFREQ,
    session_file,
)


def _mat_runs(path: Path) -> list:
    mat = loadmat(path, struct_as_record=False, squeeze_me=True)
    if "data" not in mat:
        raise KeyError(f"{path} has no 'data' field")
    runs = mat["data"]
    return list(np.atleast_1d(runs).ravel())


def load_session_epochs(
    subject: int,
    session: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return EEG epochs, zero-based class labels, and artifact flags.

    Epoch data have shape ``(trials, channels, samples)`` and are in volts.
    All labeled trials, including artifact-flagged trials, are retained.
    """
    path = session_file(subject, session)
    if not path.is_file():
        raise FileNotFoundError(
            f"Cannot find {path}. Set BCI2A_DATA_DIR to the directory "
            "containing A01T.mat through A09E.mat."
        )
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"A{subject:02d}{session}_epochs.npz"
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cached:
            x = cached["x"]
            y = cached["y"]
            artifacts = cached["artifacts"]
            cache_signature = str(cached["signature"].item())
        expected_signature = (
            f"{path.resolve()}:{path.stat().st_size}:{path.stat().st_mtime_ns}:"
            f"{SFREQ}:{FILTER_LOW_HZ}:{FILTER_HIGH_HZ}:{FILTER_PHASE}:"
            f"{EPOCH_TMIN}:{EPOCH_TMAX}:{len(EEG_CHANNELS)}"
        )
        if cache_signature != expected_signature:
            raise RuntimeError(
                f"Stale epoch cache {cache_path}; remove that cache file and rerun."
            )
        return x, y, artifacts

    epoch_parts = []
    label_parts = []
    artifact_parts = []
    info = mne.create_info(EEG_CHANNELS, sfreq=SFREQ, ch_types="eeg")
    event_id = {
        "left_hand": 1,
        "right_hand": 2,
        "feet": 3,
        "tongue": 4,
    }

    for run in _mat_runs(path):
        trial = np.asarray(getattr(run, "trial", [])).astype(int).ravel()
        labels = np.asarray(getattr(run, "y", [])).astype(int).ravel()
        if trial.size == 0 and labels.size == 0:
            continue
        if trial.size != labels.size:
            raise ValueError(f"{path.name}: trial and label counts differ")
        if np.any((labels < 1) | (labels > N_CLASSES)):
            raise ValueError(f"{path.name}: labels must be integers 1 through {N_CLASSES}")

        flags = np.asarray(getattr(run, "artifacts", np.zeros(labels.size)))
        flags = flags.astype(int).ravel()
        if flags.size != labels.size:
            raise ValueError(f"{path.name}: artifact and label counts differ")
        signal = np.asarray(run.X, dtype=np.float64)
        if signal.ndim != 2 or signal.shape[1] < len(EEG_CHANNELS):
            raise ValueError(f"{path.name}: unexpected signal shape {signal.shape}")
        if not np.isclose(float(np.asarray(run.fs).ravel()[0]), SFREQ):
            raise ValueError(f"{path.name}: expected {SFREQ} Hz sampling")

        raw = mne.io.RawArray(
            np.ascontiguousarray(signal[:, :len(EEG_CHANNELS)].T * 1e-6),
            info.copy(),
            verbose="error",
        )
        raw.filter(
            FILTER_LOW_HZ,
            FILTER_HIGH_HZ,
            method="fir",
            phase=FILTER_PHASE,
            fir_design="firwin",
            verbose="error",
        )

        events = np.column_stack(
            (trial - 1, np.zeros(trial.size, dtype=int), labels)
        )
        last_sample = int(events[:, 0].max()) + int(round(EPOCH_TMAX * SFREQ))
        if last_sample >= raw.n_times:
            raise ValueError(f"{path.name}: an epoch extends beyond the run")
        epochs = mne.Epochs(
            raw,
            events,
            event_id=event_id,
            tmin=EPOCH_TMIN,
            tmax=EPOCH_TMAX,
            baseline=None,
            preload=True,
            reject_by_annotation=False,
            proj=False,
            verbose="error",
        )
        if len(epochs) != len(labels):
            raise RuntimeError(
                f"{path.name}: retained {len(epochs)} of {len(labels)} labeled trials"
            )
        epoch_parts.append(epochs.get_data(copy=True))
        label_parts.append(epochs.events[:, 2] - 1)
        artifact_parts.append(flags)
        del raw, epochs

    if not epoch_parts:
        raise ValueError(f"{path.name}: no labeled trials found")
    x = np.concatenate(epoch_parts, axis=0)
    y = np.concatenate(label_parts).astype(np.int64)
    artifacts = np.concatenate(artifact_parts).astype(np.int64)
    if x.shape[1] != len(EEG_CHANNELS) or not np.isfinite(x).all():
        raise RuntimeError(f"{path.name}: invalid EEG epoch array {x.shape}")
    signature = (
        f"{path.resolve()}:{path.stat().st_size}:{path.stat().st_mtime_ns}:"
        f"{SFREQ}:{FILTER_LOW_HZ}:{FILTER_HIGH_HZ}:{FILTER_PHASE}:"
        f"{EPOCH_TMIN}:{EPOCH_TMAX}:{len(EEG_CHANNELS)}"
    )
    temporary_path = cache_path.with_suffix(".npz.tmp")
    with temporary_path.open("wb") as stream:
        np.savez_compressed(
            stream,
            x=x,
            y=y,
            artifacts=artifacts,
            signature=np.asarray(signature),
        )
    temporary_path.replace(cache_path)
    return x, y, artifacts
