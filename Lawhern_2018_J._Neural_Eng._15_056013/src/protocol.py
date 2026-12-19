"""Dataset and experiment choices for the paper-aligned EEGNet workflow."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parent
DATASET_DIR = Path(
    os.environ.get(
        "BCI2A_DATA_DIR",
        REPOSITORY_ROOT
        / "data"
        / "mne_data"
        / "MNE-bnci-data"
        / "~bci"
        / "database"
        / "001-2014",
    )
)
RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_DIR = RESULTS_DIR / "epoch_cache"

SUBJECTS = tuple(range(1, 10))
SESSIONS = ("T", "E")
SFREQ = 250.0
VOLT_TO_MICROVOLT = 1e6
EEG_CHANNELS = (
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2",
    "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz",
)
CLASS_NAMES = ("left hand", "right hand", "feet", "tongue")
N_CLASSES = len(CLASS_NAMES)

FILTER_LOW_HZ = 4.0
FILTER_HIGH_HZ = 38.0
EPOCH_TMIN = 2.5
EPOCH_TMAX = 5.5
FILTER_PHASE = "minimum"

RANDOM_SEED = 42
CV_SPLITS = 5
VALIDATION_FRACTION = 0.2
BATCH_SIZE = 16
MAX_EPOCHS = 500
EARLY_STOPPING_PATIENCE = 50
EARLY_STOPPING_MIN_DELTA = 0.0
TEMPORAL_KERNEL_LENGTH = 64

EEGNET_VARIANTS = (
    {"name": "EEGNet-4,2", "F1": 4, "D": 2},
    {"name": "EEGNet-8,2", "F1": 8, "D": 2},
)


def session_file(subject: int, session: str) -> Path:
    """Return one verified-format BCI IV-2a MAT session path."""
    if subject not in SUBJECTS:
        raise ValueError(f"subject must be in {SUBJECTS}, got {subject}")
    if session not in SESSIONS:
        raise ValueError(f"session must be T or E, got {session!r}")
    return DATASET_DIR / f"A{subject:02d}{session}.mat"


def set_random_seed(seed: int = RANDOM_SEED) -> None:
    """Seed the Python and NumPy random number generators."""
    random.seed(seed)
    np.random.seed(seed)
