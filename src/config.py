"""Project paths, dataset constants, and the fixed random seed.

Later steps (preprocessing, models, simulation) should import paths and
RANDOM_SEED from here instead of hardcoding them.
"""

from __future__ import annotations

import os
import random
import socket
from pathlib import Path

import numpy as np

# Pin MOABB to the upstream BNCI files before any MOABB import or get_data.
# The environment variable overrides the user-wide MNE config. "upstream"
# skips the NEMAR prefetch. config.py is imported before those calls.
os.environ["MOABB_DOWNLOAD_PROVIDER"] = "upstream"

# src/config.py -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# One seed for every later split, shuffle, and model.
RANDOM_SEED = 42

# Public MOABB name of BCI Competition IV dataset 2a.
DATASET_NAME = "BNCI2014_001"
SUBJECTS = list(range(1, 10))

# Within-subject protocol used from step 4 onward.
# T is the only session that may be used for training and model selection.
# E is held out for evaluation and must not be used for tuning.
SESSION_TRAIN = "T"
SESSION_EVAL = "E"


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Seed the Python and NumPy RNGs.

    Parameters
    ----------
    seed : int
        Value written into PYTHONHASHSEED and used for NumPy.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def ensure_dirs() -> None:
    """Create the project directories used by the scripts."""
    for path in (DATA_DIR, FIGURES_DIR, RESULTS_DIR, NOTEBOOKS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def prefer_ipv4() -> None:
    """Resolve host names to IPv4.

    On the machine used to build this project, the IPv6 route to public
    package and dataset hosts was about a thousand times slower than IPv4
    and made downloads look hung. Forcing IPv4 keeps MOABB downloads usable.
    Hosts that publish only an IPv6 address will fail; the BNCI files used
    here are served over IPv4.
    """
    if getattr(socket.getaddrinfo, "_mi_bci_ipv4", False):
        return
    original = socket.getaddrinfo

    def getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        if family == socket.AF_UNSPEC:
            family = socket.AF_INET
        return original(host, port, family, type, proto, flags)

    getaddrinfo._mi_bci_ipv4 = True
    socket.getaddrinfo = getaddrinfo


def configure_data_path() -> Path:
    """Store MNE/MOABB downloads under data/mne_data.

    ``MNE_DATASETS_BNCI_PATH`` is set in the process environment only.
    MOABB's ``get_data`` loads with ``path=None``, so it follows that
    variable. The user-wide MNE configuration file is not modified.

    Returns
    -------
    Path
        Directory that MNE and MOABB will use as their data root.
    """
    os.environ["MOABB_DOWNLOAD_PROVIDER"] = "upstream"
    prefer_ipv4()
    target = DATA_DIR / "mne_data"
    target.mkdir(parents=True, exist_ok=True)
    os.environ["MNE_DATA"] = str(target)
    os.environ["MNE_DATASETS_BNCI_PATH"] = str(target)
    return target
