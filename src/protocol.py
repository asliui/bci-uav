"""Step 4.1 protocol. This file is the only place those choices live.

The selection rule below is fixed before session-T scores are read.
Session E is not an input to selection.
"""

from __future__ import annotations

# Causal minimum-phase FIR on the continuous run, then epoch.
# phase="minimum" does not use samples from the future.
# The edge effect is the filter kernel at the start of each run.
FILTER = {
    "method": "fir",
    "phase": "minimum",
    "fir_design": "firwin",
}

# Fixed before seeing scores. Not an ablation axis.
USE_CAR = False
SVM_C = 1.0
N_SPLITS = 5
N_EXPECTED_TRIALS = 288

EEG_NAMES = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2",
    "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz",
]
CLASS_NAMES = {1: "left hand", 2: "right hand", 3: "feet", 4: "tongue"}

# Wide bands for the single-band CSP pipeline.
WIDE_BANDS = ((4.0, 38.0), (8.0, 30.0))
# Fixed filter bank for FBCSP. Not chosen from session E.
FBCSP_BANDS = (
    (4.0, 8.0),
    (8.0, 12.0),
    (12.0, 16.0),
    (16.0, 20.0),
    (20.0, 24.0),
    (24.0, 28.0),
    (28.0, 32.0),
    (32.0, 36.0),
)
FBCSP_BAND_LABEL = ";".join(f"{int(a)}-{int(b)}" for a, b in FBCSP_BANDS)

# Windows are seconds after the STI marker (trial start).
# 2.5-4.5 s after STI = 0.5-2.5 s after the cue.
# 2.5-5.5 s after STI = 0.5-3.5 s after the cue.
WINDOWS = ((2.5, 4.5), (2.5, 5.5))
EPOCH_TMIN = 2.5
EPOCH_TMAX = 5.5

N_COMPONENTS = (4, 6)
# "empirical" is MNE reg=None. Ledoit-Wolf is the covariance regularizer.
CSP_REGS = ("empirical", "ledoit_wolf")
PIPELINES = ("csp_lda", "fbcsp_lda", "fbcsp_svm")
TASKS = ("4class", "left_right")

# Lower rank is simpler and wins a tie.
PIPELINE_RANK = {"csp_lda": 0, "fbcsp_lda": 1, "fbcsp_svm": 2}
# Higher rank wins a tie. 8-30 is the motor band; 4-38 is the wider candidate.
BAND_RANK = {"8-30": 1, "4-38": 0}

SELECTION_RULE = (
    "For each task separately, the winner is the configuration with the "
    "highest unweighted mean, over the 9 subjects, of that subject's mean "
    "Cohen's kappa across 5 stratified folds on session T only. "
    "Ties break toward higher mean accuracy, then the simpler pipeline "
    "(csp_lda, then fbcsp_lda, then fbcsp_svm), then fewer CSP components, "
    "then the shorter window, then band 8-30 Hz before 4-38 Hz, then "
    "empirical covariance before Ledoit-Wolf. "
    "Session E is not used. "
    "CAR is off, LDA uses its default solver, and the linear SVM uses C=1; "
    "those three are fixed, not searched. "
    "FBCSP keeps the top n_components features by mutual information "
    "estimated inside the training fold."
)

CONFIG_COLUMNS = [
    "task",
    "pipeline",
    "bands",
    "tmin",
    "tmax",
    "n_components",
    "csp_reg",
]


def band_label(low: float, high: float) -> str:
    """Format a pass-band as ``8-30``."""
    return f"{int(low)}-{int(high)}"


def reg_value(name: str):
    """Map the protocol name onto the value MNE's CSP expects."""
    if name == "empirical":
        return None
    if name == "ledoit_wolf":
        return "ledoit_wolf"
    raise ValueError(name)


def iter_configs():
    """Every ablation cell. The order is not a ranking."""
    for task in TASKS:
        for tmin, tmax in WINDOWS:
            for n_components in N_COMPONENTS:
                for csp_reg in CSP_REGS:
                    for low, high in WIDE_BANDS:
                        yield {
                            "task": task,
                            "pipeline": "csp_lda",
                            "bands": band_label(low, high),
                            "l_freq": low,
                            "h_freq": high,
                            "tmin": tmin,
                            "tmax": tmax,
                            "n_components": n_components,
                            "csp_reg": csp_reg,
                        }
                    for pipeline in ("fbcsp_lda", "fbcsp_svm"):
                        yield {
                            "task": task,
                            "pipeline": pipeline,
                            "bands": FBCSP_BAND_LABEL,
                            "l_freq": None,
                            "h_freq": None,
                            "tmin": tmin,
                            "tmax": tmax,
                            "n_components": n_components,
                            "csp_reg": csp_reg,
                        }


def selection_sort_key(row: dict) -> tuple:
    """Larger tuple wins. Implements ``SELECTION_RULE`` and nothing else."""
    duration = float(row["tmax"]) - float(row["tmin"])
    return (
        float(row["mean_kappa"]),
        float(row["mean_accuracy"]),
        -PIPELINE_RANK[str(row["pipeline"])],
        -int(row["n_components"]),
        -duration,
        BAND_RANK.get(str(row["bands"]), -1),
        1 if str(row["csp_reg"]) == "empirical" else 0,
    )
