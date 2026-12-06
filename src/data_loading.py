"""Download and inspect BCI Competition IV-2a (MOABB: BNCI2014_001).

MOABB 1.x stores this dataset as one MATLAB file per session
(A01T.mat ... A09E.mat), not as the original GDF files. Each file holds
several runs. Class names and the artifact flag are read from those files
before any mapping to the competition event codes (769-772, 1023).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from src.config import (
    DATASET_NAME,
    RESULTS_DIR,
    SESSION_EVAL,
    SESSION_TRAIN,
    SUBJECTS,
    configure_data_path,
    ensure_dirs,
)

# Competition GDF codes. Used only as labels after the MAT class names
# and artifact flags have been printed.
GDF_CODE_BY_LABEL = {
    "left hand": "769",
    "left_hand": "769",
    "right hand": "770",
    "right_hand": "770",
    "feet": "771",
    "foot": "771",
    "tongue": "772",
}
GDF_MEANING = {
    "769": "left_hand",
    "770": "right_hand",
    "771": "feet",
    "772": "tongue",
    "1023": "rejected_trial",
}

# MOABB session keys for this dataset are "0train" and "1test".
SESSION_KEY_TO_LETTER = {
    "0train": SESSION_TRAIN,
    "1test": SESSION_EVAL,
    "T": SESSION_TRAIN,
    "E": SESSION_EVAL,
}


def load_dataset_class():
    """Return the MOABB class for BNCI2014_001."""
    from moabb.datasets import BNCI2014_001

    return BNCI2014_001


def create_dataset():
    """Construct the dataset object and keep downloads inside data/."""
    configure_data_path()
    ensure_dirs()
    # artifact_handling="annotate" keeps rejected trials visible as
    # annotations. It does not drop them, so the evaluation session is
    # not filtered here.
    dataset = load_dataset_class()(artifact_handling="annotate")
    return dataset


def session_letter_from_path(path: Path) -> str:
    """Map A01T.mat / A01E.mat onto session T or E."""
    stem = path.stem.upper()
    if stem.endswith("T"):
        return SESSION_TRAIN
    if stem.endswith("E"):
        return SESSION_EVAL
    return "unknown"


def download_all_subjects(dataset) -> dict[int, list[Path]]:
    """Download every subject and return the session files.

    ``update_path=False`` avoids an interactive MNE config prompt.
    """
    data_root = configure_data_path()
    files_by_subject: dict[int, list[Path]] = {}
    for subject in list(dataset.subject_list):
        raw_paths = dataset.data_path(
            subject,
            path=str(data_root),
            update_path=False,
            verbose=True,
        )
        files = sorted(
            (Path(p) for p in raw_paths),
            key=lambda p: (session_letter_from_path(p) != "T", p.name),
        )
        files_by_subject[int(subject)] = files
    return files_by_subject


def verify_subjects_and_sessions(files_by_subject: dict[int, list[Path]]) -> pd.DataFrame:
    """Check that subjects 1-9 each have a training and an evaluation file."""
    rows = []
    for subject in SUBJECTS:
        files = files_by_subject.get(subject, [])
        letters = [session_letter_from_path(p) for p in files]
        rows.append(
            {
                "subject": subject,
                "n_files": len(files),
                "sessions": ",".join(letters),
                "has_T": SESSION_TRAIN in letters,
                "has_E": SESSION_EVAL in letters,
                "files": ";".join(str(p) for p in files),
            }
        )
    return pd.DataFrame(rows)


def _field(obj, name: str):
    """Read a field from a MATLAB struct or a nested dict."""
    if isinstance(obj, dict):
        return obj[name]
    return getattr(obj, name)


def _as_string_list(value) -> list[str]:
    """Turn a MATLAB cell/array of class names into plain strings."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    array = np.atleast_1d(np.array(value, dtype=object))
    names = []
    for item in array.ravel():
        if isinstance(item, bytes):
            names.append(item.decode("utf-8", errors="replace"))
        else:
            names.append(str(item).strip())
    return names


def _as_1d_int(value) -> np.ndarray:
    """Flatten a MATLAB numeric field to a 1-D integer array."""
    if value is None:
        return np.array([], dtype=int)
    array = np.asarray(value).astype(float).ravel()
    if array.size == 0:
        return np.array([], dtype=int)
    return np.rint(array).astype(int)


def load_session_mat(path: Path) -> list:
    """Load the ``data`` run array from one session MAT file.

    scipy.io.loadmat matches the reader MOABB uses for this dataset.
    """
    mat = loadmat(path, struct_as_record=False, squeeze_me=True)
    if "data" not in mat:
        raise KeyError(f"{path.name} has no 'data' field. Keys: {sorted(mat)}")
    runs = mat["data"]
    if isinstance(runs, np.ndarray):
        return list(runs.ravel())
    return list(np.atleast_1d(runs))


def inspect_mat_runs(path: Path) -> list[dict]:
    """Read every run and count trials from the values stored in the file.

    Class names and ``y`` codes are kept as stored. The GDF code column is
    filled only when the class name matches a known competition label.
    A non-zero ``artifacts`` flag is the MAT equivalent of GDF event 1023.
    """
    runs = load_session_mat(path)
    rows = []
    for index, run in enumerate(runs, start=1):
        x = np.asarray(_field(run, "X"))
        trial = _as_1d_int(_field(run, "trial")) if hasattr(run, "trial") or (
            isinstance(run, dict) and "trial" in run
        ) else np.array([], dtype=int)
        y = _as_1d_int(_field(run, "y")) if hasattr(run, "y") or (
            isinstance(run, dict) and "y" in run
        ) else np.array([], dtype=int)
        classes = _as_string_list(_field(run, "classes")) if hasattr(run, "classes") or (
            isinstance(run, dict) and "classes" in run
        ) else []
        artifacts = _as_1d_int(_field(run, "artifacts")) if hasattr(run, "artifacts") or (
            isinstance(run, dict) and "artifacts" in run
        ) else np.array([], dtype=int)
        sfreq = float(np.asarray(_field(run, "fs")).ravel()[0])

        # y is 1-indexed into ``classes`` in this file format.
        label_counts = {name: 0 for name in classes}
        for code in y:
            if 1 <= int(code) <= len(classes):
                label_counts[classes[int(code) - 1]] += 1
        gdf_counts = {code: 0 for code in ("769", "770", "771", "772")}
        for name, count in label_counts.items():
            gdf = GDF_CODE_BY_LABEL.get(name.lower(), None)
            if gdf is not None:
                gdf_counts[gdf] += int(count)
        n_rejected = int(np.count_nonzero(artifacts)) if artifacts.size else 0
        rows.append(
            {
                "run": index,
                "sfreq_hz": sfreq,
                "n_samples": int(x.shape[0]),
                "n_channels_in_file": int(x.shape[1]) if x.ndim == 2 else 0,
                "raw_classes": classes,
                "raw_y_values": sorted(set(int(v) for v in y)),
                "raw_artifact_values": sorted(set(int(v) for v in artifacts)),
                "label_counts": label_counts,
                "n_left_hand": gdf_counts["769"],
                "n_right_hand": gdf_counts["770"],
                "n_feet": gdf_counts["771"],
                "n_tongue": gdf_counts["772"],
                "n_rejected": n_rejected,
                "n_class_trials": int(y.size),
                "has_trials": bool(trial.size and y.size),
                # MATLAB trial indices are 1-based. STI uses the 0-based sample.
                "trial_samples_0based": tuple(int(sample) - 1 for sample in trial),
            }
        )
    return rows


def _channel_groups(raw) -> dict:
    """Split channel names by type and force EOG channels to type 'eog'."""
    eog_names = [name for name in raw.ch_names if "EOG" in name.upper()]
    if eog_names:
        raw.set_channel_types({name: "eog" for name in eog_names}, verbose="error")
    types = raw.get_channel_types()
    grouped = {"eeg": [], "eog": [], "stim": [], "other": []}
    for name, ctype in zip(raw.ch_names, types):
        grouped.get(ctype, grouped["other"]).append(name)
    return {
        "names": list(raw.ch_names),
        "types": list(types),
        "eeg": grouped["eeg"],
        "eog": grouped["eog"],
        "stim": grouped["stim"],
        "sfreq": float(raw.info["sfreq"]),
    }


def moabb_session_report(dataset, subject: int = 1) -> dict:
    """Load one subject through MOABB and record sessions, runs, and events.

    Events are read from the stim channel and from annotations. Both are
    printed by the caller before any GDF-code interpretation.
    """
    import mne

    data = dataset.get_data(subjects=[subject])
    if subject in data:
        subject_data = data[subject]
    elif str(subject) in data:
        subject_data = data[str(subject)]
    else:
        raise KeyError(f"Subject {subject} not in MOABB data keys {list(data)}")
    report = {"subject": subject, "sessions": {}}
    for session_key, runs in subject_data.items():
        letter = SESSION_KEY_TO_LETTER.get(str(session_key), str(session_key))
        run_reports = []
        # MOABB returns an ordered mapping of run name -> Raw.
        items = runs.items() if hasattr(runs, "items") else enumerate(runs)
        for run_name, raw in items:
            channels = _channel_groups(raw)
            try:
                events = mne.find_events(raw, stim_channel="STI", verbose="error")
            except ValueError as exc:
                events = np.empty((0, 3))
                channels["stim_error"] = str(exc)
            event_codes = sorted(set(int(code) for code in events[:, 2])) if len(events) else []
            descriptions = [str(d) for d in raw.annotations.description]
            event_samples = tuple(int(sample) for sample in events[:, 0]) if len(events) else ()
            run_reports.append(
                {
                    "run_name": str(run_name),
                    "sfreq": channels["sfreq"],
                    "n_times": int(raw.n_times),
                    "event_samples": event_samples,
                    "ch_names": channels["names"],
                    "ch_types": channels["types"],
                    "eeg": channels["eeg"],
                    "eog": channels["eog"],
                    "stim": channels["stim"],
                    "n_events": int(len(events)),
                    "stim_codes": event_codes,
                    "stim_error": channels.get("stim_error", ""),
                    "annotation_names": sorted(set(descriptions)),
                    "n_artifact_annotations": sum(
                        1 for name in descriptions if "artifact" in name.lower()
                    ),
                }
            )
        report["sessions"][str(session_key)] = {
            "letter": letter,
            "n_runs_loaded": len(run_reports),
            "runs": run_reports,
        }
    return report


def align_mat_runs_to_moabb(mat_runs: list[dict], moabb_runs: list[dict]) -> list[dict]:
    """Pair each MAT run with the MOABB raw that came from it.

    MOABB keeps file order and drops runs whose ``trial`` array is empty.
    A pair matches when the sample count and the 0-based event samples agree.
    Nothing here assumes that file run 4 is MOABB run 0. A04T has only one
    unlabeled run, so that assumption would be wrong for that file.

    Channel lists are copied only onto matched runs. Unmatched runs keep the
    MATLAB channel count and do not receive the STI channel MOABB adds later.
    """
    cursor = 0
    for run in mat_runs:
        run["original_run"] = run["run"]
        run["mat_channel_count"] = run["n_channels_in_file"]
        run["loaded_by_moabb"] = False
        run["moabb_run"] = ""
        run["moabb_channel_count"] = ""
        run["eeg_channel_count"] = ""
        run["eog_channel_count"] = ""
        run["stim_channel_count"] = 0
        run["eeg_names"] = []
        run["eog_names"] = []
        run["channel_names_moabb"] = []
        run["channel_types_moabb"] = []
        if cursor >= len(moabb_runs):
            continue
        candidate = moabb_runs[cursor]
        same_length = int(candidate["n_times"]) == int(run["n_samples"])
        same_events = tuple(candidate["event_samples"]) == tuple(run["trial_samples_0based"])
        if not (same_length and same_events):
            continue
        run["loaded_by_moabb"] = True
        run["moabb_run"] = str(candidate["run_name"])
        run["moabb_channel_count"] = len(candidate["ch_names"])
        run["eeg_channel_count"] = len(candidate["eeg"])
        run["eog_channel_count"] = len(candidate["eog"])
        run["stim_channel_count"] = len(candidate["stim"])
        run["eeg_names"] = list(candidate["eeg"])
        run["eog_names"] = list(candidate["eog"])
        run["channel_names_moabb"] = list(candidate["ch_names"])
        run["channel_types_moabb"] = list(candidate["ch_types"])
        cursor += 1
    if cursor != len(moabb_runs):
        raise RuntimeError(
            "Could not align every MOABB run to a MAT run by sample count "
            f"and event samples. Matched {cursor} of {len(moabb_runs)}."
        )
    return mat_runs


def build_summary_table(
    subject: int,
    session_letter: str,
    path: Path,
    mat_runs: list[dict],
    moabb_runs: list[dict],
) -> pd.DataFrame:
    """One row per MAT run. MOABB columns are filled only for loaded runs."""
    align_mat_runs_to_moabb(mat_runs, moabb_runs)
    rows = []
    for run in mat_runs:
        loaded = bool(run["loaded_by_moabb"])
        rows.append(
            {
                "subject": subject,
                "session": session_letter,
                "file": path.name,
                "run": run["run"],
                "original_run": run["original_run"],
                "moabb_run": run["moabb_run"],
                "loaded_by_moabb": loaded,
                "has_trials": run["has_trials"],
                "sfreq_hz": run["sfreq_hz"],
                "n_samples": run["n_samples"],
                "n_channels_in_file": run["n_channels_in_file"],
                "mat_channel_count": run["mat_channel_count"],
                "moabb_channel_count": run["moabb_channel_count"],
                "eeg_channel_count": run["eeg_channel_count"],
                "eog_channel_count": run["eog_channel_count"],
                "stim_channel_count": run["stim_channel_count"],
                "n_eeg": run["eeg_channel_count"],
                "n_eog": run["eog_channel_count"],
                "eeg_channels": ";".join(run["eeg_names"]),
                "eog_channels": ";".join(run["eog_names"]),
                "channel_names": ";".join(run["channel_names_moabb"]),
                "channel_types": ";".join(run["channel_types_moabb"]),
                "raw_classes": ";".join(run["raw_classes"]),
                "raw_y_values": ";".join(str(v) for v in run["raw_y_values"]),
                "raw_artifact_values": ";".join(str(v) for v in run["raw_artifact_values"]),
                "n_left_hand_769": run["n_left_hand"],
                "n_right_hand_770": run["n_right_hand"],
                "n_feet_771": run["n_feet"],
                "n_tongue_772": run["n_tongue"],
                "n_rejected_1023": run["n_rejected"],
                "n_class_trials": run["n_class_trials"],
                "gdf_code_meaning": json.dumps(GDF_MEANING),
                "dataset": DATASET_NAME,
            }
        )
    return pd.DataFrame(rows)


def save_subject_summary(table: pd.DataFrame, path: Path | None = None) -> Path:
    """Write results/subject1_summary.csv."""
    ensure_dirs()
    out = path or (RESULTS_DIR / "subject1_summary.csv")
    table.to_csv(out, index=False)
    return out
