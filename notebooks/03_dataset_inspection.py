"""Steps 3.2 and 3.3: download BNCI2014_001 and inspect subject 1.

Run from the project root:

    python notebooks/03_dataset_inspection.py

Raw class names, y codes, and artifact flags are printed before they are
mapped to the BCI Competition IV-2a GDF codes (769, 770, 771, 772, 1023).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import DATASET_NAME, RANDOM_SEED, SUBJECTS, set_seed
from src.data_loading import (
    GDF_MEANING,
    build_summary_table,
    create_dataset,
    download_all_subjects,
    inspect_mat_runs,
    moabb_session_report,
    save_subject_summary,
    session_letter_from_path,
    verify_subjects_and_sessions,
)


def _print_mat_run(run: dict) -> None:
    print(f"  run {run['run']}:")
    print(f"    sampling rate: {run['sfreq_hz']} Hz")
    print(f"    X shape: {run['n_samples']} samples x {run['n_channels_in_file']} channels")
    print(f"    raw classes: {run['raw_classes']}")
    print(f"    raw y values: {run['raw_y_values']}")
    print(f"    raw artifact flag values: {run['raw_artifact_values']}")
    print(f"    trials per class (from y, before GDF mapping): {run['label_counts']}")
    print(f"    class trials: {run['n_class_trials']}")
    print(f"    rejected (nonzero artifact flag): {run['n_rejected']}")


def main() -> None:
    set_seed(RANDOM_SEED)
    print(f"Dataset: {DATASET_NAME}")
    print(f"Random seed: {RANDOM_SEED}")

    dataset = create_dataset()
    print(f"MOABB class: {type(dataset).__name__}")
    print(f"MOABB subject_list: {list(dataset.subject_list)}")
    print(f"MOABB dataset.event_id: {getattr(dataset, 'event_id', None)}")
    missing = [subject for subject in SUBJECTS if subject not in list(dataset.subject_list)]
    if missing:
        raise RuntimeError(f"MOABB subject list is missing {missing}")

    print("Downloading session files for subjects 1-9 (cached on later runs)...")
    files_by_subject = download_all_subjects(dataset)
    inventory = verify_subjects_and_sessions(files_by_subject)
    print(inventory.to_string(index=False))
    if not bool(inventory["has_T"].all() and inventory["has_E"].all()):
        raise RuntimeError("Not every subject has both session T and session E.")
    print("Verified: subjects 1-9 each have session T (train) and session E (eval).")

    subject_files = files_by_subject[1]
    print("Subject 1 files:")
    for path in subject_files:
        print(f"  session {session_letter_from_path(path)}: {path}")

    print("Loading subject 1 through MOABB to read channel types and event_id...")
    moabb_report = moabb_session_report(dataset, subject=1)

    tables = []
    for path in subject_files:
        letter = session_letter_from_path(path)
        print("=" * 72)
        print(f"Subject 1  session {letter}  file {path.name}")
        print("=" * 72)
        mat_runs = inspect_mat_runs(path)
        trial_runs = [run for run in mat_runs if run["has_trials"]]
        print(f"Runs in file: {len(mat_runs)}")
        print(f"Runs with class trials: {len(trial_runs)}")
        print("Raw run contents (printed before GDF code mapping):")
        for run in mat_runs:
            _print_mat_run(run)

        # Match this session letter to the MOABB session report.
        session_runs = None
        for session_key, session in moabb_report["sessions"].items():
            if session["letter"] != letter:
                continue
            session_runs = session["runs"]
            print(f"MOABB session key: {session_key!r}  runs loaded: {session['n_runs_loaded']}")
            first = session_runs[0]
            print(f"Sampling rate reported by MNE: {first['sfreq']} Hz")
            print("Channel names and types on the first loaded run (EOG set to type 'eog'):")
            for name, ctype in zip(first["ch_names"], first["ch_types"]):
                print(f"  {name}: {ctype}")
            print(f"EEG ({len(first['eeg'])}): {first['eeg']}")
            print(f"EOG ({len(first['eog'])}): {first['eog']}")
            print("Stim codes per loaded run (MNE find_events on STI):")
            for run in session_runs:
                print(
                    f"  run {run['run_name']}: n_events={run['n_events']} "
                    f"codes={run['stim_codes']} "
                    f"annotations={run['annotation_names']} "
                    f"artifact_annotations={run['n_artifact_annotations']}"
                    + (f" stim_error={run['stim_error']}" if run["stim_error"] else "")
                )
        if session_runs is None:
            raise RuntimeError(f"MOABB did not return session {letter} for subject 1.")

        print("GDF code glossary (competition codes corresponding to the labels above):")
        for code, meaning in GDF_MEANING.items():
            print(f"  {code}: {meaning}")
        table = build_summary_table(1, letter, path, mat_runs, session_runs)
        print("MAT run -> MOABB run (blank means MOABB did not load that run):")
        for row in table.itertuples(index=False):
            print(
                f"  original_run={row.original_run} moabb_run={row.moabb_run or '-'} "
                f"loaded={row.loaded_by_moabb} mat_ch={row.mat_channel_count} "
                f"moabb_ch={row.moabb_channel_count or '-'}"
            )
        tables.append(table)

    summary = pd.concat(tables, ignore_index=True)
    out = save_subject_summary(summary)
    print(f"Saved summary table: {out}")
    print(f"Summary rows: {len(summary)}")


if __name__ == "__main__":
    main()
