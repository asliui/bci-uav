"""Run session-T EEGNet selection and one held-out session-E evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data import load_session_epochs
from src.eegnet import build_eegnet
from src.protocol import (
    BATCH_SIZE,
    CLASS_NAMES,
    DATASET_DIR,
    CV_SPLITS,
    EARLY_STOPPING_PATIENCE,
    EARLY_STOPPING_MIN_DELTA,
    EEGNET_VARIANTS,
    EPOCH_TMAX,
    EPOCH_TMIN,
    FILTER_HIGH_HZ,
    FILTER_LOW_HZ,
    FILTER_PHASE,
    MAX_EPOCHS,
    N_CLASSES,
    RANDOM_SEED,
    RESULTS_DIR,
    SUBJECTS,
    TEMPORAL_KERNEL_LENGTH,
    VALIDATION_FRACTION,
    VOLT_TO_MICROVOLT,
    set_random_seed,
)

_RUN_DIR: Path | None = None
_LOG_PATH: Path | None = None


def _to_model_input(x: np.ndarray) -> np.ndarray:
    scaled = (x * VOLT_TO_MICROVOLT).astype(np.float32, copy=False)
    return np.expand_dims(scaled, axis=-1)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=range(N_CLASSES), average="macro")
        ),
    }


def _fit_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    variant: dict,
    seed: int,
):
    import tensorflow as tf

    set_random_seed(seed)
    tf.keras.utils.set_random_seed(seed)
    model = build_eegnet(
        n_channels=x_train.shape[1],
        n_samples=x_train.shape[2],
        n_classes=N_CLASSES,
        F1=variant["F1"],
        D=variant["D"],
        kernel_length=TEMPORAL_KERNEL_LENGTH,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    callback = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=EARLY_STOPPING_PATIENCE,
        min_delta=EARLY_STOPPING_MIN_DELTA,
        restore_best_weights=True,
    )
    history = model.fit(
        _to_model_input(x_train),
        tf.keras.utils.to_categorical(y_train, N_CLASSES),
        validation_data=(
            _to_model_input(x_validation),
            tf.keras.utils.to_categorical(y_validation, N_CLASSES),
        ),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[callback],
        shuffle=True,
        verbose=0,
    )
    return model, history


def _cross_validate(
    subject: int,
    x: np.ndarray,
    y: np.ndarray,
    variant: dict,
    completed: set[tuple[int, str, int]],
    rows: list[dict],
) -> list[dict]:
    import tensorflow as tf

    splitter = StratifiedKFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    for fold, (train_indices, test_indices) in enumerate(
        splitter.split(np.zeros(len(y)), y),
        start=1,
    ):
        key = (subject, variant["name"], fold)
        if key in completed:
            continue
        fit_indices, validation_indices = train_test_split(
            train_indices,
            test_size=VALIDATION_FRACTION,
            random_state=RANDOM_SEED + fold,
            stratify=y[train_indices],
        )
        started = time.perf_counter()
        model, history = _fit_model(
            x[fit_indices],
            y[fit_indices],
            x[validation_indices],
            y[validation_indices],
            variant,
            RANDOM_SEED + subject * 100 + fold,
        )
        probabilities = model.predict(_to_model_input(x[test_indices]), verbose=0)
        scores = _metrics(y[test_indices], probabilities.argmax(axis=1))
        best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
        row = {
            "subject": subject,
            "model": variant["name"],
            "fold": fold,
            "n_test": len(test_indices),
            "epochs_trained": len(history.epoch),
            "best_epoch": best_epoch,
            "best_val_loss": float(min(history.history["val_loss"])),
            "training_seconds": round(time.perf_counter() - started, 2),
            **scores,
        }
        rows.append(row)
        completed.add(key)
        _write_csv(_RUN_DIR / "cv_session_T.csv", rows)
        _log(
            f"subject={subject} model={variant['name']} fold={fold}/{CV_SPLITS} "
            f"epochs={row['epochs_trained']} best_epoch={best_epoch} "
            f"accuracy={scores['accuracy']:.3f} kappa={scores['kappa']:.3f} "
            f"macro_f1={scores['macro_f1']:.3f} "
            f"elapsed={row['training_seconds']:.1f}s"
        )
        del model
        del history
        tf.keras.backend.clear_session()
    return rows


def _select_variant(rows: list[dict]) -> dict:
    means = {}
    for variant in EEGNET_VARIANTS:
        selected = [row for row in rows if row["model"] == variant["name"]]
        if not selected:
            raise RuntimeError(f"No session-T CV rows for {variant['name']}")
        per_subject = {}
        for row in selected:
            per_subject.setdefault(row["subject"], []).append(row["kappa"])
        subject_means = [
            float(np.mean([float(score) for score in scores]))
            for scores in per_subject.values()
        ]
        means[variant["name"]] = float(np.mean(subject_means))
    best = max(
        EEGNET_VARIANTS,
        key=lambda item: (means[item["name"]], -item["F1"]),
    )
    return best


def _evaluate_session_e(subject: int, variant: dict) -> tuple[dict, list[dict]]:
    import tensorflow as tf

    x_train, y_train, _ = load_session_epochs(subject, "T")
    x_test, y_test, artifacts = load_session_epochs(subject, "E")
    fit_indices, validation_indices = train_test_split(
        np.arange(len(y_train)),
        test_size=VALIDATION_FRACTION,
        random_state=RANDOM_SEED + subject,
        stratify=y_train,
    )
    started = time.perf_counter()
    model, history = _fit_model(
        x_train[fit_indices],
        y_train[fit_indices],
        x_train[validation_indices],
        y_train[validation_indices],
        variant,
        RANDOM_SEED + subject * 1000,
    )
    probabilities = model.predict(_to_model_input(x_test), verbose=0)
    y_pred = probabilities.argmax(axis=1)
    scores = _metrics(y_test, y_pred)
    result = {
        "subject": subject,
        "model": variant["name"],
        "n_test": len(y_test),
        "n_artifact_flags_retained": int(np.count_nonzero(artifacts)),
        "epochs_trained": len(history.epoch),
        "best_epoch": int(np.argmin(history.history["val_loss"]) + 1),
        **scores,
    }
    test_seconds = time.perf_counter() - started
    model_path = _RUN_DIR / "models" / f"subject_{subject:02d}_{variant['name'].replace(',', '_')}.keras"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    prediction_rows = [
        {
            "subject": subject,
            "trial": index + 1,
            "y_true": int(true),
            "y_true_name": CLASS_NAMES[int(true)],
            "y_pred": int(predicted),
            "y_pred_name": CLASS_NAMES[int(predicted)],
            "confidence": float(probability.max()),
        }
        for index, (true, predicted, probability) in enumerate(
            zip(y_test, y_pred, probabilities)
        )
    ]
    del model
    del history
    tf.keras.backend.clear_session()
    result["evaluation_seconds"] = round(test_seconds, 2)
    return result, prediction_rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        if not rows:
            stream.write("")
        else:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    temporary.replace(path)


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _log(message: str) -> None:
    print(message, flush=True)
    if _LOG_PATH is not None:
        with _LOG_PATH.open("a", encoding="utf-8") as stream:
            stream.write(message + "\n")


def _write_state(path: Path, state: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _summary_rows(rows: list[dict]) -> list[dict]:
    summary = []
    for metric in ("accuracy", "kappa", "macro_f1"):
        values = np.asarray([float(row[metric]) for row in rows], dtype=float)
        summary.append(
            {
                "metric": metric,
                "subjects": len(values),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            }
        )
    return summary


def main() -> None:
    global _RUN_DIR, _LOG_PATH

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        choices=SUBJECTS,
        default=list(SUBJECTS),
        help="subjects to run (default: all nine)",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="resume an interrupted run by its results subfolder path",
    )
    args = parser.parse_args()
    set_random_seed()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.resume is None:
        run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        _RUN_DIR = RESULTS_DIR / run_name
        _RUN_DIR.mkdir(parents=False, exist_ok=False)
        state = {
            "status": "running",
            "started_at": datetime.now().astimezone().isoformat(),
            "subjects": args.subjects,
            "dataset_dir": str(DATASET_DIR),
            "sampling_rate_hz": 250,
            "channels": 22,
            "classes": CLASS_NAMES,
            "filter_hz": [FILTER_LOW_HZ, FILTER_HIGH_HZ],
            "filter_phase": FILTER_PHASE,
            "filter_type": "FIR, firwin, continuous runs",
            "epoch_seconds_after_marker": [EPOCH_TMIN, EPOCH_TMAX],
            "random_seed": RANDOM_SEED,
            "cv_folds": CV_SPLITS,
            "models": list(EEGNET_VARIANTS),
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "temporal_kernel_samples": TEMPORAL_KERNEL_LENGTH,
            "model_input_units": "microvolts",
            "artifact_flagged_trials": "retained",
        }
        _write_state(_RUN_DIR / "run_state.json", state)
    else:
        _RUN_DIR = args.resume.resolve()
        if not _RUN_DIR.is_relative_to(RESULTS_DIR.resolve()):
            raise ValueError("resume directory must be inside this folder's results directory")
        state_path = _RUN_DIR / "run_state.json"
        if not state_path.is_file():
            raise FileNotFoundError(f"Missing run state file: {state_path}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["subjects"] != args.subjects:
            raise ValueError("Resume subjects must match the subjects in run_state.json")
        state["status"] = "running"
        _write_state(state_path, state)

    _LOG_PATH = _RUN_DIR / "run.log"
    _log(f"Run directory: {_RUN_DIR}")
    _log(f"Subjects: {args.subjects}")
    _log("CV: session T only; session E is held out until configuration selection.")

    cv_path = _RUN_DIR / "cv_session_T.csv"
    cv_rows = _read_csv(cv_path)
    completed = {
        (int(row["subject"]), row["model"], int(row["fold"]))
        for row in cv_rows
    }
    try:
        for subject in args.subjects:
            x_train, y_train, artifacts = load_session_epochs(subject, "T")
            _log(
                f"subject={subject} session=T epochs={x_train.shape} "
                f"artifact_flags_retained={np.count_nonzero(artifacts)}"
            )
            for variant in EEGNET_VARIANTS:
                _log(f"starting CV: subject={subject} model={variant['name']}")
                cv_rows = _cross_validate(
                    subject,
                    x_train,
                    y_train,
                    variant,
                    completed,
                    cv_rows,
                )

        chosen = _select_variant(cv_rows)
        selection = (
            f"Selected using mean subject-level Cohen's kappa on session T only: "
            f"{chosen['name']} (F1={chosen['F1']}, D={chosen['D']}).\n"
            "Session E was not used for model selection.\n"
        )
        (_RUN_DIR / "selection.txt").write_text(selection, encoding="utf-8")
        _log(selection.strip())

        test_path = _RUN_DIR / "evaluation_T_to_E.csv"
        test_rows = _read_csv(test_path)
        done_subjects = {int(row["subject"]) for row in test_rows}
        prediction_rows = _read_csv(_RUN_DIR / "session_E_predictions.csv")
        for subject in args.subjects:
            if subject in done_subjects:
                continue
            result, predictions = _evaluate_session_e(subject, chosen)
            test_rows.append(result)
            prediction_rows.extend(predictions)
            _write_csv(test_path, test_rows)
            _write_csv(_RUN_DIR / "session_E_predictions.csv", prediction_rows)
            _log(
                f"subject={subject} session=E accuracy={result['accuracy']:.3f} "
                f"kappa={result['kappa']:.3f} macro_f1={result['macro_f1']:.3f}"
            )
            del result, predictions

        _write_csv(_RUN_DIR / "evaluation_summary.csv", _summary_rows(test_rows))
        state["status"] = "complete"
        state["completed_at"] = datetime.now().astimezone().isoformat()
        state["selected_model"] = chosen["name"]
        _write_state(_RUN_DIR / "run_state.json", state)
        _log(f"All outputs saved under {_RUN_DIR}")
    except KeyboardInterrupt:
        state["status"] = "interrupted"
        state["interrupted_at"] = datetime.now().astimezone().isoformat()
        _write_state(_RUN_DIR / "run_state.json", state)
        _log(f"Interrupted; completed folds are saved. Resume with --resume {_RUN_DIR}")
        raise


if __name__ == "__main__":
    main()
