"""Run paper-aligned within- and cross-subject SMR analyses."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
import tensorflow as tf

from src.baselines import build_reference_cnn, fit_fbcsp
from src.eegnet import build_eegnet
from src.paper_smr import (
    BATCH_SIZE,
    CLASS_NAMES,
    CROSS_SUBJECT_DROPOUT,
    EMA_DECAY,
    EPOCH_TMAX_AFTER_CUE,
    EPOCH_TMIN_AFTER_CUE,
    HIGH_HZ,
    LOW_HZ,
    MAX_EPOCHS,
    MODEL_SFREQ,
    N_BLOCKS,
    N_CLASSES,
    N_CROSS_SUBJECT_REPEATS,
    PAPER_RESULTS_DIR,
    RANDOM_SEED,
    SUBJECTS,
    TEMPORAL_KERNEL_LENGTH,
    WITHIN_DROPOUT,
    BUTTERWORTH_ORDER,
    load_paper_smr_session,
    make_within_subject_blocks,
)

EEGNET_VARIANTS = (
    {"name": "EEGNet-4,2", "F1": 4, "D": 2},
    {"name": "EEGNet-8,2", "F1": 8, "D": 2},
)
CNN_BASELINES = ("DeepConvNet", "ShallowConvNet")
ALL_MODELS = tuple(
    variant["name"] for variant in EEGNET_VARIANTS
) + CNN_BASELINES + ("FBCSP",)
RUN_DIR: Path
LOG_PATH: Path


def _model_input(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float32, copy=False)[..., np.newaxis]


def _scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=range(N_CLASSES), average="macro")
        ),
    }


def _fit(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    variant: dict,
    subject: int,
    fold: int,
    model_name: str,
    dropout_rate: float,
):
    seed = RANDOM_SEED + subject * 100 + fold
    tf.keras.utils.set_random_seed(seed)
    if model_name.startswith("EEGNet"):
        model = build_eegnet(
            n_channels=x_train.shape[1],
            n_samples=x_train.shape[2],
            n_classes=N_CLASSES,
            F1=variant["F1"],
            D=variant["D"],
            kernel_length=TEMPORAL_KERNEL_LENGTH,
            dropout_rate=dropout_rate,
        )
    else:
        model = build_reference_cnn(
            model_name,
            n_channels=x_train.shape[1],
            n_samples=x_train.shape[2],
            n_classes=N_CLASSES,
            dropout_rate=dropout_rate,
        )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(RUN_DIR / "temp_best.weights.h5"),
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=True,
        verbose=0,
    )
    history = model.fit(
        _model_input(x_train),
        tf.keras.utils.to_categorical(y_train, N_CLASSES),
        validation_data=(
            _model_input(x_validation),
            tf.keras.utils.to_categorical(y_validation, N_CLASSES),
        ),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        callbacks=[checkpoint],
        verbose=0,
    )
    model.load_weights(RUN_DIR / "temp_best.weights.h5")
    (RUN_DIR / "temp_best.weights.h5").unlink()
    return model, history


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        if rows:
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
    with LOG_PATH.open("a", encoding="utf-8") as stream:
        stream.write(message + "\n")


def _write_state(path: Path, state: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _summary(rows: list[dict]) -> list[dict]:
    summary = []
    for analysis in ("within", "cross"):
        analysis_rows = [row for row in rows if row["analysis"] == analysis]
        for model_name in ALL_MODELS:
            model_rows = [row for row in analysis_rows if row["model"] == model_name]
            if not model_rows:
                continue
            values = np.asarray([float(row["accuracy"]) for row in model_rows])
            summary.append(
                {
                    "analysis": analysis,
                    "model": model_name,
                    "subjects_or_targets": len(
                        {int(row["subject"]) for row in model_rows}
                    ),
                    "folds": len(model_rows),
                    "accuracy_mean": float(values.mean()),
                    "accuracy_2se": (
                        float(2 * values.std(ddof=1) / np.sqrt(len(values)))
                        if len(values) > 1
                        else 0.0
                    ),
                    "accuracy_fold_std": (
                        float(values.std(ddof=1)) if len(values) > 1 else 0.0
                    ),
                }
            )
    return summary


def _fit_and_score(
    analysis: str,
    subject: int,
    fold: int,
    x: np.ndarray,
    y: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    test_indices: np.ndarray,
    model_name: str,
    variant: dict | None,
    dropout_rate: float,
    metadata: dict,
) -> tuple[dict, list[dict]]:
    started = time.perf_counter()
    if model_name == "FBCSP":
        model = fit_fbcsp(
            x[train_indices],
            y[train_indices],
            x[validation_indices],
            y[validation_indices],
            N_CLASSES,
            RANDOM_SEED + subject * 100 + fold,
        )
        probabilities = model.predict_proba(x[test_indices])
        epochs_trained = 0
        best_epoch = 0
        best_validation_loss = ""
        model_selection = f"validation accuracy; C={model.selected_c}"
    else:
        model, history = _fit(
            x[train_indices],
            y[train_indices],
            x[validation_indices],
            y[validation_indices],
            variant,
            subject,
            fold,
            model_name,
            dropout_rate
            if model_name.startswith("EEGNet")
            else WITHIN_DROPOUT,
        )
        probabilities = model.predict(_model_input(x[test_indices]), verbose=0)
        epochs_trained = len(history.epoch)
        best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
        best_validation_loss = float(min(history.history["val_loss"]))
        model_selection = "minimum validation loss"
        weight_dir = RUN_DIR / "fold_weights" / analysis
        weight_dir.mkdir(parents=True, exist_ok=True)
        safe_name = model_name.replace(",", "_")
        model.save_weights(
            weight_dir / f"subject_{subject:02d}_{safe_name}_fold_{fold}.weights.h5"
        )

    y_pred = probabilities.argmax(axis=1)
    score = _scores(y[test_indices], y_pred)
    result = {
        "analysis": analysis,
        "subject": subject,
        "model": model_name,
        "fold": metadata.get("fold", fold),
        **metadata,
        "n_train": len(train_indices),
        "n_validation": len(validation_indices),
        "n_test": len(test_indices),
        "epochs_trained": epochs_trained,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "model_selection": model_selection,
        "training_seconds": round(time.perf_counter() - started, 2),
        **score,
    }
    predictions = [
        {
            "analysis": analysis,
            "subject": subject,
            "model": model_name,
            "fold": metadata.get("fold", fold),
            **metadata,
            "trial_index_in_session": int(index + 1),
            "true_label": int(y_true),
            "true_class": CLASS_NAMES[int(y_true)],
            "predicted_label": int(y_hat),
            "predicted_class": CLASS_NAMES[int(y_hat)],
            "confidence": float(probability.max()),
        }
        for index, y_true, y_hat, probability in zip(
            test_indices,
            y[test_indices],
            y_pred,
            probabilities,
        )
    ]
    if model_name != "FBCSP":
        del model, history
        tf.keras.backend.clear_session()
    return result, predictions


def _within_folds(n_trials: int):
    blocks = make_within_subject_blocks(n_trials)
    for test_block in range(N_BLOCKS):
        validation_block = (test_block + 1) % N_BLOCKS
        train_blocks = [
            index
            for index in range(N_BLOCKS)
            if index not in (test_block, validation_block)
        ]
        yield (
            np.concatenate([blocks[index] for index in train_blocks]),
            blocks[validation_block],
            blocks[test_block],
            {
                "train_blocks": " ".join(str(index + 1) for index in train_blocks),
                "validation_block": validation_block + 1,
                "test_block": test_block + 1,
                "repeat": 1,
            },
        )


def _cross_folds(target: int, subjects: list[int], repeat: int):
    eligible = [subject for subject in subjects if subject != target]
    rng = random.Random(RANDOM_SEED + target * 100 + repeat)
    rng.shuffle(eligible)
    train_subjects = sorted(eligible[:5])
    validation_subjects = sorted(eligible[5:])
    return train_subjects, validation_subjects


def main() -> None:
    global LOG_PATH, RUN_DIR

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
    parser.add_argument(
        "--analysis",
        choices=("within", "cross", "all"),
        default="all",
        help="analysis protocol(s) to run",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODELS + ("all",),
        default=["all"],
        help="models to compare (default: all)",
    )
    args = parser.parse_args()

    PAPER_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    selected_models = ALL_MODELS if "all" in args.models else tuple(args.models)
    analyses = ("within", "cross") if args.analysis == "all" else (args.analysis,)
    if args.resume is None:
        RUN_DIR = PAPER_RESULTS_DIR / datetime.now().strftime("paper_%Y%m%d_%H%M%S")
        RUN_DIR.mkdir(parents=False, exist_ok=False)
        state = {
            "status": "running",
            "analysis": analyses,
            "started_at": datetime.now().astimezone().isoformat(),
            "subjects": args.subjects,
            "models": selected_models,
            "preprocessing": {
                "resample_hz": MODEL_SFREQ,
                "filter": f"{BUTTERWORTH_ORDER}rd-order causal Butterworth {LOW_HZ}-{HIGH_HZ} Hz",
                "ema_decay": EMA_DECAY,
                "epoch_seconds_after_cue": [
                    EPOCH_TMIN_AFTER_CUE,
                    EPOCH_TMAX_AFTER_CUE,
                ],
            },
            "raw_dataset": "BCI Competition IV-2a (MOABB BNCI2014_001 MAT files)",
            "source_sampling_rate_hz": 250,
            "model_sampling_rate_hz": MODEL_SFREQ,
            "channels": 22,
            "classes": CLASS_NAMES,
            "bandpass_hz": [LOW_HZ, HIGH_HZ],
            "cue_relative_epoch_seconds": [
                EPOCH_TMIN_AFTER_CUE,
                EPOCH_TMAX_AFTER_CUE,
            ],
            "temporal_kernel_samples": TEMPORAL_KERNEL_LENGTH,
            "dropout_within": WITHIN_DROPOUT,
            "dropout_cross": CROSS_SUBJECT_DROPOUT,
            "cv_folds": N_BLOCKS,
            "block_definition": (
                "Undocumented by the paper: concatenate the six imagery runs "
                "in recording order and split 288 trials into four consecutive "
                "equal blocks of 72."
            ),
            "fold_assignment": (
                "Two blocks train, the next cyclic block validates, and the "
                "remaining block tests; each block tests once."
            ),
            "max_epochs": MAX_EPOCHS,
            "batch_size": BATCH_SIZE,
            "optimizer": "Adam",
            "loss": "categorical_crossentropy",
            "validation_checkpoint": "restore the epoch with minimum validation loss",
            "artifact_flags": "retained and recorded, not used as class labels",
            "cross_subject_protocol": (
                "For each target, randomly select 5 of the other 8 subjects' "
                "session-T data for training and 3 for validation; use only "
                "the target's session-E data for testing; repeat 10 times."
            ),
            "reference_baselines": (
                "DeepConvNet and ShallowConvNet follow the paper appendix; "
                "FBCSP follows the paper's 9 four-Hz filter banks, four CSP "
                "components per one-vs-rest class/band, Ledoit-Wolf shrinkage, "
                "and elastic-net logistic regression with validation selection."
            ),
            "deviations": (
                "Paper does not specify EMA epsilon, block boundaries, Adam "
                "batch size, or exact FBCSP regularization grid. EMA epsilon "
                "1e-4 follows Braindecode; four chronological blocks are used; "
                "batch size 16; FBCSP C grid is recorded per fold."
            ),
        }
        _write_state(RUN_DIR / "run_state.json", state)
    else:
        RUN_DIR = args.resume.resolve()
        if not RUN_DIR.is_relative_to(PAPER_RESULTS_DIR.resolve()):
            raise ValueError("resume directory must be inside results/paper_smr")
        state_path = RUN_DIR / "run_state.json"
        if not state_path.is_file():
            raise FileNotFoundError(f"Missing run state file: {state_path}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["subjects"] != args.subjects:
            raise ValueError("Resume subjects must match the run state")
        if state["analysis"] != list(analyses) or state["models"] != list(selected_models):
            raise ValueError("Resume analysis and models must match run_state.json")
        state["status"] = "running"
        _write_state(state_path, state)

    LOG_PATH = RUN_DIR / "run.log"
    _log(f"Run directory: {RUN_DIR}")
    _log(f"Analyses: {analyses}; models: {selected_models}")
    _log("Preprocessing: causal third-order Butterworth and EMA standardization.")

    results_path = RUN_DIR / "fold_scores.csv"
    predictions_path = RUN_DIR / "predictions.csv"
    rows = _read_csv(results_path)
    predictions = _read_csv(predictions_path)
    completed = {
        (
            row["analysis"],
            int(row["subject"]),
            row["model"],
            int(row["repeat"]),
            int(row["fold"]),
        )
        for row in rows
    }

    try:
        dataset_subjects = SUBJECTS if "cross" in analyses else args.subjects
        sessions = {
            (subject, session): load_paper_smr_session(subject, session)
            for subject in dataset_subjects
            for session in (
                ("T", "E") if "cross" in analyses and subject in args.subjects
                else ("T",)
            )
        }
        for subject in dataset_subjects:
            x, y, artifacts, _ = sessions[(subject, "T")]
            _log(
                f"subject={subject} session=T shape={x.shape} "
                f"class_counts={np.bincount(y, minlength=N_CLASSES).tolist()} "
                f"artifact_flags={int(artifacts.sum())}"
            )

        model_specs = [
            (variant["name"], variant)
            for variant in EEGNET_VARIANTS
            if variant["name"] in selected_models
        ]
        model_specs.extend(
            (name, None) for name in CNN_BASELINES if name in selected_models
        )
        if "FBCSP" in selected_models:
            model_specs.append(("FBCSP", None))

        if "within" in analyses:
            for subject in args.subjects:
                x, y, _, _ = sessions[(subject, "T")]
                for fold, (train, validation, test, metadata) in enumerate(
                    _within_folds(len(y)), start=1
                ):
                    for model_name, variant in model_specs:
                        key = ("within", subject, model_name, 1, fold)
                        if key in completed:
                            continue
                        result, fold_predictions = _fit_and_score(
                            "within",
                            subject,
                            fold,
                            x,
                            y,
                            train,
                            validation,
                            test,
                            model_name,
                            variant,
                            WITHIN_DROPOUT,
                            metadata,
                        )
                        rows.append(result)
                        predictions.extend(fold_predictions)
                        completed.add(key)
                        _write_csv(results_path, rows)
                        _write_csv(predictions_path, predictions)
                        _log(
                            f"within subject={subject} model={model_name} "
                            f"fold={fold}/{N_BLOCKS} accuracy={result['accuracy']:.3f} "
                            f"elapsed={result['training_seconds']:.1f}s"
                        )

        if "cross" in analyses:
            for target in args.subjects:
                test_x, test_y, _, _ = sessions[(target, "E")]
                for repeat in range(1, N_CROSS_SUBJECT_REPEATS + 1):
                    train_subjects, validation_subjects = _cross_folds(
                        target, list(SUBJECTS), repeat
                    )
                    train_x = np.concatenate(
                        [sessions[(subject, "T")][0] for subject in train_subjects]
                    )
                    train_y = np.concatenate(
                        [sessions[(subject, "T")][1] for subject in train_subjects]
                    )
                    validation_x = np.concatenate(
                        [
                            sessions[(subject, "T")][0]
                            for subject in validation_subjects
                        ]
                    )
                    validation_y = np.concatenate(
                        [
                            sessions[(subject, "T")][1]
                            for subject in validation_subjects
                        ]
                    )
                    for model_name, variant in model_specs:
                        key = ("cross", target, model_name, repeat, 1)
                        if key in completed:
                            continue
                        metadata = {
                            "repeat": repeat,
                            "fold": 1,
                            "train_subjects": " ".join(map(str, train_subjects)),
                            "validation_subjects": " ".join(
                                map(str, validation_subjects)
                            ),
                        }
                        result, fold_predictions = _fit_and_score(
                            "cross",
                            target,
                            repeat,
                            np.concatenate((train_x, validation_x, test_x)),
                            np.concatenate((train_y, validation_y, test_y)),
                            np.arange(len(train_y)),
                            np.arange(len(train_y), len(train_y) + len(validation_y)),
                            np.arange(len(train_y) + len(validation_y), len(train_y) + len(validation_y) + len(test_y)),
                            model_name,
                            variant,
                            CROSS_SUBJECT_DROPOUT,
                            metadata,
                        )
                        for prediction in fold_predictions:
                            prediction["trial_index_in_session"] = int(
                                prediction["trial_index_in_session"] - len(train_y) - len(validation_y)
                            )
                        rows.append(result)
                        predictions.extend(fold_predictions)
                        completed.add(key)
                        _write_csv(results_path, rows)
                        _write_csv(predictions_path, predictions)
                        _log(
                            f"cross target={target} repeat={repeat}/"
                            f"{N_CROSS_SUBJECT_REPEATS} model={model_name} "
                            f"accuracy={result['accuracy']:.3f} "
                            f"elapsed={result['training_seconds']:.1f}s"
                        )

        _write_csv(RUN_DIR / "summary.csv", _summary(rows))
        state["status"] = "complete"
        state["completed_at"] = datetime.now().astimezone().isoformat()
        _write_state(RUN_DIR / "run_state.json", state)
        _log(f"Completed. Results saved in {RUN_DIR}")
    except KeyboardInterrupt:
        state["status"] = "interrupted"
        state["interrupted_at"] = datetime.now().astimezone().isoformat()
        _write_state(RUN_DIR / "run_state.json", state)
        _log(f"Interrupted; completed folds are saved. Resume with --resume {RUN_DIR}")
        raise


if __name__ == "__main__":
    main()
