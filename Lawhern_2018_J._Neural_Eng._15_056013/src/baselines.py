"""Reference CNNs and filter-bank CSP baseline for the SMR comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from inspect import signature

import mne
import numpy as np
from scipy.signal import butter, sosfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from src.paper_smr import MODEL_SFREQ


def build_reference_cnn(
    name: str,
    n_channels: int,
    n_samples: int,
    n_classes: int,
    dropout_rate: float,
):
    """Build the appendix DeepConvNet or ShallowConvNet architecture."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError("The reference CNN baselines require TensorFlow.") from exc

    layers = tf.keras.layers
    constraints = tf.keras.constraints
    inputs = layers.Input(shape=(n_channels, n_samples, 1))

    if name == "DeepConvNet":
        x = layers.Conv2D(25, (1, 5), kernel_constraint=constraints.max_norm(2.0, axis=(0, 1, 2)))(inputs)
        x = layers.Conv2D(
            25,
            (n_channels, 1),
            kernel_constraint=constraints.max_norm(2.0, axis=(0, 1, 2)),
        )(x)
        for filters in (None, 50, 100, 200):
            if filters is not None:
                x = layers.Conv2D(
                    filters,
                    (1, 5),
                    kernel_constraint=constraints.max_norm(2.0, axis=(0, 1, 2)),
                )(x)
            x = layers.BatchNormalization(epsilon=1e-5, momentum=0.9)(x)
            x = layers.Activation("elu")(x)
            x = layers.MaxPooling2D((1, 2), strides=(1, 2))(x)
            x = layers.Dropout(dropout_rate)(x)
        x = layers.Flatten()(x)
        outputs = layers.Dense(
            n_classes,
            kernel_constraint=constraints.max_norm(0.5),
        )(x)
    elif name == "ShallowConvNet":
        x = layers.Conv2D(
            40,
            (1, 13),
            kernel_constraint=constraints.max_norm(2.0, axis=(0, 1, 2)),
        )(inputs)
        x = layers.Conv2D(
            40,
            (n_channels, 1),
            use_bias=False,
            kernel_constraint=constraints.max_norm(2.0, axis=(0, 1, 2)),
        )(x)
        x = layers.BatchNormalization(epsilon=1e-5, momentum=0.9)(x)
        x = layers.Activation(tf.square)(x)
        x = layers.AveragePooling2D((1, 35), strides=(1, 7))(x)
        x = layers.Activation(
            lambda value: tf.math.log(tf.clip_by_value(value, 1e-7, 1e4))
        )(x)
        x = layers.Dropout(dropout_rate)(x)
        x = layers.Flatten()(x)
        outputs = layers.Dense(
            n_classes,
            kernel_constraint=constraints.max_norm(0.5),
        )(x)
    else:
        raise ValueError(f"Unknown reference CNN: {name}")

    outputs = layers.Activation("softmax")(outputs)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name=name)


FILTER_BANKS = tuple((low, low + 4) for low in range(4, 40, 4))
FBCSP_C_VALUES = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def _filter_epoch_bank(x: np.ndarray) -> list[np.ndarray]:
    bands = []
    for low, high in FILTER_BANKS:
        sos = butter(
            3,
            (low, high),
            btype="bandpass",
            fs=MODEL_SFREQ,
            output="sos",
        )
        bands.append(sosfilt(sos, x, axis=-1))
    return bands


@dataclass
class FBCSPModel:
    """Four one-vs-rest CSP/logistic models selected on validation accuracy."""

    csps: list[list[mne.decoding.CSP]]
    classifiers: list[LogisticRegression]
    selected_c: float
    n_classes: int

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        bank_data = _filter_epoch_bank(x)
        probabilities = []
        for class_csps, classifier in zip(self.csps, self.classifiers):
            features = np.concatenate(
                [
                    csp.transform(band_data)
                    for csp, band_data in zip(class_csps, bank_data)
                ],
                axis=1,
            )
            positive_index = int(np.flatnonzero(classifier.classes_ == 1)[0])
            probabilities.append(classifier.predict_proba(features)[:, positive_index])
        return np.column_stack(probabilities)


def fit_fbcsp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    n_classes: int,
    random_state: int,
) -> FBCSPModel:
    """Fit 4-class OVR FBCSP and select elastic-net C on validation accuracy."""
    train_banks = _filter_epoch_bank(x_train)
    validation_banks = _filter_epoch_bank(x_validation)
    train_features = []
    validation_features = []
    all_csps = []

    for class_index in range(n_classes):
        binary_train = (y_train == class_index).astype(np.int64)
        class_csps = []
        class_train_features = []
        class_validation_features = []
        for train_band, validation_band in zip(train_banks, validation_banks):
            csp = mne.decoding.CSP(
                n_components=4,
                reg="ledoit_wolf",
                log=True,
                norm_trace=False,
            )
            with mne.utils.use_log_level("ERROR"):
                csp.fit(train_band, binary_train)
            class_csps.append(csp)
            class_train_features.append(csp.transform(train_band))
            class_validation_features.append(csp.transform(validation_band))
        all_csps.append(class_csps)
        train_features.append(np.concatenate(class_train_features, axis=1))
        validation_features.append(np.concatenate(class_validation_features, axis=1))

    best_accuracy = -1.0
    best_c = FBCSP_C_VALUES[0]
    best_classifiers = []
    for c_value in FBCSP_C_VALUES:
        classifiers = []
        class_probabilities = []
        for class_index in range(n_classes):
            parameters = signature(LogisticRegression).parameters
            regularization = (
                {"penalty": "elasticnet", "solver": "saga", "C": c_value}
                if "penalty" in parameters
                else {"alpha": 1.0 / c_value}
            )
            classifier = LogisticRegression(
                **regularization,
                l1_ratio=0.95,
                max_iter=3000,
                tol=1e-3,
                random_state=random_state + class_index,
            )
            binary_train = (y_train == class_index).astype(np.int64)
            classifier.fit(train_features[class_index], binary_train)
            positive_index = int(np.flatnonzero(classifier.classes_ == 1)[0])
            class_probabilities.append(
                classifier.predict_proba(validation_features[class_index])[
                    :, positive_index
                ]
            )
            classifiers.append(classifier)
        validation_prediction = np.argmax(
            np.column_stack(class_probabilities),
            axis=1,
        )
        validation_accuracy = accuracy_score(y_validation, validation_prediction)
        if validation_accuracy > best_accuracy:
            best_accuracy = float(validation_accuracy)
            best_c = c_value
            best_classifiers = classifiers

    return FBCSPModel(
        csps=all_csps,
        classifiers=best_classifiers,
        selected_c=best_c,
        n_classes=n_classes,
    )
