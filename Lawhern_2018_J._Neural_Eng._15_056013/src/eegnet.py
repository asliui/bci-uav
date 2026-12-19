"""EEGNet model builder following the compact architecture in Lawhern et al."""

from __future__ import annotations


def build_eegnet(
    n_channels: int,
    n_samples: int,
    n_classes: int,
    *,
    F1: int = 8,
    D: int = 2,
    kernel_length: int = 64,
    dropout_rate: float = 0.5,
):
    """Build EEGNet with temporal, depthwise spatial, and separable blocks.

    The input shape is ``(batch, channels, samples, 1)``. TensorFlow is loaded
    lazily so data inspection and syntax checks do not require it.
    """
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError(
            "EEGNet training requires TensorFlow; install this folder's "
            "requirements.txt in the active Python environment."
        ) from exc

    if min(n_channels, n_samples, n_classes, F1, D, kernel_length) < 1:
        raise ValueError("model dimensions and filter counts must be positive")
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError("dropout_rate must be in [0, 1)")

    layers = tf.keras.layers
    constraints = tf.keras.constraints
    inputs = layers.Input(shape=(n_channels, n_samples, 1))

    x = layers.Conv2D(
        F1,
        (1, kernel_length),
        padding="same",
        use_bias=False,
        name="temporal_conv",
    )(inputs)
    x = layers.BatchNormalization(axis=-1, name="temporal_bn")(x)
    x = layers.DepthwiseConv2D(
        (n_channels, 1),
        depth_multiplier=D,
        use_bias=False,
        depthwise_constraint=constraints.max_norm(1.0, axis=(0, 1, 2)),
        name="spatial_depthwise_conv",
    )(x)
    x = layers.BatchNormalization(axis=-1, name="spatial_bn")(x)
    x = layers.Activation("elu", name="spatial_elu")(x)
    x = layers.AveragePooling2D((1, 4), name="pool_1")(x)
    x = layers.Dropout(dropout_rate, name="dropout_1")(x)

    x = layers.SeparableConv2D(
        F1 * D,
        (1, 16),
        padding="same",
        use_bias=False,
        name="separable_conv",
    )(x)
    x = layers.BatchNormalization(axis=-1, name="separable_bn")(x)
    x = layers.Activation("elu", name="separable_elu")(x)
    x = layers.AveragePooling2D((1, 8), name="pool_2")(x)
    x = layers.Dropout(dropout_rate, name="dropout_2")(x)
    x = layers.Flatten(name="flatten")(x)
    outputs = layers.Dense(
        n_classes,
        kernel_constraint=constraints.max_norm(0.25),
        name="classifier_logits",
    )(x)
    outputs = layers.Activation("softmax", name="class_probabilities")(outputs)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="EEGNet")
