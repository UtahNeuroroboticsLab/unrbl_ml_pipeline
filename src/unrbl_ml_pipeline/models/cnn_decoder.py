"""Causal Conv1D decoder for iEMG prosthesis control.

Author: Leonardo M. Ferrisi
Date: 2026-10-29

Architecture: causal Conv1D -> [BatchNorm] -> ReLU -> global average pool
-> Dense(relu) -> Dense(linear) -> [deadband] -> de-normalization.
"""

name = "cnn_decoder"
description = "Causal Conv1D decoder for iEMG prosthesis control"
paper = "Ferrisi (in preparation)"
model_type = "keras"

default_config = {
    "preprocessing_steps": [
        "load_kdf",
        "quality_filter",
        "split_by_detected_trial_deadzone",
        "normalize",
        "window",
    ],
    "model": {"window_size": 30, "prediction_lag_samples": 0},
    "data": {"beta_threshold": 0.2},
    "optimizer": "adam",
    "learning_rate": 0.000001,
    "epochs": 1000,
    "batch_size": 256,
    "loss": {"type": "rmse"},
    "split": {
        "test_size": 0.15, "val_size": 0.15, "random_state": 42,
        "trial_detection": {
            "min_trial_len": 10, "min_peak": 0.5, "merge_gap": 0,
            "active_eps": 1e-9, "non_trial_policy": "train",
        },
    },
    "early_stopping_patience": 500,
    "reduce_lr_patience": 8,
    "architecture": {
        "conv_filters": 256,
        "conv_kernel_size": 8,
        "use_batch_norm": True,
        "dense_units": 100,
        "dropout": 0.2,
        "use_deadband_activation_output": False,
    },
    "postprocessing": {
        "deadband": {"enabled": False, "threshold": 0.04},
        "latching_filter": {"enabled": False},
    },
}


def _deadband_activation(x, thresh=0.1):
    """Deadband activation: zero for |x| < thresh, passthrough otherwise."""
    import tensorflow as tf
    return tf.where(tf.abs(x) < thresh, tf.zeros_like(x), x)


def build(input_shape, num_classes, norm_stats=None, **config):
    """Return an uncompiled causal Conv1D decoder model.

    Parameters
    ----------
    input_shape : tuple
        ``(window_size, num_features)``.
    num_classes : int
        Number of kinematic DOFs to decode.
    norm_stats : object, optional
        Object with ``.feat_mean``, ``.feat_std``, ``.kin_mean``, ``.kin_std``.
    **config
        Architecture overrides (merged with ``default_config["architecture"]``).
    """
    import keras
    from keras import layers

    arch = dict(default_config["architecture"])
    arch.update(config.get("architecture", {}))
    conv_filters = arch.get("conv_filters", 64)
    conv_kernel_size = arch.get("conv_kernel_size", 8)
    use_batch_norm = arch.get("use_batch_norm", True)
    dense_units = arch.get("dense_units", 50)
    dropout = arch.get("dropout", 0.0)
    use_deadband = arch.get("use_deadband_activation_output", False)

    window_size = input_shape[0] if len(input_shape) >= 2 else input_shape[-1]
    num_features = input_shape[-1]
    num_dofs = num_classes

    inputs = keras.Input(shape=(window_size, num_features), name="features")

    x = inputs

    # Frozen normalization baked into the graph
    if norm_stats is not None:
        x = layers.Normalization(
            axis=-1,
            mean=norm_stats.feat_mean.tolist(),
            variance=(norm_stats.feat_std ** 2).tolist(),
            name="feature_normalization",
        )(x)

    x = layers.Conv1D(
        filters=conv_filters,
        kernel_size=conv_kernel_size,
        padding="causal",
        use_bias=not use_batch_norm,
        name="causal_conv1d",
    )(x)
    if use_batch_norm:
        x = layers.BatchNormalization(name="conv_bn")(x)
    x = layers.ReLU(name="conv_relu")(x)
    if dropout:
        x = layers.Dropout(dropout, name="conv_dropout")(x)

    # Collapse the temporal axis into a single feature vector per window
    x = layers.GlobalAveragePooling1D(name="temporal_pool")(x)

    # Readout head
    x = layers.Dense(dense_units, activation="relu", name="dense_relu")(x)
    y_norm = layers.Dense(
        num_dofs, activation="linear", name="dense_linear"
    )(x)

    # De-normalize and optional deadband
    prediction = y_norm
    if norm_stats is not None:
        prediction = layers.Rescaling(
            scale=norm_stats.kin_std.tolist(),
            offset=norm_stats.kin_mean.tolist(),
            name="denormalize_output",
        )(prediction)
    if use_deadband:
        prediction = keras.ops.where(
            keras.ops.abs(prediction) < 0.1,
            keras.ops.zeros_like(prediction), prediction,
        )

    return keras.Model(
        inputs=inputs, outputs=prediction, name="cnn_decoder"
    )


def build_trajectory_wrapper(
    base_model, trajectory_length, learning_rate, loss_fn, metrics=None
):
    """TimeDistributed wrapper for trajectory losses (jerk penalty etc.).

    Input:  ``[batch, trajectory_length, window_size, num_features]``
    Output: ``[batch, trajectory_length, num_dofs]``
    """
    import keras
    from keras import layers

    trajectory_length = int(trajectory_length)
    if trajectory_length < 4:
        raise ValueError(
            "trajectory_length must be >= 4 for jerk computation, "
            f"got {trajectory_length}."
        )

    inp_shape = base_model.input_shape
    window_size = inp_shape[1]
    num_features = inp_shape[2]

    inp = keras.Input(
        shape=(trajectory_length, window_size, num_features),
        name="trajectory_feature_windows",
    )
    pred_seq = layers.TimeDistributed(
        base_model, name="shared_decoder_over_trajectory"
    )(inp)

    training_model = keras.Model(
        inp, pred_seq, name="trajectory_training_wrapper"
    )

    lr_schedule = keras.optimizers.schedules.ExponentialDecay(
        float(learning_rate), decay_steps=100000, decay_rate=0.96,
        staircase=True,
    )
    training_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr_schedule),
        loss=loss_fn,
        metrics=metrics or [],
    )
    return training_model


# Validated KDF objectives; array-based Keras training remains independent.
supported_objectives = {'reset': ('mse', 'rmse', 'huber', 'idle_weighted_mse')}
