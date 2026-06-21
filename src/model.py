from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

from config import IMAGE_SIZE


def build_cnn(num_classes: int) -> tf.keras.Model:
    """A compact CNN built from scratch, regularized for the small noisy dataset."""
    inputs = layers.Input(shape=(IMAGE_SIZE[1], IMAGE_SIZE[0], 1))
    x = layers.Conv2D(16, 3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(96, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x) #add a penalty to the loss for having large weights.
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="scratch_grayscale_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
