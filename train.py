"""Training script for agricultural waste classification using MobileNetV2."""

from __future__ import annotations

import logging
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    DATASET_DIR,
    IMAGE_SIZE,
    MODEL_PATH,
    SEED,
    VALIDATION_SPLIT,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOGGER = logging.getLogger(__name__)


def load_datasets(dataset_dir: Path) -> tuple[tf.data.Dataset, tf.data.Dataset]:
    """Create train and validation datasets using an 80/20 split."""
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_dir}. "
            "Create class subfolders under data/raw/ before training."
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASS_NAMES,
        validation_split=VALIDATION_SPLIT,
        subset="training",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASS_NAMES,
        validation_split=VALIDATION_SPLIT,
        subset="validation",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.shuffle(1000).prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)
    return train_ds, val_ds


def build_model(num_classes: int) -> keras.Model:
    """Build a transfer-learning classifier using MobileNetV2 backbone."""
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.2),
            layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )

    base_model = keras.applications.MobileNetV2(
        input_shape=IMAGE_SIZE + (3,),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = keras.Input(shape=IMAGE_SIZE + (3,), name="input_image")
    x = data_augmentation(inputs)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs, outputs, name="waste_classifier_mobilenetv2")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def fine_tune_model(model: keras.Model, base_model_name: str = "mobilenetv2_1.00_224") -> None:
    """Optionally unfreeze top layers for fine-tuning after initial convergence."""
    base_model = model.get_layer(base_model_name)
    base_model.trainable = True

    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )


def train() -> None:
    """Run end-to-end training and save model as waste_model.h5."""
    train_ds, val_ds = load_datasets(DATASET_DIR)
    model = build_model(num_classes=len(CLASS_NAMES))

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH), monitor="val_accuracy", save_best_only=True
        ),
    ]

    LOGGER.info("Starting initial training phase...")
    model.fit(train_ds, validation_data=val_ds, epochs=12, callbacks=callbacks)

    LOGGER.info("Starting fine-tuning phase...")
    fine_tune_model(model)
    model.fit(train_ds, validation_data=val_ds, epochs=6, callbacks=callbacks)

    model.save(MODEL_PATH)
    LOGGER.info("Training complete. Model saved to %s", MODEL_PATH)


if __name__ == "__main__":
    train()
