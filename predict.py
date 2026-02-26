"""Prediction utility for a single agricultural waste image."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config import CLASS_NAMES, IMAGE_SIZE, MODEL_PATH
from src.postprocess import build_response


def preprocess_image(image_path: Path) -> tf.Tensor:
    """Load and preprocess image to model input tensor."""
    image = tf.keras.utils.load_img(image_path, target_size=IMAGE_SIZE)
    image_arr = tf.keras.utils.img_to_array(image)
    return tf.expand_dims(image_arr, axis=0)


def predict_image(image_path: Path, model_path: Path = MODEL_PATH) -> dict[str, str | float]:
    """Run inference and return enriched prediction output."""
    model = tf.keras.models.load_model(model_path)
    image_tensor = preprocess_image(image_path)

    probs = model.predict(image_tensor, verbose=0)[0]
    class_idx = int(np.argmax(probs))
    crop_type = CLASS_NAMES[class_idx]
    return build_response(crop_type)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict agricultural waste type and reuse value.")
    parser.add_argument("image", type=Path, help="Path to input image.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Path to waste_model.h5.")
    args = parser.parse_args()

    result = predict_image(args.image, args.model)
    print(result)


if __name__ == "__main__":
    main()
