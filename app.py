"""Flask API for AI Waste Classification."""

from __future__ import annotations

import io
import logging

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request
from PIL import Image

from src.config import CLASS_NAMES, IMAGE_SIZE, MODEL_PATH
from src.postprocess import build_response

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOGGER = logging.getLogger(__name__)

app = Flask(__name__)
model = tf.keras.models.load_model(MODEL_PATH)


def preprocess_uploaded_image(file_bytes: bytes) -> tf.Tensor:
    """Validate and preprocess uploaded image bytes to tensor."""
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    image = image.resize(IMAGE_SIZE)
    image_arr = np.array(image, dtype=np.float32)
    return tf.expand_dims(image_arr, axis=0)


@app.route("/predict", methods=["POST"])
def predict() -> tuple:
    """Handle image upload and return waste classification JSON response."""
    if "image" not in request.files:
        return jsonify({"error": "Missing image file. Use multipart/form-data with key 'image'."}), 400

    image_file = request.files["image"]
    if image_file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    try:
        input_tensor = preprocess_uploaded_image(image_file.read())
        probs = model.predict(input_tensor, verbose=0)[0]
        class_idx = int(np.argmax(probs))
        crop_type = CLASS_NAMES[class_idx]
        return jsonify(build_response(crop_type)), 200
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("Prediction error: %s", exc)
        return jsonify({"error": "Prediction failed. Ensure the uploaded file is a valid image."}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
