"""Centralized configuration for the AI Waste Classification project."""

from __future__ import annotations

from pathlib import Path

# Model/input configuration
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
VALIDATION_SPLIT = 0.2
NUM_CLASSES = 4

# Dataset and model paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "data" / "raw"
MODEL_PATH = BASE_DIR / "waste_model.h5"
CLASS_NAMES = [
    "Rice Husk",
    "Wheat Straw",
    "Sugarcane Bagasse",
    "Vegetable Waste",
]
