# AI Waste Classification (TensorFlow + Flask)

A production-ready AI pipeline to classify agricultural waste images and provide practical reuse recommendations.

## Features
- Upload an image of agricultural waste.
- Predicts one of:
  - Rice Husk
  - Wheat Straw
  - Sugarcane Bagasse
  - Vegetable Waste
- Returns:
  - `crop_type`
  - `usability` (Compost, Biogas, Animal Feed, Biochar)
  - `suggested_reuse`
  - `estimated_value` (₹/kg)
- Uses transfer learning with **MobileNetV2** on **224x224** images.
- Uses **80/20 train-validation split**.
- Includes **data augmentation**.
- Saves trained model as `waste_model.h5`.
- Exposes `POST /predict` API via Flask.

---

## Folder Structure

```text
aisample/
├── app.py                  # Flask API for inference
├── train.py                # Model training pipeline
├── predict.py              # CLI single-image inference
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── config.py           # Config/constants
│   └── postprocess.py      # Business mapping and response shaping
└── data/
    └── raw/
        ├── Rice Husk/
        ├── Wheat Straw/
        ├── Sugarcane Bagasse/
        └── Vegetable Waste/
```

> Place images in class-named subfolders inside `data/raw/`.

---

## 1) Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 2) Train Model

```bash
python train.py
```

This will:
- Load data from `data/raw/`
- Split train/validation as 80/20
- Train MobileNetV2-based classifier with augmentation
- Save best model to `waste_model.h5`

---

## 3) Run Local Prediction (CLI)

```bash
python predict.py /path/to/sample.jpg --model waste_model.h5
```

---

## 4) Run Flask API

```bash
python app.py
```

Server runs at: `http://localhost:5000`

### Endpoint

`POST /predict`

- Content-Type: `multipart/form-data`
- Field name: `image`

Example curl:

```bash
curl -X POST http://localhost:5000/predict \
  -F "image=@/path/to/sample.jpg"
```

---

## Sample JSON Response

```json
{
  "crop_type": "Sugarcane Bagasse",
  "usability": "Biogas",
  "suggested_reuse": "Use as feedstock in anaerobic digestion for methane-rich biogas production.",
  "estimated_value": 7.2
}
```

---

## Notes for Production
- Keep `waste_model.h5` versioned in a model registry (recommended) rather than Git.
- Add authentication/rate limiting for public API deployment.
- Add monitoring for request latency and prediction drift.
