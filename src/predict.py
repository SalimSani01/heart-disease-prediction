# ============================================================
# src/predict.py
# Inference helper — load model and make a single prediction
# ============================================================

import numpy as np
import joblib
import os


MODEL_PATH  = os.path.join(os.path.dirname(__file__), "..", "model", "heart_model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "scaler.pkl")

FEATURE_ORDER = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]


def load_model(model_path: str = MODEL_PATH, scaler_path: str = SCALER_PATH):
    """Load saved model and scaler from disk."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run run_pipeline.py first."
        )
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(
            f"Scaler not found at {scaler_path}. Run run_pipeline.py first."
        )
    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def predict(input_data: dict, model=None, scaler=None) -> dict:
    """
    Make a single prediction given a dictionary of feature values.

    Args:
        input_data: dict with keys matching FEATURE_ORDER
        model:      Loaded model (or None to load from disk)
        scaler:     Loaded scaler (or None to load from disk)

    Returns:
        dict with keys:
          - prediction (int):    0 or 1
          - label (str):         "No Disease" or "Heart Disease"
          - probability (float): probability of heart disease (0.0–1.0)
          - confidence (str):    formatted percentage string
    """
    if model is None or scaler is None:
        model, scaler = load_model()

    # Build feature array in the correct column order
    features = np.array([[input_data[f] for f in FEATURE_ORDER]])

    # Scale using the same scaler fitted during training
    features_scaled = scaler.transform(features)

    # Predict
    prediction  = int(model.predict(features_scaled)[0])
    probability = float(model.predict_proba(features_scaled)[0][1])

    return {
        "prediction":  prediction,
        "label":       "Heart Disease" if prediction == 1 else "No Disease",
        "probability": probability,
        "confidence":  f"{probability*100:.1f}%" if prediction == 1 else f"{(1-probability)*100:.1f}%",
    }


# ── Quick sanity check ────────────────────────────────────────
if __name__ == "__main__":
    # High-risk example (should predict disease)
    high_risk = {
        "age": 63, "sex": 1, "cp": 3, "trestbps": 145,
        "chol": 233, "fbs": 1, "restecg": 0, "thalach": 150,
        "exang": 0, "oldpeak": 2.3, "slope": 0, "ca": 0, "thal": 1
    }

    # Low-risk example (should predict no disease)
    low_risk = {
        "age": 35, "sex": 0, "cp": 1, "trestbps": 120,
        "chol": 180, "fbs": 0, "restecg": 0, "thalach": 170,
        "exang": 0, "oldpeak": 0.0, "slope": 2, "ca": 0, "thal": 2
    }

    for label, case in [("HIGH-RISK", high_risk), ("LOW-RISK", low_risk)]:
        result = predict(case)
        print(f"\n{label} CASE:")
        print(f"  Prediction:  {result['label']} ({result['prediction']})")
        print(f"  Probability: {result['probability']:.4f} → {result['confidence']}")
