# ============================================================
# src/preprocess.py
# Data loading, inspection, and preprocessing pipeline
# ============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os


# ── Feature metadata ──────────────────────────────────────────
FEATURE_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

FEATURE_LABELS = {
    "age":      "Age (years)",
    "sex":      "Sex (1=male, 0=female)",
    "cp":       "Chest Pain Type (0-3)",
    "trestbps": "Resting Blood Pressure (mmHg)",
    "chol":     "Serum Cholesterol (mg/dl)",
    "fbs":      "Fasting Blood Sugar > 120 mg/dl",
    "restecg":  "Resting ECG Results (0-2)",
    "thalach":  "Max Heart Rate Achieved",
    "exang":    "Exercise-Induced Angina (1=yes)",
    "oldpeak":  "ST Depression (Oldpeak)",
    "slope":    "Slope of ST Segment (0-2)",
    "ca":       "Major Vessels (0-3)",
    "thal":     "Thal (0=normal, 1=fixed, 2=reversible)",
}


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the Heart Disease CSV dataset.

    Args:
        filepath: Path to heart.csv

    Returns:
        Raw DataFrame with 14 columns (13 features + target)
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at: {filepath}\n"
            "Please download it from:\n"
            "  https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset\n"
            "and place it in the data/ folder."
        )

    df = pd.read_csv(filepath)

    # Basic validation
    expected_cols = FEATURE_NAMES + ["target"]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    print(f"✅ Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def inspect_data(df: pd.DataFrame) -> None:
    """Print a quick summary of the dataset."""
    print("\n" + "="*50)
    print("DATASET SUMMARY")
    print("="*50)
    print(f"Shape:          {df.shape}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"\nTarget distribution:")
    counts = df["target"].value_counts()
    for val, count in counts.items():
        label = "Disease" if val == 1 else "No Disease"
        pct = count / len(df) * 100
        print(f"  {val} ({label}): {count} ({pct:.1f}%)")
    print("\nData types:")
    print(df.dtypes.to_string())
    print("\nStatistical summary:")
    print(df.describe().round(2).to_string())
    print("="*50 + "\n")


def preprocess(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    save_scaler: str = None
):
    """
    Full preprocessing pipeline:
      1. Separate features (X) and label (y)
      2. Train / test split with stratification
      3. StandardScaler fit on train, transform both splits

    Args:
        df:           Raw DataFrame
        test_size:    Fraction for test set (default 0.2 = 20%)
        random_state: Reproducibility seed
        save_scaler:  If provided, save scaler to this path (.pkl)

    Returns:
        X_train_scaled, X_test_scaled, y_train, y_test,
        X_train (unscaled), X_test (unscaled), scaler
    """
    # ── Split features and label ──────────────────────────────
    X = df.drop("target", axis=1)
    y = df["target"]

    # ── Train / test split ────────────────────────────────────
    # stratify=y → preserve class ratio in both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

    # ── Feature scaling ───────────────────────────────────────
    # IMPORTANT: fit ONLY on training data, then transform both
    # Fitting on test data would cause data leakage!
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # Save scaler for inference
    if save_scaler:
        os.makedirs(os.path.dirname(save_scaler), exist_ok=True)
        joblib.dump(scaler, save_scaler)
        print(f"✅ Scaler saved → {save_scaler}")

    return X_train_scaled, X_test_scaled, y_train, y_test, X_train, X_test, scaler
