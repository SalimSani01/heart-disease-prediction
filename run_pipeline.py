# ============================================================
# run_pipeline.py
# Master script — runs the full ML pipeline end to end:
#   1. Load data
#   2. Inspect & preprocess
#   3. Compare models
#   4. Evaluate best model
#   5. Tune with GridSearchCV
#   6. Save model + scaler
#
# Run from project root:
#   python run_pipeline.py
# ============================================================

import os
import sys

# Make sure src/ is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocess import load_data, inspect_data, preprocess, FEATURE_NAMES
from train import (
    get_models, compare_models, evaluate_model,
    plot_feature_importance, tune_random_forest, save_model
)

# ── Paths ─────────────────────────────────────────────────────
DATA_PATH   = os.path.join(os.path.dirname(__file__), "data", "heart.csv")
MODEL_PATH  = os.path.join(os.path.dirname(__file__), "model", "heart_model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "model", "scaler.pkl")


def main():
    print("\n" + "="*55)
    print("   HEART DISEASE PREDICTION — ML PIPELINE")
    print("="*55)

    # ── PHASE 2: Load data ────────────────────────────────────
    print("\n📂 PHASE 2 — Loading dataset...")
    df = load_data(DATA_PATH)

    # ── PHASE 3: EDA summary ──────────────────────────────────
    print("\n🔍 PHASE 3 — Data inspection...")
    inspect_data(df)

    # ── PHASE 4: Preprocess ───────────────────────────────────
    print("\n⚙️  PHASE 4 — Preprocessing...")
    X_train_s, X_test_s, y_train, y_test, X_train, X_test, scaler = preprocess(
        df, test_size=0.2, random_state=42, save_scaler=SCALER_PATH
    )

    # ── PHASE 5: Compare models ───────────────────────────────
    print("\n🤖 PHASE 5 — Training & comparing models...")
    models = get_models()
    results_df = compare_models(models, X_train_s, X_test_s, y_train, y_test)
    print("\nModel Comparison Results:")
    print(results_df.to_string(index=False))

    # ── PHASE 6: Evaluate best baseline ───────────────────────
    best_name = results_df.iloc[0]["Model"]
    best_baseline = models[best_name]
    print(f"\n📈 PHASE 6 — Evaluating best baseline model: {best_name}")
    evaluate_model(best_baseline, X_test_s, y_test, model_name=best_name)

    # Feature importance (Random Forest)
    rf_model = models.get("Random Forest")
    if rf_model is not None:
        print("\n📊 Plotting feature importances...")
        plot_feature_importance(rf_model, FEATURE_NAMES)

    # ── PHASE 7: Tune Random Forest ───────────────────────────
    print("\n🎛️  PHASE 7 — Hyperparameter tuning (Random Forest)...")
    best_rf = tune_random_forest(X_train_s, y_train, cv=5)

    # Evaluate tuned model
    print("\n📈 Evaluating tuned Random Forest...")
    evaluate_model(best_rf, X_test_s, y_test, model_name="Tuned Random Forest")

    # ── PHASE 8: Save model ───────────────────────────────────
    print("\n💾 PHASE 8 — Saving model...")
    save_model(best_rf, MODEL_PATH)

    print("\n" + "="*55)
    print("✅ PIPELINE COMPLETE!")
    print(f"   Model  → {MODEL_PATH}")
    print(f"   Scaler → {SCALER_PATH}")
    print("   Plots  → plots/")
    print("\n👉 Next step: run the web app with:")
    print("   streamlit run app/app.py")
    print("="*55 + "\n")


if __name__ == "__main__":
    main()
