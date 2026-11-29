# ============================================================
# src/train.py
# Model training, evaluation, comparison, and tuning pipeline
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # non-interactive backend (safe for scripts)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc
)
from sklearn.model_selection import cross_val_score, GridSearchCV


# ── Helper: ensure plot directory exists ──────────────────────
PLOT_DIR = os.path.join(os.path.dirname(__file__), "..", "plots")
os.makedirs(PLOT_DIR, exist_ok=True)


# ============================================================
# 1. DEFINE ALL CANDIDATE MODELS
# ============================================================
def get_models() -> dict:
    """
    Return a dictionary of candidate classifiers.
    All models receive scaled data for a fair comparison.
    """
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM":                 SVC(probability=True, random_state=42),
        "KNN":                 KNeighborsClassifier(n_neighbors=5),
        "Decision Tree":       DecisionTreeClassifier(random_state=42),
        "Gradient Boosting":   GradientBoostingClassifier(random_state=42),
    }


# ============================================================
# 2. COMPARE MODELS
# ============================================================
def compare_models(
    models: dict,
    X_train, X_test, y_train, y_test,
    save_plot: bool = True
) -> pd.DataFrame:
    """
    Train every model and collect accuracy + cross-val scores.

    Returns:
        DataFrame with model comparison results
    """
    results = []

    print("\n" + "="*55)
    print(f"{'Model':<25} {'Test Acc':>10} {'CV Mean':>10} {'CV Std':>10}")
    print("="*55)

    for name, model in models.items():
        # Train
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Metrics
        test_acc = accuracy_score(y_test, y_pred)
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")

        results.append({
            "Model":    name,
            "Test Acc": round(test_acc * 100, 2),
            "CV Mean":  round(cv_scores.mean() * 100, 2),
            "CV Std":   round(cv_scores.std() * 100, 2),
        })

        print(f"{name:<25} {test_acc*100:>9.2f}% {cv_scores.mean()*100:>9.2f}% {cv_scores.std()*100:>9.2f}%")

    print("="*55)

    df_results = pd.DataFrame(results).sort_values("Test Acc", ascending=False)

    # ── Bar chart of model comparison ────────────────────────
    if save_plot:
        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.barh(
            df_results["Model"], df_results["Test Acc"],
            color=["#2E75B6" if i == 0 else "#A9C8E8" for i in range(len(df_results))],
            edgecolor="white"
        )
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=10)
        ax.set_xlabel("Test Accuracy (%)", fontsize=12)
        ax.set_title("Model Comparison — Heart Disease Classification", fontsize=14, fontweight="bold")
        ax.set_xlim(0, 105)
        ax.invert_yaxis()
        plt.tight_layout()
        path = os.path.join(PLOT_DIR, "model_comparison.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"📊 Plot saved → {path}")

    return df_results


# ============================================================
# 3. EVALUATE BEST MODEL IN DETAIL
# ============================================================
def evaluate_model(model, X_test, y_test, model_name: str = "Model") -> None:
    """
    Full evaluation:  classification report + confusion matrix + ROC curve
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    print(f"\n{'='*55}")
    print(f"DETAILED EVALUATION — {model_name}")
    print(f"{'='*55}")
    print(f"Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%\n")
    print(classification_report(y_test, y_pred, target_names=["No Disease", "Disease"]))

    # ── Confusion Matrix ──────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    disp = ConfusionMatrixDisplay(cm, display_labels=["No Disease", "Disease"])
    disp.plot(ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].set_title(f"Confusion Matrix — {model_name}", fontweight="bold")

    # ── ROC Curve ─────────────────────────────────────────────
    if y_prob is not None:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        axes[1].plot(fpr, tpr, color="#2E75B6", lw=2, label=f"AUC = {roc_auc:.3f}")
        axes[1].plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")
        axes[1].fill_between(fpr, tpr, alpha=0.1, color="#2E75B6")
        axes[1].set_xlabel("False Positive Rate", fontsize=12)
        axes[1].set_ylabel("True Positive Rate (Recall)", fontsize=12)
        axes[1].set_title("ROC Curve", fontweight="bold")
        axes[1].legend(fontsize=11)
        axes[1].set_xlim([0, 1])
        axes[1].set_ylim([0, 1.02])
        print(f"ROC-AUC Score: {roc_auc:.4f}")
    else:
        axes[1].text(0.5, 0.5, "No probability output", ha="center", va="center")

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "evaluation.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 Plot saved → {path}")


# ============================================================
# 4. FEATURE IMPORTANCE (Random Forest)
# ============================================================
def plot_feature_importance(model, feature_names: list) -> None:
    """Plot and save feature importances (for tree-based models)."""
    if not hasattr(model, "feature_importances_"):
        print("⚠️  This model does not expose feature_importances_. Skipping.")
        return

    importances = pd.Series(model.feature_importances_, index=feature_names)
    importances = importances.sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#2E75B6" if v > importances.median() else "#A9C8E8" for v in importances]
    importances.plot(kind="barh", ax=ax, color=colors, edgecolor="white")
    ax.set_xlabel("Importance Score", fontsize=12)
    ax.set_title("Feature Importances — Random Forest", fontsize=14, fontweight="bold")
    ax.axvline(importances.median(), color="red", linestyle="--", alpha=0.6, label="Median")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "feature_importance.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"📊 Plot saved → {path}")


# ============================================================
# 5. HYPERPARAMETER TUNING — GridSearchCV
# ============================================================
def tune_random_forest(X_train, y_train, cv: int = 5) -> RandomForestClassifier:
    """
    Run GridSearchCV over Random Forest hyperparameters.
    Returns the best fitted estimator.
    """
    param_grid = {
        "n_estimators":      [50, 100, 200],
        "max_depth":         [None, 5, 10, 15],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf":  [1, 2, 4],
    }

    base_model = RandomForestClassifier(random_state=42)

    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1,
    )

    print(f"\n🔍 Running GridSearchCV (cv={cv}) — this may take a minute...")
    grid_search.fit(X_train, y_train)

    print(f"\n✅ Best parameters: {grid_search.best_params_}")
    print(f"   Best CV accuracy: {grid_search.best_score_*100:.2f}%")

    return grid_search.best_estimator_


# ============================================================
# 6. SAVE MODEL
# ============================================================
def save_model(model, path: str) -> None:
    """Serialise the trained model to disk with joblib."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"✅ Model saved → {path}")
