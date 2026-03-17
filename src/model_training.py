"""
============================================================
 College Admission Prediction – Model Training & Evaluation
============================================================
Trains multiple regression models, evaluates them, and saves
a visual comparison along with a text report.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# Fix Windows console encoding
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── Styling ──────────────────────────────────────────────────
sns.set_theme(style="whitegrid")


# ─────────────────────────────────────────────────────────────
#  Data Preparation
# ─────────────────────────────────────────────────────────────
def prepare_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Split features / target, scale, and return train-test sets.
    Returns: X_train, X_test, y_train, y_test, scaler, feature_names
    """
    target = "Chance of Admit"
    features = [c for c in df.columns if c != target]

    X = df[features].values
    y = df[target].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler, features


# ─────────────────────────────────────────────────────────────
#  Model Definitions
# ─────────────────────────────────────────────────────────────
def get_models() -> dict:
    """Return a dictionary of model name -> estimator."""
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            random_state=42,
        ),
    }


# ─────────────────────────────────────────────────────────────
#  Training & Evaluation
# ─────────────────────────────────────────────────────────────
def evaluate_model(model, X_test, y_test):
    """Return a dict of regression metrics."""
    y_pred = model.predict(X_test)
    return {
        "MAE": mean_absolute_error(y_test, y_pred),
        "MSE": mean_squared_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "R2 Score": r2_score(y_test, y_pred),
        "Predictions": y_pred,
    }


def train_and_evaluate(
    df: pd.DataFrame, output_dir: str
) -> tuple[dict, dict, list[str]]:
    """
    Train all models, evaluate on test data, and return
    (trained_models, results, feature_names).
    """
    os.makedirs(output_dir, exist_ok=True)

    X_train, X_test, y_train, y_test, scaler, feature_names = prepare_data(df)

    models = get_models()
    results = {}
    trained = {}

    print("=" * 60)
    print("           MODEL TRAINING & EVALUATION")
    print("=" * 60)

    for name, model in models.items():
        print(f"\n  >> Training {name} ...")
        model.fit(X_train, y_train)
        trained[name] = (model, scaler)

        metrics = evaluate_model(model, X_test, y_test)
        results[name] = metrics

        # Cross-validation score
        cv_scores = cross_val_score(
            model, X_train, y_train, cv=5, scoring="r2"
        )

        print(f"    MAE      : {metrics['MAE']:.4f}")
        print(f"    MSE      : {metrics['MSE']:.4f}")
        print(f"    RMSE     : {metrics['RMSE']:.4f}")
        print(f"    R2 Score : {metrics['R2 Score']:.4f}")
        print(f"    CV R2 (5-fold) : {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

    # Save text report
    _save_report(results, output_dir)

    # Visualisations
    _plot_model_comparison(results, output_dir)
    _plot_actual_vs_predicted(results, y_test, output_dir)
    _plot_feature_importance(trained, feature_names, output_dir)

    print("\n  [OK] Model training complete!\n")
    return trained, results, feature_names


# ─────────────────────────────────────────────────────────────
#  Reporting & Plots
# ─────────────────────────────────────────────────────────────
def _save_report(results: dict, output_dir: str) -> None:
    """Write a text report summarising all model metrics."""
    path = os.path.join(output_dir, "model_results.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("  College Admission Prediction - Model Results\n")
        f.write("=" * 60 + "\n\n")
        for name, m in results.items():
            f.write(f">> {name}\n")
            f.write(f"   MAE      : {m['MAE']:.4f}\n")
            f.write(f"   MSE      : {m['MSE']:.4f}\n")
            f.write(f"   RMSE     : {m['RMSE']:.4f}\n")
            f.write(f"   R2 Score : {m['R2 Score']:.4f}\n\n")
        # Best model
        best = max(results, key=lambda k: results[k]["R2 Score"])
        f.write("-" * 60 + "\n")
        f.write(f"** Best Model: {best}  (R2 = {results[best]['R2 Score']:.4f})\n")
        f.write("-" * 60 + "\n")
    print(f"\n  [OK] Report saved: {path}")


def _plot_model_comparison(results: dict, output_dir: str) -> None:
    """Bar chart comparing R2, MAE, and RMSE across models."""
    names = list(results.keys())
    r2 = [results[n]["R2 Score"] for n in names]
    mae = [results[n]["MAE"] for n in names]
    rmse = [results[n]["RMSE"] for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    colors = ["#3498db", "#2ecc71", "#e74c3c"]

    for ax, metric, values, color, title in zip(
        axes,
        ["R2 Score", "MAE", "RMSE"],
        [r2, mae, rmse],
        colors,
        ["R2 Score (higher = better)", "MAE (lower = better)", "RMSE (lower = better)"],
    ):
        bars = ax.bar(names, values, color=color, edgecolor="white", width=0.5)
        ax.set_title(title, fontweight="bold", fontsize=14)
        ax.set_ylabel(metric)
        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.002,
                f"{v:.4f}",
                ha="center",
                va="bottom",
                fontweight="bold",
            )
    fig.suptitle("Model Performance Comparison", fontsize=18, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(output_dir, "model_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] Saved: {path}")


def _plot_actual_vs_predicted(results: dict, y_test, output_dir: str) -> None:
    """Scatter: actual vs predicted for every model."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    colors = ["#3498db", "#2ecc71", "#e74c3c"]
    for ax, (name, m), c in zip(axes, results.items(), colors):
        ax.scatter(y_test, m["Predictions"], alpha=0.6, color=c, s=40)
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1.5)
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title(f"{name}\nR2 = {m['R2 Score']:.4f}", fontweight="bold")
    fig.suptitle("Actual vs Predicted", fontsize=18, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(output_dir, "actual_vs_predicted.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] Saved: {path}")


def _plot_feature_importance(
    trained: dict, feature_names: list[str], output_dir: str
) -> None:
    """Feature importance for tree-based models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    colors_maps = ["Blues_d", "Greens_d"]
    idx = 0
    for name, (model, _) in trained.items():
        if not hasattr(model, "feature_importances_"):
            continue
        imp = model.feature_importances_
        order = np.argsort(imp)
        ax = axes[idx]
        cmap = colors_maps[idx]
        ax.barh(
            [feature_names[i] for i in order],
            imp[order],
            color=sns.color_palette(cmap, len(order)),
        )
        ax.set_title(f"{name}\nFeature Importance", fontweight="bold")
        ax.set_xlabel("Importance")
        idx += 1
    plt.tight_layout()
    path = os.path.join(output_dir, "feature_importance.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] Saved: {path}")


# ── Standalone execution ─────────────────────────────────────
if __name__ == "__main__":
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA = os.path.join(BASE, "dataset", "admission_data.csv")
    OUT = os.path.join(BASE, "outputs")

    from data_exploration import load_data

    df = load_data(DATA)
    train_and_evaluate(df, OUT)
