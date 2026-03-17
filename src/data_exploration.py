"""
============================================================
 College Admission Prediction – Data Exploration & Visualization
============================================================
Performs Exploratory Data Analysis (EDA) on the admission dataset
and generates insightful visualizations.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Fix Windows console encoding
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── Styling ──────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="viridis")
plt.rcParams.update({
    "figure.figsize": (12, 8),
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
})


def load_data(filepath: str) -> pd.DataFrame:
    """Load and return the admission dataset."""
    df = pd.read_csv(filepath)
    # Drop the serial-number column (not a feature)
    if "Serial No." in df.columns:
        df = df.drop(columns=["Serial No."])
    return df


def dataset_overview(df: pd.DataFrame) -> None:
    """Print a concise overview of the dataset."""
    print("=" * 60)
    print("           DATASET OVERVIEW")
    print("=" * 60)
    print(f"\n  Shape          : {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"\n  Columns        : {list(df.columns)}")
    print(f"\n  Data Types:\n{df.dtypes.to_string()}")
    print(f"\n  Missing Values:\n{df.isnull().sum().to_string()}")
    print(f"\n  Statistical Summary:\n{df.describe().round(2).to_string()}")
    print("=" * 60)


def plot_correlation_heatmap(df: pd.DataFrame, output_dir: str) -> None:
    """Generate and save a correlation heatmap."""
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        linewidths=0.5,
        square=True,
        ax=ax,
        vmin=-1,
        vmax=1,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Feature Correlation Heatmap", fontweight="bold", pad=20)
    plt.tight_layout()
    path = os.path.join(output_dir, "correlation_heatmap.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  [OK] Saved: {path}")


def plot_feature_distributions(df: pd.DataFrame, output_dir: str) -> None:
    """Plot the distribution of every feature."""
    features = df.columns.tolist()
    n = len(features)
    cols = 3
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 4))
    axes = axes.flatten()

    colors = sns.color_palette("viridis", n)
    for i, col in enumerate(features):
        axes[i].hist(df[col], bins=20, color=colors[i], edgecolor="white", alpha=0.85)
        axes[i].set_title(col, fontweight="bold")
        axes[i].set_xlabel("")
        axes[i].set_ylabel("Frequency")
    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distributions", fontsize=20, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(output_dir, "feature_distributions.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] Saved: {path}")


def plot_scatter(df: pd.DataFrame, x: str, y: str, output_dir: str) -> None:
    """Scatter plot of *x* vs *y* with a regression line."""
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.regplot(
        data=df,
        x=x,
        y=y,
        scatter_kws={"alpha": 0.6, "s": 40},
        line_kws={"color": "crimson", "linewidth": 2},
        ax=ax,
    )
    ax.set_title(f"{x} vs {y}", fontweight="bold", pad=15)
    plt.tight_layout()
    filename = f"{x.lower().replace(' ', '_')}_vs_admit.png"
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  [OK] Saved: {path}")


def plot_research_box(df: pd.DataFrame, output_dir: str) -> None:
    """Box plot of Chance of Admit grouped by Research experience."""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.boxplot(
        data=df,
        x="Research",
        y="Chance of Admit",
        palette=["#e74c3c", "#2ecc71"],
        ax=ax,
    )
    ax.set_xticklabels(["No Research (0)", "Has Research (1)"])
    ax.set_title("Research Experience vs Chance of Admit", fontweight="bold", pad=15)
    plt.tight_layout()
    path = os.path.join(output_dir, "research_vs_admit.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  [OK] Saved: {path}")


def run_eda(data_path: str, output_dir: str) -> pd.DataFrame:
    """Execute the full EDA pipeline and return the DataFrame."""
    os.makedirs(output_dir, exist_ok=True)

    df = load_data(data_path)
    dataset_overview(df)

    print("\n  >> Generating visualizations ...")
    plot_correlation_heatmap(df, output_dir)
    plot_feature_distributions(df, output_dir)
    plot_scatter(df, "GRE Score", "Chance of Admit", output_dir)
    plot_scatter(df, "CGPA", "Chance of Admit", output_dir)
    plot_scatter(df, "TOEFL Score", "Chance of Admit", output_dir)
    plot_research_box(df, output_dir)
    print("\n  [OK] EDA complete!\n")

    return df


# ── Standalone execution ─────────────────────────────────────
if __name__ == "__main__":
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA = os.path.join(BASE, "dataset", "admission_data.csv")
    OUT = os.path.join(BASE, "outputs")
    run_eda(DATA, OUT)
