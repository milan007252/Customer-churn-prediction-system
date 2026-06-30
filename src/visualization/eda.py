import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional

from src.utils.logger import setup_logger

logger = setup_logger(__name__)

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["font.size"] = 12


def plot_target_distribution(y: pd.Series, save_path: Optional[str] = None) -> None:
    fig, ax = plt.subplots()
    counts = y.value_counts()
    colors = ["#2ecc71", "#e74c3c"]
    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=counts.index.map({0: "No Churn", 1: "Churn"}),
        autopct="%1.1f%%",
        startangle=90,
        colors=colors,
        explode=(0.02, 0.02),
    )
    ax.set_title("Target Distribution: Customer Churn", fontsize=14, fontweight="bold")
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved target distribution plot to {save_path}")
    plt.close()


def plot_numerical_distributions(
    df: pd.DataFrame, numerical_cols: list[str], target: str, save_dir: str = "reports/figures"
) -> None:
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    n = len(numerical_cols)
    fig, axes = plt.subplots(2, n, figsize=(6 * n, 10))

    for i, col in enumerate(numerical_cols):
        ax_hist = axes[0, i] if n > 1 else axes[0]
        ax_box = axes[1, i] if n > 1 else axes[1]

        for churn_val, color, label in [(0, "#2ecc71", "No Churn"), (1, "#e74c3c", "Churn")]:
            subset = df[df[target] == churn_val][col].dropna()
            sns.histplot(subset, ax=ax_hist, color=color, label=label, alpha=0.5, kde=True, bins=30)
        ax_hist.set_title(f"{col} Distribution by Churn")
        ax_hist.legend()

        sns.boxplot(data=df, x=target, y=col, ax=ax_box, palette=["#2ecc71", "#e74c3c"])
        ax_box.set_title(f"{col} Boxplot by Churn")

    plt.tight_layout()
    plt.savefig(f"{save_dir}/numerical_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved numerical distributions to {save_dir}/numerical_distributions.png")


def plot_categorical_analysis(
    df: pd.DataFrame, categorical_cols: list[str], target: str, save_dir: str = "reports/figures"
) -> None:
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    n = len(categorical_cols)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))

    if n == 1:
        axes = [axes]

    for i, col in enumerate(categorical_cols):
        ct = pd.crosstab(df[col], df[target], normalize="index")
        ct.plot(kind="bar", ax=axes[i], color=["#2ecc71", "#e74c3c"], stacked=True)
        axes[i].set_title(f"Churn Rate by {col}")
        axes[i].set_ylabel("Proportion")
        axes[i].legend(["No Churn", "Churn"])
        axes[i].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(f"{save_dir}/categorical_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved categorical analysis to {save_dir}/categorical_analysis.png")


def plot_correlation_matrix(
    df: pd.DataFrame, numerical_cols: list[str], save_path: str = "reports/figures/correlation_matrix.png"
) -> None:
    corr = df[numerical_cols + ["Churn"]].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
        vmin=-1,
        vmax=1,
    )
    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved correlation matrix to {save_path}")


def plot_outliers(df: pd.DataFrame, numerical_cols: list[str], save_path: str = "reports/figures/outliers.png") -> None:
    n = len(numerical_cols)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))

    if n == 1:
        axes = [axes]

    for i, col in enumerate(numerical_cols):
        sns.boxplot(y=df[col], ax=axes[i], color="#3498db", width=0.3)
        axes[i].set_title(f"{col}")

    plt.suptitle("Outlier Detection", fontsize=14, fontweight="bold")
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved outlier plot to {save_path}")


def generate_eda_report(df: pd.DataFrame, save_dir: str = "reports") -> dict:
    eda_results = {
        "shape": {"rows": df.shape[0], "columns": df.shape[1]},
        "missing_values": df.isnull().sum().to_dict(),
        "missing_pct": (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "data_types": df.dtypes.apply(str).to_dict(),
        "basic_stats": df.describe(include="all").to_dict(),
    }
    return eda_results
