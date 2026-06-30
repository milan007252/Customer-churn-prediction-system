import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from typing import Optional
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)
from sklearn.model_selection import learning_curve, validation_curve

from src.utils.logger import setup_logger

logger = setup_logger(__name__)
sns.set_style("whitegrid")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: str = "reports/figures/confusion_matrix.png",
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, ax=ax, cmap="Blues", colorbar=False,
        display_labels=["No Churn", "Churn"],
    )
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: str = "reports/figures/roc_curve.png",
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    RocCurveDisplay.from_predictions(y_true, y_prob, ax=ax, color="#2ecc71")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_title("ROC Curve", fontsize=14, fontweight="bold")
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_pr_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: str = "reports/figures/pr_curve.png",
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    PrecisionRecallDisplay.from_predictions(y_true, y_prob, ax=ax, color="#e74c3c")
    ax.set_title("Precision-Recall Curve", fontsize=14, fontweight="bold")
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_learning_curve(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5,
    save_path: str = "reports/figures/learning_curve.png",
) -> None:
    train_sizes, train_scores, val_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring="roc_auc",
    )
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color="#3498db")
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color="#e74c3c")
    ax.plot(train_sizes, train_mean, "o-", label="Training Score", color="#3498db")
    ax.plot(train_sizes, val_mean, "o-", label="Cross-Validation Score", color="#e74c3c")
    ax.set_xlabel("Training Examples")
    ax.set_ylabel("ROC AUC Score")
    ax.set_title("Learning Curve", fontsize=14, fontweight="bold")
    ax.legend(loc="best")
    ax.grid(True)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
    save_path: str = "reports/figures/calibration_curve.png",
) -> None:
    from sklearn.calibration import calibration_curve

    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated", alpha=0.5)
    ax.plot(prob_pred, prob_true, "o-", label="Model", color="#3498db")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Calibration Curve", fontsize=14, fontweight="bold")
    ax.legend(loc="best")
    ax.grid(True)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_feature_importance(
    feature_names: list[str],
    importance_values: np.ndarray,
    title: str = "Feature Importance",
    save_path: str = "reports/figures/feature_importance.png",
) -> None:
    sorted_idx = np.argsort(importance_values)[::-1]
    top_n = min(20, len(feature_names))

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(
        range(top_n),
        importance_values[sorted_idx][:top_n][::-1],
        color="#3498db",
    )
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in sorted_idx[:top_n]][::-1])
    ax.set_xlabel("Importance")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, axis="x")

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_probability_distribution(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: str = "reports/figures/probability_distribution.png",
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for churn_val, color, label in [(0, "#2ecc71", "No Churn"), (1, "#e74c3c", "Churn")]:
        mask = y_true == churn_val
        ax.hist(y_prob[mask], bins=50, alpha=0.6, color=color, label=label, density=True)

    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Density")
    ax.set_title("Probability Distribution by Actual Class", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
