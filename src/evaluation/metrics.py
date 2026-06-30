import numpy as np
import pandas as pd
from typing import Any
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    log_loss,
    brier_score_loss,
    roc_curve,
    precision_recall_curve,
)

from src.utils.logger import setup_logger

logger = setup_logger(__name__)


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    metrics = {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, y_prob), 4),
        "pr_auc": round(average_precision_score(y_true, y_prob), 4),
        "log_loss": round(log_loss(y_true, y_prob), 4),
        "brier_score": round(brier_score_loss(y_true, y_prob), 4),
    }
    return metrics


def generate_classification_report(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    return classification_report(y_true, y_pred, target_names=["No Churn", "Churn"])


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return confusion_matrix(y_true, y_pred)


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]
    logger.info(f"Optimal threshold: {best_threshold:.4f} (F1={best_f1:.4f})")
    return best_threshold, best_f1


def evaluate_error_analysis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    feature_names: list[str],
    X_test: np.ndarray,
) -> dict:
    fp_mask = (y_pred == 1) & (y_true == 0)
    fn_mask = (y_pred == 0) & (y_true == 1)

    analysis = {
        "false_positives": int(fp_mask.sum()),
        "false_negatives": int(fn_mask.sum()),
    }

    if fp_mask.sum() > 0:
        analysis["fp_high_confidence"] = int((y_prob[fp_mask] > 0.8).sum())
        analysis["fp_low_confidence"] = int((y_prob[fp_mask] <= 0.6).sum())

    if fn_mask.sum() > 0:
        analysis["fn_high_confidence"] = int((y_prob[fn_mask] < 0.2).sum())
        analysis["fn_low_confidence"] = int((y_prob[fn_mask] >= 0.4).sum())

    return analysis
