import numpy as np
import pandas as pd
import time
import joblib
import os
from pathlib import Path
from typing import Any, Optional

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, classification_report,
)

from src.utils.logger import setup_logger
from src.utils.constants import MODEL_REGISTRY, RANDOM_STATE

logger = setup_logger(__name__)

MODEL_CLASSES = {
    "LogisticRegression": LogisticRegression,
    "DecisionTree": DecisionTreeClassifier,
    "RandomForest": RandomForestClassifier,
    "SVM": SVC,
}


def _get_model_class(model_name: str):
    if model_name in MODEL_CLASSES:
        return MODEL_CLASSES[model_name]
    if model_name == "XGBoost":
        import xgboost as xgb
        return xgb.XGBClassifier
    if model_name == "LightGBM":
        import lightgbm as lgb
        return lgb.LGBMClassifier
    if model_name == "CatBoost":
        import catboost as cb
        return cb.CatBoostClassifier
    raise ValueError(f"Unknown model: {model_name}")


def train_baseline(X_train: np.ndarray, y_train: np.ndarray, **kwargs) -> LogisticRegression:
    model = LogisticRegression(
        random_state=RANDOM_STATE,
        max_iter=1000,
        n_jobs=-1,
        **kwargs,
    )
    model.fit(X_train, y_train)
    logger.info("Baseline LogisticRegression trained")
    return model


def train_model(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    **params,
) -> Any:
    model_class = _get_model_class(model_name)

    common_kwargs = {"random_state": RANDOM_STATE} if "random_state" in model_class().get_params() else {}
    if model_name == "CatBoost":
        common_kwargs["verbose"] = 0
    if model_name == "LightGBM":
        common_kwargs["verbose"] = -1

    model = model_class(**common_kwargs, **params)
    model.fit(X_train, y_train)
    logger.info(f"{model_name} trained")
    return model


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str = "Model",
) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

    metrics = {
        "model": model_name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "pr_auc": round(average_precision_score(y_test, y_prob), 4),
    }

    logger.info(f"{model_name} evaluation: {metrics}")
    return metrics


def cross_validate_model(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5,
    scoring: str = "roc_auc",
) -> tuple[float, float]:
    cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=cv_strategy, scoring=scoring, n_jobs=-1)
    logger.info(f"CV scores: {scores.round(4)}, mean={scores.mean():.4f}, std={scores.std():.4f}")
    return scores.mean(), scores.std()


def train_and_evaluate_all(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    models_to_train: Optional[list[str]] = None,
) -> pd.DataFrame:
    if models_to_train is None:
        models_to_train = list(MODEL_REGISTRY.keys())

    results = []
    trained_models = {}

    for model_name in models_to_train:
        logger.info(f"Training {model_name}...")
        start_time = time.time()

        try:
            model = train_model(model_name, X_train, y_train)
            train_time = time.time() - start_time

            start_infer = time.time()
            metrics = evaluate_model(model, X_test, y_test, model_name)
            infer_time = time.time() - start_infer

            cv_mean, cv_std = cross_validate_model(model, X_train, y_train)

            metrics["cv_mean"] = round(cv_mean, 4)
            metrics["cv_std"] = round(cv_std, 4)
            metrics["train_time_s"] = round(train_time, 3)
            metrics["infer_time_s"] = round(infer_time, 3)

            results.append(metrics)
            trained_models[model_name] = model
        except Exception as e:
            logger.error(f"Failed to train {model_name}: {e}")
            continue

    results_df = pd.DataFrame(results).set_index("model")
    return results_df, trained_models


def save_model(model: Any, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info(f"Model saved to {path}")


def load_model(path: str) -> Any:
    model = joblib.load(path)
    logger.info(f"Model loaded from {path}")
    return model
