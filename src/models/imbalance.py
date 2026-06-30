import numpy as np
from typing import Any, Optional, Union, Literal

from sklearn.utils.class_weight import compute_class_weight

from src.utils.logger import setup_logger
from src.utils.constants import RANDOM_STATE

logger = setup_logger(__name__)


def check_imbalance(y: Union[np.ndarray, pd.Series], threshold: float = 0.4) -> tuple[bool, dict]:
    value_counts = pd.Series(y).value_counts()
    ratios = value_counts / len(y)
    is_imbalanced = ratios.min() < threshold
    info = {
        "class_0_count": int(value_counts.get(0, 0)),
        "class_1_count": int(value_counts.get(1, 0)),
        "class_0_ratio": round(float(ratios.get(0, 0)), 4),
        "class_1_ratio": round(float(ratios.get(1, 0)), 4),
        "is_imbalanced": is_imbalanced,
    }
    logger.info(f"Class imbalance check: {info}")
    return is_imbalanced, info


import pandas as pd


def apply_smote(X: np.ndarray, y: np.ndarray, random_state: int = RANDOM_STATE) -> tuple[np.ndarray, np.ndarray]:
    from imblearn.over_sampling import SMOTE
    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X, y)
    logger.info(f"SMOTE applied: {X.shape} -> {X_res.shape}")
    return X_res, y_res


def apply_adasyn(X: np.ndarray, y: np.ndarray, random_state: int = RANDOM_STATE) -> tuple[np.ndarray, np.ndarray]:
    from imblearn.over_sampling import ADASYN
    adasyn = ADASYN(random_state=random_state)
    X_res, y_res = adasyn.fit_resample(X, y)
    logger.info(f"ADASYN applied: {X.shape} -> {X_res.shape}")
    return X_res, y_res


def apply_random_under(X: np.ndarray, y: np.ndarray, random_state: int = RANDOM_STATE) -> tuple[np.ndarray, np.ndarray]:
    from imblearn.under_sampling import RandomUnderSampler
    rus = RandomUnderSampler(random_state=random_state)
    X_res, y_res = rus.fit_resample(X, y)
    logger.info(f"RandomUnderSampler applied: {X.shape} -> {X_res.shape}")
    return X_res, y_res


def apply_random_over(X: np.ndarray, y: np.ndarray, random_state: int = RANDOM_STATE) -> tuple[np.ndarray, np.ndarray]:
    from imblearn.over_sampling import RandomOverSampler
    ros = RandomOverSampler(random_state=random_state)
    X_res, y_res = ros.fit_resample(X, y)
    logger.info(f"RandomOverSampler applied: {X.shape} -> {X_res.shape}")
    return X_res, y_res


def get_class_weights(y: np.ndarray) -> dict:
    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return dict(zip(classes, weights))
