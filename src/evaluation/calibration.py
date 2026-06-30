import numpy as np
from typing import Any, Optional
from sklearn.calibration import CalibratedClassifierCV, calibration_curve

from src.utils.logger import setup_logger

logger = setup_logger(__name__)


def check_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict:
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)
    miscalibration = np.mean(np.abs(prob_true - prob_pred))
    logger.info(f"Mean absolute calibration error: {miscalibration:.4f}")
    return {
        "prob_true": prob_true.tolist(),
        "prob_pred": prob_pred.tolist(),
        "miscalibration_error": round(miscalibration, 4),
    }


def calibrate_model(
    model: Any,
    X_val: np.ndarray,
    y_val: np.ndarray,
    method: str = "isotonic",
    cv: int = 5,
) -> CalibratedClassifierCV:
    calibrator = CalibratedClassifierCV(
        estimator=model,
        method=method,
        cv=cv,
    )
    calibrator.fit(X_val, y_val)
    logger.info(f"Model calibrated using {method}")
    return calibrator
