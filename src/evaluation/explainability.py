import numpy as np
import pandas as pd
from typing import Any, Optional

from src.utils.logger import setup_logger

logger = setup_logger(__name__)


def compute_permutation_importance(
    model: Any,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: list[str],
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    from sklearn.inspection import permutation_importance

    result = permutation_importance(
        model, X_val, y_val,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
        scoring="roc_auc",
    )

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": result.importances_mean,
            "std": result.importances_std,
        }
    ).sort_values("importance", ascending=False)

    logger.info("Permutation importance computed")
    return importance_df


def compute_shap_values(
    model: Any,
    X_val: np.ndarray,
    feature_names: list[str],
    model_name: str = "model",
    background_samples: int = 50,
) -> Optional[Any]:
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_val[:background_samples])

        logger.info(f"SHAP values computed for {model_name}")
        return shap_values
    except Exception as e:
        logger.warning(f"SHAP computation failed: {e}. Falling back to permutation importance.")
        return None
