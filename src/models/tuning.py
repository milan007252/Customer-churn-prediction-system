import numpy as np
from typing import Any, Optional, Union

from sklearn.model_selection import RandomizedSearchCV, GridSearchCV, StratifiedKFold

from src.utils.logger import setup_logger
from src.utils.constants import MODEL_REGISTRY, RANDOM_STATE

logger = setup_logger(__name__)


def _get_model_class(model_name: str):
    if model_name == "LogisticRegression":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression
    if model_name == "DecisionTree":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier
    if model_name == "RandomForest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier
    if model_name == "XGBoost":
        import xgboost as xgb
        return xgb.XGBClassifier
    if model_name == "LightGBM":
        import lightgbm as lgb
        return lgb.LGBMClassifier
    if model_name == "CatBoost":
        import catboost as cb
        return cb.CatBoostClassifier
    if model_name == "SVM":
        from sklearn.svm import SVC
        return SVC
    raise ValueError(f"Unknown model: {model_name}")


def hyperparameter_tune(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    param_grid: Optional[dict] = None,
    method: str = "randomized_search",
    n_iter: int = 50,
    cv_folds: int = 5,
    scoring: str = "roc_auc",
    n_jobs: int = -1,
) -> tuple[Any, dict]:
    if param_grid is None:
        param_grid = MODEL_REGISTRY.get(model_name, {}).get("params", {})

    model_class = _get_model_class(model_name)

    common_kwargs = {"random_state": RANDOM_STATE} if "random_state" in model_class().get_params() else {}
    if model_name == "CatBoost":
        common_kwargs["verbose"] = 0
    if model_name == "LightGBM":
        common_kwargs["verbose"] = -1

    base_model = model_class(**common_kwargs)

    cv_strategy = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    if method == "grid_search":
        search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=cv_strategy,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=0,
        )
    else:
        search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=param_grid,
            n_iter=n_iter,
            cv=cv_strategy,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=0,
            random_state=RANDOM_STATE,
        )

    search.fit(X_train, y_train)

    logger.info(
        f"Best params for {model_name}: {search.best_params_}"
    )
    logger.info(f"Best {scoring}: {search.best_score_:.4f}")

    return search.best_estimator_, search.best_params_
