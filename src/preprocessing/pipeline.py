import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from typing import Optional

from src.utils.constants import NUMERICAL_FEATURES, CATEGORICAL_FEATURES, BINARY_FEATURES


def _cast_to_int(x):
    return x.astype(int)


def _create_binary_transformer() -> FunctionTransformer:
    return FunctionTransformer(_cast_to_int, validate=False)


def _detect_column_types(
    df: pd.DataFrame,
    numerical_features: Optional[list[str]] = None,
    categorical_features: Optional[list[str]] = None,
    binary_features: Optional[list[str]] = None,
    target_col: str = "Churn",
) -> tuple[list[str], list[str], list[str]]:
    if numerical_features is not None and categorical_features is not None and binary_features is not None:
        return numerical_features, categorical_features, binary_features

    all_cols = [c for c in df.columns if c != target_col]
    num_cols, cat_cols, bin_cols = [], [], []

    for col in all_cols:
        if col in NUMERICAL_FEATURES:
            num_cols.append(col)
        elif col in CATEGORICAL_FEATURES:
            cat_cols.append(col)
        elif col in BINARY_FEATURES:
            bin_cols.append(col)
        elif df[col].dtype in (np.int64, np.float64) and df[col].nunique() > 10:
            num_cols.append(col)
        elif df[col].nunique() == 2:
            bin_cols.append(col)
        else:
            cat_cols.append(col)

    return num_cols, cat_cols, bin_cols


def build_preprocessing_pipeline(
    df: Optional[pd.DataFrame] = None,
    numerical_features: Optional[list[str]] = None,
    categorical_features: Optional[list[str]] = None,
    binary_features: Optional[list[str]] = None,
    target_col: str = "Churn",
    scaling: str = "standard",
) -> ColumnTransformer:
    if df is not None:
        numerical_features, categorical_features, binary_features = _detect_column_types(
            df, numerical_features, categorical_features, binary_features, target_col
        )
    else:
        if numerical_features is None:
            numerical_features = NUMERICAL_FEATURES
        if categorical_features is None:
            categorical_features = CATEGORICAL_FEATURES
        if binary_features is None:
            binary_features = BINARY_FEATURES

    transformers = []

    if numerical_features:
        transformers.append((
            "numerical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numerical_features,
        ))

    if categorical_features:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        sparse_output=False,
                        drop="first",
                    ),
                ),
            ]),
            categorical_features,
        ))

    if binary_features:
        transformers.append((
            "binary",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("caster", _create_binary_transformer()),
            ]),
            binary_features,
        ))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    names = []
    for name, _, cols in preprocessor.transformers_:
        if name == "numerical":
            names.extend(cols)
        elif name == "categorical":
            encoder = preprocessor.named_transformers_[name].named_steps["encoder"]
            if hasattr(encoder, "get_feature_names_out"):
                encoded = encoder.get_feature_names_out(cols)
                names.extend(encoded)
            else:
                names.extend(cols)
        elif name == "binary":
            names.extend(cols)
    return names
