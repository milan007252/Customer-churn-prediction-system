import pandas as pd
import numpy as np
from typing import Optional
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


def create_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "Tenure" in df.columns and "MonthlyCharges" in df.columns:
        df["Tenure_MonthlyCharges"] = df["Tenure"] * df["MonthlyCharges"]

    if "TotalCharges" in df.columns and "Tenure" in df.columns:
        df["AvgMonthlyCharges"] = df["TotalCharges"] / (df["Tenure"] + 1)

    if "TotalCharges" in df.columns and "MonthlyCharges" in df.columns:
        df["ChargeRatio"] = df["MonthlyCharges"] / (df["TotalCharges"] + 1)

    if "Tenure" in df.columns:
        df["TenureGroup"] = pd.cut(
            df["Tenure"],
            bins=[-1, 6, 12, 24, 48, 72],
            labels=["0-6mo", "6-12mo", "1-2yr", "2-4yr", "4-6yr"],
        )

    logger.info(f"Created interaction features. Shape: {df.shape}")
    return df


def select_features(
    df: pd.DataFrame,
    target: Optional[pd.Series] = None,
    variance_threshold: float = 0.0,
    corr_threshold: float = 0.95,
) -> pd.DataFrame:
    df = df.copy()

    numeric_df = df.select_dtypes(include=[np.number])

    from sklearn.feature_selection import VarianceThreshold
    selector = VarianceThreshold(threshold=variance_threshold)
    selector.fit(numeric_df)
    kept = numeric_df.columns[selector.get_support()].tolist()
    dropped_variance = set(numeric_df.columns) - set(kept)
    if dropped_variance:
        logger.info(f"Dropped low-variance features: {dropped_variance}")

    corr_matrix = numeric_df[kept].corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop_corr = [
        col for col in upper.columns if any(upper[col] > corr_threshold)
    ]
    if to_drop_corr:
        logger.info(f"Dropped high-correlation features: {to_drop_corr}")

    final_features = [c for c in kept if c not in to_drop_corr]
    result = df[final_features].copy()

    non_numeric = df.select_dtypes(exclude=[np.number]).columns
    for col in non_numeric:
        result[col] = df[col]

    return result
