import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


def load_raw_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    logger.info(f"Loaded data from {path}: shape={df.shape}")
    return df


def inspect_data(df: pd.DataFrame) -> dict:
    info = {
        "shape": df.shape,
        "dtypes": df.dtypes.apply(str).to_dict(),
        "missing": df.isnull().sum().to_dict(),
        "missing_pct": (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
        "duplicates": df.duplicated().sum(),
        "nunique": df.nunique().to_dict(),
        "memory_usage": df.memory_usage(deep=True).sum() / 1024 ** 2,
    }
    return info


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df = df.dropna(subset=["Churn"])

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    logger.info(f"Data after cleaning: shape={df.shape}")
    return df


def split_data(
    df: pd.DataFrame,
    target_col: str = "Churn",
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
):
    from sklearn.model_selection import train_test_split

    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int)

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=random_state, stratify=y_temp
    )

    logger.info(
        f"Split: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}"
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
