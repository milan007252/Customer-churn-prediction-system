import pytest
import pandas as pd
import numpy as np
from src.preprocessing.data_loader import load_raw_data, clean_data, split_data
from src.preprocessing.pipeline import build_preprocessing_pipeline, get_feature_names
from src.utils.constants import NUMERICAL_FEATURES, CATEGORICAL_FEATURES, BINARY_FEATURES


@pytest.fixture
def sample_data():
    np.random.seed(42)
    n = 100
    return pd.DataFrame({
        "CustomerID": range(n),
        "Gender": np.random.choice(["Male", "Female"], n),
        "SeniorCitizen": np.random.randint(0, 2, n),
        "Tenure": np.random.randint(1, 72, n),
        "MonthlyCharges": np.random.uniform(20, 120, n).round(2),
        "TotalCharges": np.random.uniform(100, 8000, n).round(2),
        "Contract": np.random.choice(["Month-to-month", "One year", "Two year"], n),
        "PaymentMethod": np.random.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n),
        "Churn": np.random.choice([0, 1], n, p=[0.73, 0.27]),
    })


def test_clean_data_dropna(sample_data):
    df = clean_data(sample_data)
    assert df is not None
    assert "Churn" in df.columns


def test_split_data(sample_data):
    df_clean = clean_data(sample_data)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        df_clean, "Churn", test_size=0.2, val_size=0.1, random_state=42
    )
    assert len(X_train) > 0
    assert len(y_train) > 0


def test_preprocessing_pipeline(sample_data):
    df_clean = clean_data(sample_data)
    X = df_clean.drop(columns=["Churn"])
    y = df_clean["Churn"]

    preprocessor = build_preprocessing_pipeline(df=X)
    X_transformed = preprocessor.fit_transform(X)

    assert X_transformed.shape[0] == len(sample_data)
    assert X_transformed.shape[1] > 0

    feature_names = get_feature_names(preprocessor)
    assert len(feature_names) == X_transformed.shape[1]


def test_pipeline_reproducibility(sample_data):
    df_clean = clean_data(sample_data)
    X = df_clean.drop(columns=["Churn"])

    preprocessor = build_preprocessing_pipeline(df=X)
    X1 = preprocessor.fit_transform(X)
    X2 = preprocessor.fit_transform(X)

    np.testing.assert_array_almost_equal(X1, X2)
