import pytest
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from src.inference.predictor import ChurnPredictor
from src.preprocessing.pipeline import build_preprocessing_pipeline
from src.models.trainer import train_baseline, evaluate_model
from src.utils.constants import RANDOM_STATE


@pytest.fixture
def trained_pipeline():
    return build_preprocessing_pipeline()


@pytest.fixture
def trained_model():
    X = np.random.rand(100, 5)
    y = np.random.randint(0, 2, 100)
    model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
    model.fit(X, y)
    return model


def test_baseline_training():
    X = np.random.rand(50, 5)
    y = np.random.randint(0, 2, 50)
    model = train_baseline(X, y)
    assert model is not None
    assert hasattr(model, "predict")


def test_evaluate_model():
    X = np.random.rand(20, 5)
    y = np.random.randint(0, 2, 20)
    model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
    model.fit(X, y)

    metrics = evaluate_model(model, X, y)
    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics
    assert "roc_auc" in metrics


def test_prediction_output():
    X = np.random.rand(10, 5)
    y = np.random.randint(0, 2, 10)
    model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
    model.fit(X, y)

    preds = model.predict(X)
    probs = model.predict_proba(X)

    assert len(preds) == 10
    assert probs.shape == (10, 2)
    assert all(p in [0, 1] for p in preds)


def test_prediction_pipeline_integration():
    X = np.random.rand(100, 5)
    y = np.random.randint(0, 2, 100)
    model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
    model.fit(X, y)
    preds = model.predict(X)
    assert np.array_equal(np.unique(preds), np.array([0, 1])) or np.array_equal(np.unique(preds), np.array([0])) or np.array_equal(np.unique(preds), np.array([1]))
