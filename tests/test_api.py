import pytest
from fastapi.testclient import TestClient
from app.main import app
import pandas as pd

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_loaded" in data


def test_predict_endpoint_missing_fields():
    response = client.post("/predict", json={})
    assert response.status_code in (200, 503)


def test_predict_endpoint_with_sample_data():
    df = pd.read_csv("sample_input.csv")
    row = df.iloc[0].to_dict()
    response = client.post("/predict", json=row)
    assert response.status_code in (200, 503)
    if response.status_code == 200:
        data = response.json()
        assert "prediction" in data


def test_batch_predict_endpoint():
    df = pd.read_csv("sample_input.csv")
    customers = [row.to_dict() for _, row in df.iterrows()]
    response = client.post("/predict/batch", json={"customers": customers})
    assert response.status_code in (200, 503)
    if response.status_code == 200:
        data = response.json()
        assert "predictions" in data
        assert data["total_count"] == len(customers)
