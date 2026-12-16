import numpy as np
from fastapi.testclient import TestClient

from src.app import app


client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_valid():
    img = np.random.RandomState(42).uniform(0, 255, size=(28, 28)).tolist()
    resp = client.post("/predict", json={"image": img})
    assert resp.status_code == 200
    body = resp.json()
    assert 0 <= body["predicted_class"] <= 9
    assert len(body["probabilities"]) == 10
    assert abs(sum(body["probabilities"]) - 1.0) < 1e-3


def test_predict_bad_shape_returns_400():
    resp = client.post("/predict", json={"image": [[1.0, 2.0]]})
    assert resp.status_code == 400