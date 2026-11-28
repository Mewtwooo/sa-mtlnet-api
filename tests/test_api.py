import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.main import app  # noqa: E402
from scripts.train_demo import synthetic_dataset  # noqa: E402


@pytest.fixture(scope="module")
def client():
    if not (ROOT / "artifacts" / "metadata.json").exists():
        pytest.skip("run `python scripts/train_demo.py` first to create artifacts")
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def samples():
    X, y, d, classes = synthetic_dataset(n_per_class=20, seed=123)
    return X, y, d, classes


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_model_info(client):
    info = client.get("/model/info").json()
    assert info["n_bands"] == 512 and info["n_components"] == 80


def test_predict_single(client, samples):
    X, y, d, classes = samples
    r = client.post("/predict", json={"spectrum": X[0].tolist()})
    assert r.status_code == 200
    p = r.json()["prediction"]
    assert p["wood_class"] in classes
    assert abs(sum(p["class_probabilities"].values()) - 1) < 1e-2
    assert len(p["top_attention_components"]) == 5
    assert "X-Process-Time-ms" in r.headers


def test_predict_batch_accuracy(client, samples):
    X, y, d, classes = samples
    r = client.post("/predict/batch", json={"spectra": X.tolist()})
    assert r.status_code == 200
    preds = r.json()["predictions"]
    acc = np.mean([p["wood_class"] == classes[t] for p, t in zip(preds, y)])
    assert acc > 0.8


def test_wrong_length_rejected(client):
    r = client.post("/predict", json={"spectrum": [0.1] * 100})
    assert r.status_code == 422


def test_nan_rejected(client):
    r = client.post("/predict", content='{"spectrum": [NaN]}', headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_batch_limit(client):
    r = client.post("/predict/batch", json={"spectra": [[0.0] * 512] * 257})
    assert r.status_code == 422


def test_drift_detects_shift(client, samples):
    X, *_ = samples
    shifted = (X + 0.5).tolist()  # simulate sensor calibration drift
    for _ in range(2):
        client.post("/predict/batch", json={"spectra": shifted})
    rep = client.get("/monitoring/drift").json()
    assert rep["status"] == "drift_detected"


def test_latency_endpoint(client):
    lat = client.get("/monitoring/latency").json()
    assert lat["count"] > 0


def test_demo_page_and_samples(client):
    page = client.get("/")
    assert page.status_code == 200 and "SA-MTLNet demo" in page.text
    data = client.get("/static/samples.json").json()
    assert len(data["samples"]) == 25
    for s in data["samples"]:
        assert len(s["spectrum"]) == 512 and s["wood_class"] in data["classes"]
    r = client.post("/predict", json={"spectrum": data["samples"][0]["spectrum"]})
    assert r.status_code == 200
