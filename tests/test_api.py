"""API smoke tests (require a trained model in models/)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import app
from pm import config, data

pytestmark = pytest.mark.skipif(not (config.MODELS_DIR / config.METADATA_FILE).exists(), reason="model not trained")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _payload(unit: int, n: int = 40) -> dict:
    t = data.load_test()
    u = t[t["unit"] == unit].tail(n)
    cols = ["cycle"] + [c for c in config.SENSOR_COLS]
    return {"unit_id": unit, "cycles": u[cols].to_dict("records")}


def test_health(client) -> None:
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["best_model"]


def test_predict_near_failure_unit_alerts(client) -> None:
    r = client.post("/predict", json=_payload(34))  # true RUL 7
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["predicted_rul"] <= 40 and body["alert"] is True and body["status"] == "red"
    assert len(body["top_sensors"]) == 5 and body["unit_id"] == 34


def test_predict_healthy_unit_no_alert(client) -> None:
    t = data.load_test()
    healthy = int(data.load_test_rul().idxmax())  # unit with the longest remaining life
    body = client.post("/predict", json=_payload(healthy)).json()
    assert body["alert"] is False and body["predicted_rul"] > 60


def test_short_history_warns(client) -> None:
    body = client.post("/predict", json=_payload(34, n=5)).json()
    assert body["warning"] and body["n_cycles_used"] == 5


def test_missing_sensor_is_422(client) -> None:
    p = _payload(1, n=3)
    del p["cycles"][0]["sensor_11"]
    assert client.post("/predict", json=p).status_code == 422
    assert client.post("/predict", json={"cycles": []}).status_code == 422
