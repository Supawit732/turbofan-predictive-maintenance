"""Metric tests and trained-artifact consistency checks."""
from __future__ import annotations

import json

import numpy as np
import pytest

from pm import config, data, evaluate
from pm.predict import RulPredictor


def test_nasa_score_is_asymmetric() -> None:
    y = np.array([50.0])
    assert evaluate.nasa_score(y, np.array([50.0])) == 0.0
    early = evaluate.nasa_score(y, np.array([40.0]))   # d = -10 -> exp(10/13)-1
    late = evaluate.nasa_score(y, np.array([60.0]))    # d = +10 -> exp(10/10)-1
    assert early == pytest.approx(np.exp(10 / 13) - 1)
    assert late == pytest.approx(np.exp(1) - 1)
    assert late > early


def test_rmse_mae() -> None:
    a, b = np.array([0.0, 0.0]), np.array([3.0, 4.0])
    assert evaluate.rmse(a, b) == pytest.approx(np.sqrt(12.5))
    assert evaluate.mae(a, b) == pytest.approx(3.5)


def test_classification_metrics() -> None:
    m = evaluate.classification_metrics(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["confusion_matrix"] == [[1, 1], [1, 1]]


@pytest.mark.skipif(not (config.MODELS_DIR / config.METADATA_FILE).exists(), reason="model not trained")
def test_metadata_and_predictor_roundtrip() -> None:
    meta = json.loads((config.MODELS_DIR / config.METADATA_FILE).read_text())
    for k in ("features", "regression_results", "train_date", "best_model"):
        assert k in meta
    pred = RulPredictor.load()
    test = data.load_test()
    u = test[test["unit"] == 34]
    out = pred.predict_unit(u)
    assert 0 <= out["predicted_rul"] <= config.RUL_CLIP and len(out["top_sensors"]) > 0
    # history longer than the max window must not change the answer (only the trailing window matters)
    assert pred.predict_unit(u.tail(pred.max_window))["predicted_rul"] == pytest.approx(out["predicted_rul"], abs=1e-3)
