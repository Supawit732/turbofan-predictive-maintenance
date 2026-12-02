"""Inference helpers shared by the API and the dashboard."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from . import config
from .explain import aggregate_by_sensor, contributions
from .features import build_features


@dataclass
class RulPredictor:
    """Loads the saved model bundle and predicts RUL / alert for a unit's recent cycles."""

    model: Any
    classifier: Any | None
    meta: dict[str, Any]

    @classmethod
    def load(cls, models_dir: Path | None = None) -> RulPredictor:
        """Load model, alert classifier and metadata from ``models_dir`` (default ``config.MODELS_DIR``)."""
        d = models_dir or config.MODELS_DIR
        meta = json.loads((d / config.METADATA_FILE).read_text())
        clf_path = d / config.CLASSIFIER_FILE
        return cls(joblib.load(d / config.MODEL_FILE), joblib.load(clf_path) if clf_path.exists() else None, meta)

    @property
    def required_columns(self) -> list[str]:
        """Raw sensor columns needed in the input."""
        return list(self.meta["base_columns"])

    @property
    def max_window(self) -> int:
        """Longest trailing window; rows older than this never influence the prediction."""
        return int(max(max(self.meta["rolling_windows"]), max(self.meta["slope_windows"])))

    def features(self, cycles: pd.DataFrame) -> pd.DataFrame:
        """Causal features for every row of a single-unit (or multi-unit) frame with ``unit``/``cycle``."""
        df = cycles.copy()
        if "unit" not in df:
            df["unit"] = 0
        return build_features(
            df,
            self.required_columns,
            tuple(self.meta["rolling_windows"]),
            tuple(self.meta["slope_windows"]),
            bool(self.meta["include_cycle"]),
        )[self.meta["features"]]

    def predict_rul_rows(self, cycles: pd.DataFrame) -> np.ndarray:
        """Predicted RUL for every row, clipped to ``[0, rul_clip]``."""
        return np.clip(self.model.predict(self.features(cycles)), 0, self.meta["rul_clip"])

    def alert_probability(self, feats: pd.DataFrame) -> float | None:
        """Alert-classifier probability for the last row of ``feats`` (``None`` if no classifier)."""
        if self.classifier is None:
            return None
        return float(self.classifier.predict_proba(feats.tail(1))[0, 1])

    def predict_unit(self, cycles: pd.DataFrame, top_k: int = 5) -> dict[str, Any]:
        """Predict for one unit's recent cycles (ordered by ``cycle``); uses the last cycle.

        Returns predicted RUL, alert flag (per the rule saved in metadata) and the top
        contributing sensors from exact TreeSHAP aggregated per sensor.
        """
        cycles = cycles.sort_values("cycle").tail(self.max_window)
        feats = self.features(cycles)
        last = feats.tail(1)
        rul = float(np.clip(self.model.predict(last)[0], 0, self.meta["rul_clip"]))
        proba = self.alert_probability(feats)
        rule = self.meta["alert_rule"]
        if rule["type"] == "classifier" and proba is not None:
            alert = proba >= rule["threshold"]
        else:
            alert = rul <= rule["threshold"]
        c, _ = contributions(self.model, last)
        by_sensor = aggregate_by_sensor(last.columns, c).iloc[0]
        top = by_sensor.reindex(by_sensor.abs().sort_values(ascending=False).index).head(top_k)
        return {
            "predicted_rul": round(rul, 2),
            "alert": bool(alert),
            "alert_probability": None if proba is None else round(proba, 4),
            "top_sensors": [
                {"sensor": s, "contribution": round(float(v), 3), "effect": "lowers RUL" if v < 0 else "raises RUL"}
                for s, v in top.items()
            ],
        }
