"""Exact TreeSHAP contributions, aggregated back to sensors."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .features import sensor_of_feature
from .plotting import MUTED, PALETTE, apply_style


def contributions(model: object, x: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Per-feature SHAP values (n, F) and the base value for a fitted tree model.

    XGBoost uses its native exact TreeSHAP (``pred_contribs``); other tree models use ``shap``.
    """
    if hasattr(model, "get_booster"):
        import xgboost as xgb

        d = xgb.DMatrix(x.to_numpy(float), feature_names=list(x.columns))
        c = model.get_booster().predict(d, pred_contribs=True)
        return c[:, :-1], float(c[0, -1])
    import shap

    ex = shap.TreeExplainer(model)
    sv = ex.shap_values(x, check_additivity=False)
    return np.asarray(sv), float(np.ravel(ex.expected_value)[0])


def aggregate_by_sensor(names: Sequence[str], contrib: np.ndarray) -> pd.DataFrame:
    """Sum feature contributions that belong to the same sensor. Returns (n, n_sensors)."""
    sensors = [sensor_of_feature(n) for n in names]
    df = pd.DataFrame(contrib, columns=list(names)).T
    df["sensor"] = sensors
    return df.groupby("sensor").sum().T


def plot_global_importance(model: object, x: pd.DataFrame, out_dir: Path = config.FIGURES_DIR) -> Path:
    """Global SHAP importance: top features (left) and importance aggregated per sensor (right)."""
    apply_style()
    c, _ = contributions(model, x)
    imp_f = pd.Series(np.abs(c).mean(0), index=x.columns).sort_values(ascending=False).head(15)[::-1]
    imp_s = aggregate_by_sensor(x.columns, np.abs(c)).mean().sort_values(ascending=False).head(15)[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.5))
    a.barh(imp_f.index, imp_f.values, color=PALETTE[0], height=0.6)
    a.set(title="Top 15 features (mean |SHAP|)", xlabel="mean |SHAP| (cycles of RUL)")
    b.barh(imp_s.index, imp_s.values, color=PALETTE[2], height=0.6)
    b.set(title="Importance aggregated per sensor", xlabel="sum of mean |SHAP| over the sensor's features")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "12_shap_global.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_unit_explanation(model: object, x_row: pd.DataFrame, title: str, out_dir: Path = config.FIGURES_DIR, top: int = 10) -> Path:
    """Waterfall-style bar: per-sensor SHAP contribution for one prediction (blue ↑ RUL, orange ↓ RUL)."""
    apply_style()
    c, base = contributions(model, x_row)
    by_sensor = aggregate_by_sensor(x_row.columns, c).iloc[0]
    s = by_sensor.reindex(by_sensor.abs().sort_values(ascending=False).index).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh(s.index, s.values, color=[PALETTE[0] if v >= 0 else PALETTE[1] for v in s.values], height=0.6)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set(xlabel=f"contribution to predicted RUL (cycles) vs baseline {base:.0f}", title=title)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "13_shap_unit_example.png"
    fig.savefig(path)
    plt.close(fig)
    return path
