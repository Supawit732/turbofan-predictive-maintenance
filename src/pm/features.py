"""Causal (past-only) rolling features per engine unit.

Every feature at cycle *t* of a unit is computed from that unit's rows ``<= t`` only:
windows are trailing (never centered), ``min_periods=1`` so early cycles use the data
available so far, and nothing is shifted from the future. Scalers are NOT fitted here
(they live inside sklearn Pipelines, fitted on training folds only).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from . import config

SEP = "__"


def feature_names(
    base_cols: Sequence[str],
    windows: Sequence[int] = config.ROLLING_WINDOWS,
    slope_windows: Sequence[int] = config.SLOPE_WINDOWS,
    include_cycle: bool = config.INCLUDE_CYCLE_FEATURE,
) -> list[str]:
    """Ordered feature names: raw, rolling mean/std per window, rolling slope per window, cycle."""
    names: list[str] = list(base_cols)
    for c in base_cols:
        names += [f"{c}{SEP}mean_{w}" for w in windows]
        names += [f"{c}{SEP}std_{w}" for w in windows]
        names += [f"{c}{SEP}slope_{w}" for w in slope_windows]
    if include_cycle:
        names.append("cycle")
    return names


def sensor_of_feature(name: str) -> str:
    """Map a feature name back to its source sensor (``'cycle'`` maps to itself)."""
    return name.split(SEP)[0]


def trailing_slope(x: np.ndarray, window: int) -> np.ndarray:
    """OLS slope per column over the trailing ``window`` rows (fewer at the start; 0 if <2 rows).

    ``x`` is (n, k) ordered by time. Uses only rows ``<= t`` for output row ``t``.
    """
    n = x.shape[0]
    x = x - x[0]  # shift-invariant; uses the first (past) row only, improves numerical stability
    t = np.arange(n, dtype=float)[:, None]
    zero = np.zeros((1, x.shape[1]))

    def csum(a: np.ndarray) -> np.ndarray:
        return np.vstack([zero[:, : a.shape[1]], np.cumsum(a, axis=0)])

    ct, ct2, cx, ctx = csum(np.broadcast_to(t, x.shape)), csum(np.broadcast_to(t * t, x.shape)), csum(x), csum(t * x)
    idx = np.arange(1, n + 1)
    lo = np.maximum(idx - window, 0)
    m = (idx - lo)[:, None].astype(float)
    st, st2, sx, stx = ct[idx] - ct[lo], ct2[idx] - ct2[lo], cx[idx] - cx[lo], ctx[idx] - ctx[lo]
    num = m * stx - st * sx
    den = m * st2 - st * st
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where(den > 1e-12, num / den, 0.0)
    return slope


def _unit_features(
    g: pd.DataFrame, base_cols: Sequence[str], windows: Sequence[int], slope_windows: Sequence[int], include_cycle: bool
) -> pd.DataFrame:
    g = g.sort_values("cycle")
    x = g[list(base_cols)]
    blocks: dict[str, np.ndarray] = {c: g[c].to_numpy(float) for c in base_cols}
    for w in windows:
        r = x.rolling(w, min_periods=1)
        mean, std = r.mean(), r.std().fillna(0.0)  # std of a single row -> 0
        for c in base_cols:
            blocks[f"{c}{SEP}mean_{w}"] = mean[c].to_numpy()
            blocks[f"{c}{SEP}std_{w}"] = std[c].to_numpy()
    xv = x.to_numpy(float)
    for w in slope_windows:
        sl = trailing_slope(xv, w)
        for j, c in enumerate(base_cols):
            blocks[f"{c}{SEP}slope_{w}"] = sl[:, j]
    if include_cycle:
        blocks["cycle"] = g["cycle"].to_numpy(float)
    return pd.DataFrame(blocks, index=g.index)


def build_features(
    df: pd.DataFrame,
    base_cols: Sequence[str],
    windows: Sequence[int] = config.ROLLING_WINDOWS,
    slope_windows: Sequence[int] = config.SLOPE_WINDOWS,
    include_cycle: bool = config.INCLUDE_CYCLE_FEATURE,
) -> pd.DataFrame:
    """Build the feature matrix; rows keep the index of ``df`` (columns follow ``feature_names``)."""
    parts = [_unit_features(g, base_cols, windows, slope_windows, include_cycle) for _, g in df.groupby("unit", sort=False)]
    out = pd.concat(parts).loc[df.index]
    return out[feature_names(base_cols, windows, slope_windows, include_cycle)]
