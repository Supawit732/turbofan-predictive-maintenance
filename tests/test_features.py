"""Phase 2 tests: rolling features must be causal (no future leakage)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pm import data, features


@pytest.fixture(scope="module")
def sample() -> tuple[pd.DataFrame, list[str]]:
    t = data.load_train()
    cols = data.select_sensors(t)
    return t[t["unit"].isin([1, 2, 3])].copy(), cols


def test_feature_shape_and_no_nan(sample) -> None:
    df, cols = sample
    f = features.build_features(df, cols)
    assert list(f.columns) == features.feature_names(cols)
    assert len(f) == len(df) and not f.isna().any().any()


def test_truncating_future_does_not_change_past_features(sample) -> None:
    """Features at cycle <= k must be identical whether or not rows after k exist."""
    df, cols = sample
    full = features.build_features(df, cols)
    k = 80
    trunc = df[df["cycle"] <= k]
    part = features.build_features(trunc, cols)
    np.testing.assert_allclose(full.loc[trunc.index].to_numpy(), part.to_numpy(), rtol=1e-9, atol=1e-9)


def test_perturbing_future_values_does_not_change_past_features(sample) -> None:
    df, cols = sample
    base = features.build_features(df, cols)
    mod = df.copy()
    future = (mod["unit"] == 1) & (mod["cycle"] > 100)
    mod.loc[future, cols] = mod.loc[future, cols] * 10 + 1000  # wildly different future
    new = features.build_features(mod, cols)
    past = (df["unit"] == 1) & (df["cycle"] <= 100)
    np.testing.assert_allclose(base[past].to_numpy(), new[past].to_numpy(), rtol=1e-9, atol=1e-9)
    # ...while a feature at a future cycle DOES change (sanity: the test can detect changes)
    assert not np.allclose(base[future].to_numpy(), new[future].to_numpy())


def test_rolling_mean_uses_trailing_window_only(sample) -> None:
    df, cols = sample
    f = features.build_features(df, cols)
    u = df[df["unit"] == 1]
    s = cols[0]
    i = 40
    expected = u[s].iloc[i - 9 : i + 1].mean()  # trailing window of 10 ending at row i
    assert f.loc[u.index[i], f"{s}__mean_10"] == pytest.approx(expected)
    # first row: window has only itself, std defined as 0
    assert f.loc[u.index[0], f"{s}__std_5"] == 0.0
    assert f.loc[u.index[0], f"{s}__mean_30"] == pytest.approx(u[s].iloc[0])


def test_trailing_slope_matches_polyfit(sample) -> None:
    df, cols = sample
    x = df[df["unit"] == 2][cols].to_numpy()
    sl = features.trailing_slope(x, 10)
    for i in (15, 60, 120):
        ref = np.polyfit(np.arange(10), x[i - 9 : i + 1, 3], 1)[0]
        assert sl[i, 3] == pytest.approx(ref, rel=1e-6, abs=1e-8)
    assert sl[0, 0] == 0.0  # single row: no slope


def test_units_are_independent(sample) -> None:
    """Features of a unit do not depend on other units' rows."""
    df, cols = sample
    alone = features.build_features(df[df["unit"] == 2], cols)
    both = features.build_features(df, cols).loc[alone.index]
    np.testing.assert_allclose(alone.to_numpy(), both.to_numpy(), rtol=1e-9, atol=1e-9)
