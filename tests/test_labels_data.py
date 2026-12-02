"""Phase 1 tests: data loading, label correctness, unit-level splits."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pm import config, data, labels


@pytest.fixture(scope="module")
def train() -> pd.DataFrame:
    return data.load_train()


def _toy() -> pd.DataFrame:
    return pd.DataFrame({"unit": [1] * 5 + [2] * 3, "cycle": [1, 2, 3, 4, 5, 1, 2, 3]})


def test_load_shapes(train: pd.DataFrame) -> None:
    assert list(train.columns) == config.RAW_COLUMNS
    assert train["unit"].nunique() == 100
    assert not train.isna().any().any()
    assert data.load_test()["unit"].nunique() == 100
    assert len(data.load_test_rul()) == 100


def test_rul_is_max_cycle_minus_cycle() -> None:
    out = labels.add_rul(_toy(), clip=10)
    assert out.loc[out.unit == 1, "rul_raw"].tolist() == [4, 3, 2, 1, 0]
    assert out.loc[out.unit == 2, "rul_raw"].tolist() == [2, 1, 0]


def test_rul_clip_and_last_cycle_zero(train: pd.DataFrame) -> None:
    out = labels.add_rul(train)
    assert out["rul"].max() == config.RUL_CLIP
    assert (out["rul"] <= out["rul_raw"]).all()
    last = out.groupby("unit").tail(1)
    assert (last["rul_raw"] == 0).all()
    clipped = labels.add_rul(train, clip=50)
    assert clipped["rul"].max() == 50


def test_alert_label_threshold(train: pd.DataFrame) -> None:
    out = labels.add_alert_label(labels.add_rul(train), horizon=30)
    col = "fails_within_30"
    assert (out.loc[out.rul_raw <= 30, col] == 1).all()
    assert (out.loc[out.rul_raw > 30, col] == 0).all()
    # exactly 31 positive rows per unit (RUL 0..30)
    assert (out.groupby("unit")[col].sum() == 31).all()
    assert labels.add_alert_label(labels.add_rul(train), horizon=10)["fails_within_10"].sum() == 11 * 100


def test_near_constant_sensors_dropped(train: pd.DataFrame) -> None:
    kept = data.select_sensors(train)
    for s in ("sensor_1", "sensor_5", "sensor_10", "sensor_16", "sensor_18", "sensor_19", "sensor_6"):
        assert s not in kept
    assert len(kept) == 14


def test_group_kfold_has_no_unit_overlap(train: pd.DataFrame) -> None:
    splits = data.group_kfold_splits(train, n_splits=5)
    assert len(splits) == 5
    all_val = []
    for tr, va in splits:
        assert set(train.loc[tr, "unit"]).isdisjoint(set(train.loc[va, "unit"]))
        all_val.extend(train.loc[va, "unit"].unique().tolist())
    assert sorted(all_val) == sorted(train["unit"].unique().tolist())  # each unit validated once
    assert len(np.unique(all_val)) == 100
