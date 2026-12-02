"""Loading and screening of the raw C-MAPSS FD001 files."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from . import config


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read a whitespace-separated, header-less C-MAPSS file.

    Trailing spaces create empty columns, which are dropped. The result has the 26
    columns in ``config.RAW_COLUMNS`` with ``unit``/``cycle`` as ints.
    """
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.dropna(axis=1, how="all")
    if df.shape[1] != len(config.RAW_COLUMNS):
        raise ValueError(f"{path}: expected {len(config.RAW_COLUMNS)} columns, got {df.shape[1]}")
    df.columns = config.RAW_COLUMNS
    df[config.ID_COLS] = df[config.ID_COLS].astype(int)
    return df.sort_values(config.ID_COLS).reset_index(drop=True)


def load_train(data_dir: Path | None = None) -> pd.DataFrame:
    """Load the training set (run-to-failure trajectories)."""
    return load_raw((data_dir or config.DATA_RAW_DIR) / config.TRAIN_FILE)


def load_test(data_dir: Path | None = None) -> pd.DataFrame:
    """Load the test set (trajectories truncated before failure)."""
    return load_raw((data_dir or config.DATA_RAW_DIR) / config.TEST_FILE)


def load_test_rul(data_dir: Path | None = None) -> pd.Series:
    """Load true RUL at the last observed cycle of each test unit (index = unit id 1..N)."""
    values = pd.read_csv((data_dir or config.DATA_RAW_DIR) / config.RUL_FILE, header=None).iloc[:, 0]
    return pd.Series(values.to_numpy(), index=pd.RangeIndex(1, len(values) + 1, name="unit"), name="rul")


def sensor_statistics(train: pd.DataFrame) -> pd.DataFrame:
    """Per-column mean/std/n_unique on the training set, with a ``near_constant`` flag."""
    cols = config.SETTING_COLS + config.SENSOR_COLS
    stats = train[cols].agg(["mean", "std", "nunique"]).T
    stats["near_constant"] = (stats["nunique"] < config.MIN_UNIQUE_VALUES) | (stats["std"] < config.MIN_STD)
    return stats


def select_sensors(train: pd.DataFrame) -> list[str]:
    """Return informative sensor columns (near-constant ones removed), based on TRAIN only."""
    stats = sensor_statistics(train)
    return [c for c in config.SENSOR_COLS if not stats.loc[c, "near_constant"]]


def model_input_columns(train: pd.DataFrame) -> list[str]:
    """Raw columns fed to feature engineering: kept sensors (+ settings if configured)."""
    cols = select_sensors(train)
    return (config.SETTING_COLS + cols) if config.USE_OP_SETTINGS else cols


def group_kfold_splits(
    df: pd.DataFrame, n_splits: int = config.N_SPLITS
) -> list[tuple[np.ndarray, np.ndarray]]:
    """GroupKFold row-index splits grouped by ``unit`` (an engine never spans train and val)."""
    gkf = GroupKFold(n_splits=n_splits)
    return [(tr, va) for tr, va in gkf.split(df, groups=df["unit"])]
