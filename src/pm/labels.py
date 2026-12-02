"""Remaining-useful-life (RUL) and alert labels."""
from __future__ import annotations

import pandas as pd

from . import config


def add_rul(df: pd.DataFrame, clip: int | None = None) -> pd.DataFrame:
    """Add ``rul_raw`` (= max_cycle(unit) - cycle) and ``rul`` (clipped at ``clip``).

    Only valid for run-to-failure data (the training set). ``clip`` defaults to
    ``config.RUL_CLIP``; pass ``0``-free positive ints only.
    """
    clip = config.RUL_CLIP if clip is None else clip
    out = df.copy()
    out["rul_raw"] = out.groupby("unit")["cycle"].transform("max") - out["cycle"]
    out["rul"] = out["rul_raw"].clip(upper=clip)
    return out


def add_alert_label(df: pd.DataFrame, horizon: int | None = None) -> pd.DataFrame:
    """Add binary ``fails_within_{horizon}`` = ``rul_raw <= horizon`` (needs ``add_rul`` first)."""
    horizon = config.ALERT_HORIZON if horizon is None else horizon
    out = df.copy()
    out[config.alert_label_name(horizon)] = (out["rul_raw"] <= horizon).astype(int)
    return out
