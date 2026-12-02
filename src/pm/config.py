"""Central configuration: paths, label settings, feature settings, cost assumptions.

Nothing else in the package hardcodes a path or a tunable number.
Set the ``PM_ROOT`` environment variable to relocate the project root (e.g. in Docker).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------- paths
PROJECT_ROOT: Path = Path(os.environ.get("PM_ROOT", Path(__file__).resolve().parents[2]))
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

TRAIN_FILE: str = "train_FD001.txt"
TEST_FILE: str = "test_FD001.txt"
RUL_FILE: str = "RUL_FD001.txt"

MODEL_FILE: str = "best_rul_model.joblib"
CLASSIFIER_FILE: str = "alert_classifier.joblib"
METADATA_FILE: str = "metadata.json"
OOF_PREDICTIONS_FILE: str = "oof_predictions.csv"
TEST_PREDICTIONS_FILE: str = "test_predictions.csv"

# ------------------------------------------------------------------------ raw data
ID_COLS: list[str] = ["unit", "cycle"]
SETTING_COLS: list[str] = [f"op_setting_{i}" for i in (1, 2, 3)]
SENSOR_COLS: list[str] = [f"sensor_{i}" for i in range(1, 22)]
RAW_COLUMNS: list[str] = ID_COLS + SETTING_COLS + SENSOR_COLS

# Sensor screening: a sensor is "near-constant" (uninformative) if it takes <= this
# many distinct values or its standard deviation on the TRAIN set is below MIN_STD.
MIN_UNIQUE_VALUES: int = 3
MIN_STD: float = 1e-3
# FD001 has a single operating condition: the 3 settings only carry noise around one
# regime (op_setting_3 is constant), so they are excluded from the feature set.
USE_OP_SETTINGS: bool = False

# ------------------------------------------------------------------------- labels
RUL_CLIP: int = 125            # piecewise-linear RUL: min(RUL, RUL_CLIP)
ALERT_HORIZON: int = 30        # fails_within_{ALERT_HORIZON} = RUL <= ALERT_HORIZON

# ----------------------------------------------------------------------- features
ROLLING_WINDOWS: tuple[int, ...] = (5, 10, 20, 30)   # causal windows (past data only)
SLOPE_WINDOWS: tuple[int, ...] = (5, 10, 20, 30)
INCLUDE_CYCLE_FEATURE: bool = True                    # time in service is known at inference

# --------------------------------------------------------------------- validation
RANDOM_SEED: int = 42
N_SPLITS: int = 5              # GroupKFold, grouped by engine unit

# ---------------------------------------------------------------- business layer
@dataclass(frozen=True)
class CostAssumptions:
    """Cost model inputs. ALL VALUES ARE ASSUMPTIONS for illustration, not real data.

    Currency units are arbitrary ("cost units", read as USD if you like). One "cycle"
    is one flight/operating cycle in the dataset.
    """

    unplanned_failure_cost: float = 50_000.0   # ASSUMPTION: repair + collateral damage
    planned_maintenance_cost: float = 10_000.0  # ASSUMPTION: scheduled shop visit
    downtime_cost_per_cycle: float = 1_000.0    # ASSUMPTION: lost revenue per cycle out of service
    unplanned_downtime_cycles: int = 10         # ASSUMPTION: unscheduled outage length
    planned_downtime_cycles: int = 2            # ASSUMPTION: scheduled outage length
    lost_life_cost_per_cycle: float = 100.0     # ASSUMPTION: value of useful life thrown away per cycle


COSTS: CostAssumptions = CostAssumptions()
DEFAULT_RUL_THRESHOLD: int = 30        # predictive strategy: maintain when predicted RUL < threshold
THRESHOLD_SWEEP: tuple[int, ...] = tuple(range(5, 125, 5))
FIXED_INTERVAL_SWEEP: tuple[int, ...] = tuple(range(100, 301, 5))
ALERT_CONSECUTIVE: int = 1             # consecutive cycles below threshold required to trigger

# ----------------------------------------------------------------------- dashboard
STATUS_RED_RUL: float = 30.0           # RUL < 30  -> red
STATUS_YELLOW_RUL: float = 60.0        # RUL < 60  -> yellow, else green


def alert_label_name(horizon: int | None = None) -> str:
    """Return the binary label column name, e.g. ``fails_within_30``."""
    return f"fails_within_{ALERT_HORIZON if horizon is None else horizon}"


def ensure_dirs() -> None:
    """Create output directories if they do not exist."""
    for d in (MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
