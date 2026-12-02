"""Business-layer tests with hand-computable toy fleets."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pm import cost
from pm.config import CostAssumptions

C = CostAssumptions(
    unplanned_failure_cost=1000, planned_maintenance_cost=100, downtime_cost_per_cycle=10,
    unplanned_downtime_cycles=5, planned_downtime_cycles=1, lost_life_cost_per_cycle=2,
)


def _pred(lives: dict[int, int], offset: float = 0.0) -> pd.DataFrame:
    rows = [(u, c, max(L - c + offset, 0)) for u, L in lives.items() for c in range(1, L + 1)]
    return pd.DataFrame(rows, columns=["unit", "cycle", "pred_rul"])


def test_run_to_failure_cost() -> None:
    r = cost.run_to_failure(np.array([100.0, 120.0]), C)
    assert r["total_cost"] == 2 * (1000 + 10 * 5) and r["n_failures"] == 2


def test_fixed_interval_cost() -> None:
    life = np.array([100.0, 200.0])
    r = cost.fixed_interval(life, 150, C)
    # unit 1 fails (life<=150); unit 2 serviced at 150, wasting 50 cycles
    assert r["n_failures"] == 1 and r["n_planned"] == 1
    assert r["total_cost"] == (1000 + 50) + (100 + 10 * 1 + 2 * 50)


def test_perfect_predictor_services_just_before_failure() -> None:
    pred = _pred({1: 100, 2: 150})
    r = cost.predictive(pred, threshold=10, c=C)
    # first cycle with pred_rul < 10 is RUL=9 -> 9 cycles wasted per unit
    assert r["n_failures"] == 0 and r["n_planned"] == 2
    assert r["avg_lost_life_cycles"] == pytest.approx(9)
    assert r["total_cost"] == 2 * (100 + 10 + 2 * 9)


def test_predictor_that_never_alerts_equals_run_to_failure() -> None:
    pred = _pred({1: 50, 2: 60}, offset=1000)
    assert cost.predictive(pred, 30, C)["total_cost"] == cost.run_to_failure(np.array([50.0, 60.0]), C)["total_cost"]


def test_trigger_uses_only_past_predictions_and_consecutive() -> None:
    pred = pd.DataFrame({"unit": [1] * 5, "cycle": [1, 2, 3, 4, 5], "pred_rul": [50, 5, 50, 5, 5]})
    assert cost.trigger_cycles(pred, 10, consecutive=1)[1] == 2
    assert cost.trigger_cycles(pred, 10, consecutive=2)[1] == 5


def test_compare_and_savings_columns() -> None:
    t = cost.compare_strategies(_pred({1: 200, 2: 220, 3: 180}), threshold=20, c=C)
    assert list(t["strategy"].str.split(" ").str[0]) == ["Run-to-failure", "Fixed", "Predictive"]
    assert t.loc[0, "savings_vs_run_to_failure_pct"] == 0
    assert t.loc[2, "savings_vs_run_to_failure_pct"] > t.loc[1, "savings_vs_run_to_failure_pct"] > 0
