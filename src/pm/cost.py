"""Business layer: maintenance-strategy cost simulation.

ALL COST NUMBERS ARE ASSUMPTIONS (see ``config.CostAssumptions``) — illustrative inputs,
not measured data. Strategies are simulated per engine over its full run-to-failure life using
OUT-OF-FOLD predictions (each engine is predicted by a model that never saw it):

* run-to-failure  : never intervene; every engine fails (baseline).
* fixed-interval  : service every ``N`` cycles. If the engine would fail before cycle N it fails.
* predictive      : service the first time predicted RUL < threshold for ``consecutive`` cycles.

Simplification: one life per engine (a serviced engine is "as good as new" and the simulation stops).
Servicing at cycle ``t`` of an engine that would have lasted ``L`` cycles wastes ``L - t`` cycles of life.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .config import CostAssumptions
from .plotting import MUTED, PALETTE, apply_style


def failure_cost(c: CostAssumptions) -> float:
    """Total cost of one unplanned failure (repair + collateral + unscheduled downtime)."""
    return c.unplanned_failure_cost + c.downtime_cost_per_cycle * c.unplanned_downtime_cycles


def planned_cost(c: CostAssumptions, lost_cycles: float) -> float:
    """Total cost of one planned service, including life thrown away (``lost_cycles``)."""
    return c.planned_maintenance_cost + c.downtime_cost_per_cycle * c.planned_downtime_cycles + c.lost_life_cost_per_cycle * lost_cycles


def _summarise(name: str, life: np.ndarray, service_cycle: np.ndarray, c: CostAssumptions) -> dict:
    """Aggregate per-unit outcomes. ``service_cycle`` is NaN where the unit runs to failure."""
    planned = ~np.isnan(service_cycle) & (service_cycle < life)
    lost = np.where(planned, life - np.nan_to_num(service_cycle), 0.0)
    n_fail = int((~planned).sum())
    n_plan = int(planned.sum())
    fail_total = n_fail * failure_cost(c)
    plan_total = n_plan * (c.planned_maintenance_cost + c.downtime_cost_per_cycle * c.planned_downtime_cycles)
    lost_total = float(lost.sum() * c.lost_life_cost_per_cycle)
    return {
        "strategy": name,
        "total_cost": fail_total + plan_total + lost_total,
        "unplanned_failure_cost": fail_total,
        "planned_maintenance_cost": plan_total,
        "lost_life_cost": lost_total,
        "n_units": int(len(life)),
        "n_failures": n_fail,
        "n_planned": n_plan,
        "avg_lost_life_cycles": float(lost[planned].mean()) if n_plan else 0.0,
    }


def unit_lives(df: pd.DataFrame) -> pd.Series:
    """Run-to-failure life (max cycle) per unit."""
    return df.groupby("unit")["cycle"].max()


def run_to_failure(life: np.ndarray, c: CostAssumptions = config.COSTS) -> dict:
    """Baseline: nothing is ever serviced."""
    return _summarise("Run-to-failure", life, np.full(len(life), np.nan), c)


def fixed_interval(life: np.ndarray, interval: int, c: CostAssumptions = config.COSTS) -> dict:
    """Service every ``interval`` cycles."""
    return _summarise(f"Fixed interval (N={interval})", life, np.where(life > interval, float(interval), np.nan), c)


def best_fixed_interval(life: np.ndarray, c: CostAssumptions = config.COSTS, grid: tuple[int, ...] = config.FIXED_INTERVAL_SWEEP) -> int:
    """Cost-minimising fixed interval over ``grid`` (optimised IN-SAMPLE: a strong, favourable baseline)."""
    return int(min(grid, key=lambda n: fixed_interval(life, n, c)["total_cost"]))


def trigger_cycles(pred: pd.DataFrame, threshold: float, consecutive: int = config.ALERT_CONSECUTIVE) -> pd.Series:
    """First cycle at which predicted RUL < ``threshold`` for ``consecutive`` cycles in a row (NaN if never).

    ``pred`` needs columns ``unit``, ``cycle``, ``pred_rul``. Uses only predictions up to that cycle.
    """
    out: dict[int, float] = {}
    for u, g in pred.sort_values("cycle").groupby("unit"):
        below = (g["pred_rul"].to_numpy() < threshold).astype(int)
        run = pd.Series(below).rolling(consecutive).sum().to_numpy() >= consecutive
        hit = np.flatnonzero(run)
        out[int(u)] = float(g["cycle"].to_numpy()[hit[0]]) if len(hit) else np.nan
    return pd.Series(out, name="service_cycle")


def predictive(pred: pd.DataFrame, threshold: float, c: CostAssumptions = config.COSTS, consecutive: int = config.ALERT_CONSECUTIVE) -> dict:
    """Predictive maintenance: service when predicted RUL falls below ``threshold``."""
    life = unit_lives(pred)
    sc = trigger_cycles(pred, threshold, consecutive).reindex(life.index).to_numpy()
    return _summarise(f"Predictive (RUL<{threshold})", life.to_numpy(float), sc, c)


def threshold_sweep(pred: pd.DataFrame, thresholds: tuple[int, ...] = config.THRESHOLD_SWEEP, c: CostAssumptions = config.COSTS) -> pd.DataFrame:
    """Predictive-strategy outcomes for each threshold."""
    rows = [predictive(pred, t, c) | {"threshold": t} for t in thresholds]
    return pd.DataFrame(rows)


def compare_strategies(pred: pd.DataFrame, threshold: float = config.DEFAULT_RUL_THRESHOLD, c: CostAssumptions = config.COSTS, interval: int | None = None) -> pd.DataFrame:
    """Table of the 3 strategies with ``savings_vs_run_to_failure_pct`` and ``savings_vs_fixed_pct``."""
    life = unit_lives(pred).to_numpy(float)
    n = interval if interval is not None else best_fixed_interval(life, c)
    df = pd.DataFrame([run_to_failure(life, c), fixed_interval(life, n, c), predictive(pred, threshold, c)])
    base = df.loc[0, "total_cost"]
    df["savings_vs_run_to_failure_pct"] = 100 * (base - df["total_cost"]) / base
    df["savings_vs_fixed_pct"] = 100 * (df.loc[1, "total_cost"] - df["total_cost"]) / df.loc[1, "total_cost"]
    return df


def plot_cost_by_strategy(df: pd.DataFrame, out_dir: Path = config.FIGURES_DIR) -> Path:
    """Stacked cost components per strategy (2px surface gap between segments)."""
    apply_style()
    comps = [("unplanned_failure_cost", "Unplanned failures", PALETTE[1]), ("planned_maintenance_cost", "Planned maintenance", PALETTE[0]), ("lost_life_cost", "Useful life discarded", PALETTE[2])]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    bottom = np.zeros(len(df))
    for col, label, color in comps:
        v = df[col].to_numpy() / 1e6
        ax.bar(df["strategy"], v, bottom=bottom, color=color, label=label, width=0.5, edgecolor="white", linewidth=2)
        bottom += v
    for i, t in enumerate(df["total_cost"] / 1e6):
        sav = df.loc[i, "savings_vs_run_to_failure_pct"]
        ax.text(i, t + 0.08, f"{t:.2f}M" + (f"\n−{sav:.0f}% vs baseline" if sav > 0 else ""), ha="center", fontsize=9)
    ax.set(ylabel="total cost (millions, ASSUMED units)", title=f"Fleet cost over {int(df['n_units'].iloc[0])} engines — cost inputs are assumptions")
    ax.set_ylim(0, bottom.max() * 1.2)
    ax.legend(loc="upper right")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "20_cost_by_strategy.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_threshold_sweep(sweep: pd.DataFrame, baseline: float, fixed: float, best_t: int, out_dir: Path = config.FIGURES_DIR) -> Path:
    """Left: total cost vs RUL threshold. Right: failures vs average life discarded."""
    apply_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.4))
    a.plot(sweep["threshold"], sweep["total_cost"] / 1e6, color=PALETTE[0], marker="o", ms=4, label="Predictive")
    a.axhline(baseline / 1e6, color=PALETTE[1], ls="--", lw=1.2)
    a.text(sweep["threshold"].max(), baseline / 1e6, "run-to-failure ", color=PALETTE[1], ha="right", va="bottom")
    a.axhline(fixed / 1e6, color=MUTED, ls="--", lw=1.2)
    a.text(sweep["threshold"].max(), fixed / 1e6, "best fixed interval ", color=MUTED, ha="right", va="bottom")
    best = sweep.loc[sweep["threshold"] == best_t].iloc[0]
    a.scatter([best_t], [best["total_cost"] / 1e6], s=70, color=PALETTE[0], zorder=5, edgecolor="white", linewidth=2)
    a.annotate(f"lowest cost: RUL<{best_t}", (best_t, best["total_cost"] / 1e6), xytext=(8, 22), textcoords="offset points", color="#191919")
    a.set(xlabel="maintenance threshold on predicted RUL (cycles)", ylabel="total cost (millions, ASSUMED)", title="Threshold sweep: total cost")
    b.plot(sweep["threshold"], sweep["n_failures"], color=PALETTE[1], marker="o", ms=4, label="unplanned failures (count)")
    b.set(xlabel="maintenance threshold on predicted RUL (cycles)", title="Trade-off: failures vs wasted life (one shared axis)")
    b.plot(sweep["threshold"], sweep["avg_lost_life_cycles"], color=PALETTE[2], marker="o", ms=4, label="avg. life discarded per service (cycles)")
    b.set_ylabel("count / cycles")
    b.legend()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "21_threshold_sweep.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def run_business_analysis(pred: pd.DataFrame, c: CostAssumptions = config.COSTS, threshold: int = config.DEFAULT_RUL_THRESHOLD) -> dict:
    """Run comparison + sweep on OOF predictions, save figures, return a JSON-serialisable dict."""
    life = unit_lives(pred).to_numpy(float)
    interval = best_fixed_interval(life, c)
    table = compare_strategies(pred, threshold, c, interval)
    sweep = threshold_sweep(pred, c=c)
    best_t = int(sweep.loc[sweep["total_cost"].idxmin(), "threshold"])
    best_row = predictive(pred, best_t, c)
    base, fixed = table.loc[0, "total_cost"], table.loc[1, "total_cost"]
    plot_cost_by_strategy(table)
    plot_threshold_sweep(sweep, base, fixed, best_t)
    table.to_csv(config.REPORTS_DIR / "business_summary.csv", index=False)
    return {
        "assumptions_NOTE": "ALL COSTS ARE ILLUSTRATIVE ASSUMPTIONS, NOT REAL DATA",
        "assumptions": asdict(c),
        "evaluation": "100 train engines, full run-to-failure life, out-of-fold predicted RUL (best regressor)",
        "default_threshold": threshold,
        "fixed_interval_cycles": interval,
        "best_threshold": best_t,
        "best_threshold_total_cost": best_row["total_cost"],
        "best_threshold_savings_vs_run_to_failure_pct": 100 * (base - best_row["total_cost"]) / base,
        "strategies": {r["strategy"]: {k: v for k, v in r.items() if k != "strategy"} for r in table.to_dict("records")},
    }


def main() -> dict:
    """Read saved OOF predictions, run the analysis and merge it into ``models/metadata.json``."""
    pred = pd.read_csv(config.REPORTS_DIR / config.OOF_PREDICTIONS_FILE)
    res = run_business_analysis(pred)
    meta_path = config.MODELS_DIR / config.METADATA_FILE
    meta = json.loads(meta_path.read_text())
    meta["business"] = res
    meta_path.write_text(json.dumps(meta, indent=2))
    for name, r in res["strategies"].items():
        print(f"{name:28s} total {r['total_cost']:>12,.0f}  failures {r['n_failures']:3d}  savings vs RTF {r['savings_vs_run_to_failure_pct']:.1f}%")
    print("best threshold:", res["best_threshold"], f"({res['best_threshold_savings_vs_run_to_failure_pct']:.1f}% savings)")
    return res


if __name__ == "__main__":
    main()
