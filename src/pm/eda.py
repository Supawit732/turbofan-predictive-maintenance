"""EDA figures for Phase 1 (the notebook calls these; logic lives here)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from . import config, data, labels
from .plotting import DIVERGING, MUTED, PALETTE, apply_style


def _save(fig: plt.Figure, name: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_sensor_trends(train: pd.DataFrame, units: tuple[int, ...] = (1, 25, 60, 90), out_dir: Path = config.FIGURES_DIR) -> Path:
    """Grid of all 21 sensors vs cycle for a few sample units; dropped sensors are marked."""
    apply_style()
    stats = data.sensor_statistics(train)
    fig, axes = plt.subplots(7, 3, figsize=(13, 17), sharex=False)
    for ax, s in zip(axes.ravel(), config.SENSOR_COLS):
        for color, u in zip(PALETTE, units):
            d = train[train["unit"] == u]
            ax.plot(d["cycle"], d[s], color=color, label=f"unit {u}")
        dropped = bool(stats.loc[s, "near_constant"])
        ax.set_title(f"{s}  {'(DROPPED: near-constant)' if dropped else ''}", color="#b3261e" if dropped else "#191919")
        ax.set_xlabel("cycle")
    axes[0, 0].legend(ncol=2, fontsize=7)
    fig.suptitle("Sensor trends vs cycle for sample units", y=1.0, fontsize=13)
    fig.tight_layout()
    return _save(fig, "01_sensor_trends_sample_units.png", out_dir)


def plot_sensor_variance(train: pd.DataFrame, out_dir: Path = config.FIGURES_DIR) -> Path:
    """Bar chart of per-sensor std (log scale) with the near-constant threshold."""
    apply_style()
    stats = data.sensor_statistics(train).loc[config.SENSOR_COLS]
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = [MUTED if nc else PALETTE[0] for nc in stats["near_constant"]]
    ax.bar(stats.index, stats["std"].clip(lower=1e-6), color=colors, width=0.6)
    ax.set_yscale("log")
    ax.axhline(config.MIN_STD, color=PALETTE[1], lw=1.2, ls="--")
    ax.text(len(stats) - 0.5, config.MIN_STD * 1.4, f"std threshold = {config.MIN_STD:g}", color=PALETTE[1], ha="right")
    ax.set_ylabel("std on train (log; zeros floored at 1e-6)")
    ax.set_title("Sensor standard deviation — gray bars are near-constant (≤2 distinct values or std below threshold) and dropped")
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right")
    return _save(fig, "02_sensor_variance.png", out_dir)


def plot_correlation_heatmap(train: pd.DataFrame, out_dir: Path = config.FIGURES_DIR) -> Path:
    """Correlation heatmap of retained sensors + RUL (diverging, neutral midpoint)."""
    apply_style()
    cols = data.select_sensors(train)
    corr = labels.add_rul(train)[cols + ["rul"]].corr()
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.1f}", ha="center", va="center", fontsize=6.5, color="#191919")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Correlation of retained sensors (and clipped RUL)")
    return _save(fig, "03_correlation_heatmap.png", out_dir)


def plot_rul_labels(train: pd.DataFrame, unit: int = 1, out_dir: Path = config.FIGURES_DIR) -> Path:
    """Left: raw vs clipped RUL for one unit. Right: histogram of engine lifetimes."""
    apply_style()
    lab = labels.add_alert_label(labels.add_rul(train))
    d = lab[lab["unit"] == unit]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
    a.plot(d["cycle"], d["rul_raw"], color=MUTED, ls="--", label="raw RUL")
    a.plot(d["cycle"], d["rul"], color=PALETTE[0], label=f"clipped RUL (cap {config.RUL_CLIP})")
    a.axhline(config.ALERT_HORIZON, color=PALETTE[1], lw=1)
    a.text(1, config.ALERT_HORIZON + 4, f"alert zone: RUL ≤ {config.ALERT_HORIZON}", color=PALETTE[1])
    a.set(xlabel="cycle", ylabel="RUL (cycles)", title=f"RUL labels for unit {unit}")
    a.legend()
    life = train.groupby("unit")["cycle"].max()
    b.hist(life, bins=20, color=PALETTE[0], edgecolor="white")
    b.set(xlabel="engine life (cycles)", ylabel="# engines", title=f"Lifetime distribution (n={len(life)}, mean {life.mean():.0f})")
    return _save(fig, "04_rul_labels_and_lifetimes.png", out_dir)


def plot_sensor_vs_rul(train: pd.DataFrame, sensors: tuple[str, ...] = ("sensor_11", "sensor_4", "sensor_12", "sensor_7"), out_dir: Path = config.FIGURES_DIR) -> Path:
    """Sensor value vs RUL (all units) — shows degradation signal that models exploit."""
    apply_style()
    lab = labels.add_rul(train)
    fig, axes = plt.subplots(1, len(sensors), figsize=(14, 3.4))
    rng = np.random.default_rng(config.RANDOM_SEED)
    sample = lab.iloc[rng.choice(len(lab), 4000, replace=False)]
    for ax, s in zip(axes, sensors):
        ax.scatter(sample["rul_raw"], sample[s], s=3, alpha=0.35, color=PALETTE[0], linewidths=0)
        ax.invert_xaxis()
        ax.set(xlabel="RUL (cycles, → failure)", title=s)
    return _save(fig, "05_sensor_vs_rul.png", out_dir)


def run_all(out_dir: Path = config.FIGURES_DIR) -> list[Path]:
    """Generate every Phase-1 figure."""
    train = data.load_train()
    return [
        plot_sensor_trends(train, out_dir=out_dir),
        plot_sensor_variance(train, out_dir=out_dir),
        plot_correlation_heatmap(train, out_dir=out_dir),
        plot_rul_labels(train, out_dir=out_dir),
        plot_sensor_vs_rul(train, out_dir=out_dir),
    ]


if __name__ == "__main__":
    for p in run_all():
        print(p)
