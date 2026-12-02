"""Metrics and evaluation plots (regression + alert classification)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, mean_absolute_error, precision_score, recall_score

from . import config
from .plotting import MUTED, PALETTE, apply_style


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""
    return float(mean_absolute_error(y_true, y_pred))


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """NASA asymmetric score (PHM08): late predictions (pred > true) are penalised more.

    ``d = pred - true``; ``s = sum(exp(-d/13) - 1)`` if ``d < 0`` else ``sum(exp(d/10) - 1)``. Lower is better.
    """
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """RMSE, MAE and NASA score."""
    return {"rmse": rmse(y_true, y_pred), "mae": mae(y_true, y_pred), "nasa_score": nasa_score(y_true, y_pred)}


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    """Precision, recall, F1 and confusion matrix ``[[tn, fp], [fn, tp]]`` for the alert label."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),
    }


def best_f1_threshold(y_true: np.ndarray, score: np.ndarray, higher_is_alert: bool = True) -> float:
    """Threshold on ``score`` maximising F1 (used with OOF predictions only)."""
    s = np.asarray(score, float)
    cands = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    best, best_t = -1.0, float(cands[0])
    for t in cands:
        pred = (s >= t) if higher_is_alert else (s <= t)
        f = f1_score(y_true, pred, zero_division=0)
        if f > best:
            best, best_t = f, float(t)
    return best_t


def plot_pred_vs_true(y_true: np.ndarray, preds: dict[str, np.ndarray], out_dir: Path = config.FIGURES_DIR) -> Path:
    """Scatter of predicted vs true RUL on the test set, one panel per model."""
    apply_style()
    fig, axes = plt.subplots(1, len(preds), figsize=(4.2 * len(preds), 4), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    lim = max(float(np.max(y_true)), 130) + 5
    for ax, (name, p), color in zip(axes, preds.items(), PALETTE):
        ax.scatter(y_true, p, s=16, color=color, alpha=0.8, linewidths=0)
        ax.plot([0, lim], [0, lim], color=MUTED, lw=1, ls="--")
        ax.set(title=f"{name}\nRMSE {rmse(y_true, p):.1f} · score {nasa_score(y_true, p):,.0f}", xlabel="true RUL at last cycle", xlim=(0, lim), ylim=(0, lim))
    axes[0].set_ylabel("predicted RUL")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "10_pred_vs_true_test.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_confusion_matrix(cm: list[list[int]], title: str, out_dir: Path = config.FIGURES_DIR, name: str = "11_confusion_matrix.png") -> Path:
    """Annotated 2×2 confusion-matrix heatmap (single-hue sequential)."""
    apply_style()
    cm_a = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm_a, cmap="Blues", vmin=0)
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm_a[i, j]), ha="center", va="center", fontsize=16, color="white" if cm_a[i, j] > cm_a.max() / 2 else "#191919")
    ax.set_xticks([0, 1], ["no alert", "alert"])
    ax.set_yticks([0, 1], ["healthy", f"fails ≤ {config.ALERT_HORIZON}"])
    ax.set(xlabel="predicted", ylabel="actual", title=title)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path)
    plt.close(fig)
    return path
