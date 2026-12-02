"""Shared matplotlib style (validated categorical palette, light surface, thin marks)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots, fixed order (blue, orange, aqua, violet, magenta, green)
PALETTE = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac", "#008a17"]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
DIVERGING = ["#257de0", "#f2f2f2", "#f47230"]  # cool pole, neutral midpoint, warm pole


def apply_style() -> None:
    """Apply the project's matplotlib rcParams (thin lines, recessive grid, no top/right spines)."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": TEXT,
            "lines.linewidth": 1.6,
            "axes.prop_cycle": plt.cycler(color=PALETTE),
            "legend.frameon": False,
            "font.size": 9,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )
