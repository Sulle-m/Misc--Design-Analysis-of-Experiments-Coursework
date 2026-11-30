"""Shared figure style.

Series colors were validated for color-vision deficiency and contrast on a white
surface (all-pairs check): cyan, burnt orange, violet. Structural ink uses the
navy and gray of the brand palette. Sequential maps run from a pale blue to navy.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy import stats  # noqa: E402

from .config import FIG_DIR  # noqa: E402

SERIES = ["#0096C7", "#E0662A", "#6A4CE2"]      # validated categorical order
NAVY = "#0A1F3C"                                 # reference and fit lines, emphasis
NAVY_2 = "#12345C"
INK = "#1A1A1A"                                  # text
INK_2 = "#5A6B7B"                                # secondary text, axes
GRID = "#DCE6EC"
FILL = "#EAF4F8"
FILL_2 = "#F5F8FA"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "brand_seq", ["#F5F8FA", "#EAF4F8", "#9ADBEB", "#00B4D8", "#0096C7", "#12345C", "#0A1F3C"])

FULL_WIDTH = 6.3     # inches, text width of the report (16 cm)


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.5, "xtick.color": INK_2, "ytick.color": INK_2,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK, "legend.frameon": False, "legend.fontsize": 7.5,
        "lines.linewidth": 1.6, "lines.markersize": 4.5, "figure.dpi": 110, "savefig.dpi": 220,
        "savefig.bbox": "tight", "axes.prop_cycle": matplotlib.cycler(color=SERIES),
    })


def savefig(fig, name: str, show: bool = True) -> str:
    """Save a figure to results/figures and, inside a notebook, show the saved file inline."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    if show:
        try:
            from IPython import get_ipython
            from IPython.display import Image, display
            if get_ipython() is not None:
                display(Image(filename=str(path), width=720))
        except ImportError:
            pass
    return str(path)


PERCENTS = {"normal": np.array([0.1, 1, 5, 20, 50, 80, 95, 99, 99.9]),
            "lognormal": np.array([0.1, 1, 5, 20, 50, 80, 95, 99, 99.9]),
            "weibull": np.array([0.1, 1, 10, 30, 60, 90, 99.9])}   # 5 and 10 are too close on this scale


def nice_log_ticks(lo: float, hi: float, max_ticks: int = 5) -> list[float]:
    """Tick positions from the 1-2-5 sequence (finer if the range is narrow) between lo and hi."""
    best: list[float] = []
    for mantissas in ((1,), (1, 2, 5), (1, 2, 3, 5), (1, 1.5, 2, 3, 4, 5, 6, 8)):
        cands = sorted(m * 10.0 ** e for e in range(int(np.floor(np.log10(lo))) - 1, int(np.ceil(np.log10(hi))) + 1)
                       for m in mantissas)
        ticks = [float(f"{c:.6g}") for c in cands if lo <= c <= hi]
        if len(ticks) > len(best):
            best = ticks
        if len(ticks) >= 3:
            break
    if len(best) > max_ticks:
        best = best[:: int(np.ceil(len(best) / max_ticks))]
    return best


def probability_axes(ax, d: dict, dist: str, title: str, xlabel: str, color: str = SERIES[0]) -> None:
    """Draw a probability plot with a percent axis, as in Minitab.

    d comes from analysis.probability_plot_data. Points follow the fitted line when
    the distribution describes the data.
    """
    from matplotlib.ticker import FormatStrFormatter, NullFormatter, NullLocator

    ax.scatter(d["x"], d["q"], s=6, color=color, alpha=0.75, linewidths=0, zorder=3)
    ax.plot(d["line_x"], d["q"], color=NAVY, lw=1.1, zorder=4)
    percents = PERCENTS[dist]
    pct = percents / 100
    ticks = np.log(-np.log(1 - pct)) if dist == "weibull" else stats.norm.ppf(pct)
    lo, hi = d["q"].min(), d["q"].max()
    keep = (ticks >= lo - 0.3) & (ticks <= hi + 0.3)
    ax.set_yticks(ticks[keep])
    ax.set_yticklabels([f"{p:g}" for p in percents[keep]])
    if dist in ("lognormal", "weibull"):
        ax.set_xscale("log")
        xmin = min(d["x"].min(), d["line_x"].min())
        xmax = max(d["x"].max(), d["line_x"].max())
        ax.set_xticks(nice_log_ticks(xmin, xmax))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Percent")
    # A² for the Anderson-Darling statistic: "AD" would clash with the A x D interaction
    txt = f"PPCC {d['ppcc']:.4f}\nA² {d['AD']:.2f}"
    if "AD_p" in d:
        p = d["AD_p"]   # same format as the report tables
        p_text = "P < 0.0001" if p < 0.0001 else f"P = {p:.4f}" if p < 0.001 else f"P = {p:.3f}"
        txt += f"\n{p_text}"
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", ha="left", fontsize=7, color=INK,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRID, lw=0.5))
