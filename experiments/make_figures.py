"""Render the study's figures from the cached sweep results.

Kept separate from `run_sweep.py` so figures can be iterated without paying the
simulation cost again. All styling choices follow a colorblind-safe, print-safe
palette (validated with the data-viz method): categorical hues assigned in a
fixed order, thin marks, recessive grid, direct labels rather than a reliance on
color alone, and no dual-axis charts.

Figures produced (into reports/figures/):

  fig1_width_heatmap.png
      Mean P&L over the (toxicity, half-spread) grid, with the optimal-width
      ridge traced and the informed edge J marked. The headline: the profitable
      band of quote widths climbs toward J as flow gets toxic.

  fig2_optimal_width.png
      Two stacked panels sharing the toxicity axis. Top: the optimal half-spread
      versus toxicity, against the J reference line. Bottom: profit at the
      optimal width versus a naive tight quoter and a wide quoter -- the naive
      quoter's collapse is the cost of not adapting.

  fig3_attribution.png
      Small multiples, one per strategy: mean P&L decomposed into spread capture
      and adverse-selection cost as toxicity rises, with net P&L overlaid.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# --- Palette (validated, colorblind-safe; fixed categorical order) ------
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"
BLUE = "#2a78d6"     # slot 1
ORANGE = "#eb6834"   # slot 2
AQUA = "#1baf7a"     # slot 3
RED = "#e34948"      # slot 8
VIOLET = "#4a3aa7"   # slot 7

DATA = Path(__file__).resolve().parent.parent / "reports" / "data" / "sweep.npz"
FIGDIR = Path(__file__).resolve().parent.parent / "reports" / "figures"


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 9,
    })


def load():
    if not DATA.exists():
        raise SystemExit(f"No data at {DATA}. Run experiments/run_sweep.py first.")
    return np.load(DATA, allow_pickle=True)


def fig1_heatmap(d) -> None:
    lam, h, pnl, J = d["lambda_grid"], d["h_grid"], d["pnl_mean"], float(d["jump_size"])
    opt_h = h[np.argmax(pnl, axis=1)]

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    # Mean P&L is positive everywhere in this regime, so magnitude is the job:
    # a single-hue sequential ramp (light = low profit, dark = high), not a
    # diverging map. Built from the palette's blue sequential steps.
    blues = LinearSegmentedColormap.from_list(
        "seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281"])
    im = ax.pcolormesh(h, lam, pnl, cmap=blues, shading="gouraud")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("mean P&L per session", color=INK)
    cbar.outline.set_edgecolor(MUTED)

    # The optimal-width ridge and the informed edge J. The ridge climbs toward
    # J as toxicity rises but stays below it: rich uninformed flow makes some
    # pick-off worth tolerating rather than quoting all the way out to immunity.
    ax.plot(opt_h, lam, color=INK, lw=2.2, marker="o", ms=4,
            label="optimal half-spread  $h^*$")
    ax.axvline(J, color=ORANGE, lw=2.0, ls="--", label=f"informed edge  J = {J:g}")

    ax.set_xlabel("fixed half-spread  h")
    ax.set_ylabel("toxicity  $\\lambda_J$  (informed events / session)")
    ax.set_title("Optimal quote width climbs toward the informed edge as flow\n"
                 "turns toxic — but rich uninformed flow keeps it just short of J",
                 fontsize=11, loc="left")
    ax.legend(loc="upper left", facecolor=SURFACE, framealpha=0.85)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig4_width_heatmap.png", dpi=150)
    plt.close(fig)


def fig2_optimal_width(d) -> None:
    lam, h, pnl, J = d["lambda_grid"], d["h_grid"], d["pnl_mean"], float(d["jump_size"])
    opt_idx = np.argmax(pnl, axis=1)
    opt_h = h[opt_idx]
    opt_pnl = pnl[np.arange(len(lam)), opt_idx]

    # Profit of two non-adaptive quoters for contrast: pick the grid columns
    # closest to a tight (0.3) and a wide (1.3) half-spread.
    tight_i = int(np.argmin(np.abs(h - 0.3)))
    wide_i = int(np.argmin(np.abs(h - 1.3)))
    tight_pnl, wide_pnl = pnl[:, tight_i], pnl[:, wide_i]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 7.0), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 1.15]})

    # Top: optimal width vs toxicity, against J. Headroom above J so the
    # reference label sits below the panel title without colliding.
    ax1.plot(lam, opt_h, color=BLUE, lw=2.2, marker="o", ms=5)
    ax1.axhline(J, color=ORANGE, lw=1.6, ls="--")
    ax1.set_ylim(opt_h.min() - 0.05, J + 0.12)
    ax1.text(lam[1], J - 0.03, f"informed edge  J = {J:g}", color=ORANGE,
             ha="left", va="top", fontsize=9)
    ax1.text(lam[-1], opt_h[-1], "  optimal $h^*$", color=BLUE,
             ha="left", va="center", fontsize=9)
    ax1.set_ylabel("optimal half-spread  $h^*$")
    ax1.set_title("The optimal maker widens toward the informed edge as toxicity rises;\n"
                  "a static quoter's profit decays while the adaptive one holds",
                  fontsize=11, loc="left", pad=10)

    # Bottom: profit of optimal vs naive quoters. Direct-labelled, no legend box.
    ax2.axhline(0.0, color=MUTED, lw=1.0)
    ax2.plot(lam, opt_pnl, color=BLUE, lw=2.2, marker="o", ms=5)
    ax2.plot(lam, tight_pnl, color=RED, lw=2.0, marker="s", ms=4)
    ax2.plot(lam, wide_pnl, color=AQUA, lw=2.0, marker="^", ms=4)
    ax2.text(lam[-1], opt_pnl[-1], "  optimal", color=BLUE, va="center", fontsize=9)
    ax2.text(lam[-1], tight_pnl[-1], f"  naive tight (h={h[tight_i]:.1f})",
             color=RED, va="center", fontsize=9)
    ax2.text(lam[-1], wide_pnl[-1], f"  wide (h={h[wide_i]:.1f})",
             color=AQUA, va="center", fontsize=9)
    ax2.set_xlabel("toxicity  $\\lambda_J$  (informed events / session)")
    ax2.set_ylabel("mean P&L per session")

    fig.tight_layout()
    fig.subplots_adjust(right=0.80)
    fig.savefig(FIGDIR / "fig1_optimal_width.png", dpi=150)
    plt.close(fig)


def fig3_attribution(d) -> None:
    lam = d["lambda_grid"]
    names = [str(x) for x in d["strat_names"]]
    titles = {"fixed_0.5": "Fixed spread (h = 0.5)",
              "linear_skew": "Linear inventory skew",
              "avellaneda_stoikov": "Avellaneda–Stoikov"}

    fig, axes = plt.subplots(1, len(names), figsize=(10.5, 3.9), sharey=True)
    for ax, name in zip(axes, names):
        spread = d[f"{name}__spread"]
        adverse = d[f"{name}__adverse"]
        total = d[f"{name}__total"]
        ax.axhline(0.0, color=MUTED, lw=1.0)
        ax.plot(lam, spread, color=BLUE, lw=2.0)
        ax.plot(lam, adverse, color=RED, lw=2.0)
        ax.plot(lam, total, color=INK, lw=2.2, ls=(0, (1, 1)))
        ax.set_title(titles.get(name, name), fontsize=10, loc="left")
        ax.set_xlabel("toxicity  $\\lambda_J$")
    axes[0].set_ylabel("mean P&L per session")

    # One direct-labelled legend on the first panel (identity never color-alone).
    axes[0].text(lam[-1], d[f"{names[0]}__spread"][-1], " spread", color=BLUE,
                 va="center", fontsize=8.5)
    axes[0].text(lam[-1], d[f"{names[0]}__adverse"][-1], " adverse sel.", color=RED,
                 va="center", fontsize=8.5)
    axes[0].text(lam[-1], d[f"{names[0]}__total"][-1], " net", color=INK,
                 va="bottom", fontsize=8.5)

    fig.suptitle("Getting picked off still earns the spread — the loss is the markout on top; "
                 "net P&L erodes slowly as adverse selection grows",
                 fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGDIR / "fig2_attribution.png", dpi=150)
    plt.close(fig)


def fig3_risk_return(d) -> None:
    """The market-maker's real decision: return per unit of inventory risk.

    Net P&L is similar across the three strategies -- they all capture roughly
    the same spread and eat roughly the same adverse selection. Where they
    differ enormously is *inventory risk*: how large a position they leave on
    the book. This is the figure a trading desk actually cares about, because a
    strategy with the same expected P&L and a third of the risk is strictly
    better. Each strategy traces a short trajectory as toxicity rises; the
    horizontal separation between the trajectories is the whole point.
    """
    lam = d["lambda_grid"]
    names = [str(x) for x in d["strat_names"]]
    colour = {"fixed_0.5": RED, "linear_skew": AQUA, "avellaneda_stoikov": BLUE}
    label = {"fixed_0.5": "fixed (h=0.5)", "linear_skew": "linear skew",
             "avellaneda_stoikov": "Avellaneda–Stoikov"}

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    for name in names:
        risk = d[f"{name}__inv_risk"]
        net = d[f"{name}__total"]
        c = colour[name]
        # Marker size grows with toxicity, so the direction of travel is legible
        # without a colour axis.
        sizes = 25 + 90 * (lam - lam.min()) / (lam.max() - lam.min())
        ax.plot(risk, net, color=c, lw=1.4, alpha=0.55, zorder=1)
        ax.scatter(risk, net, s=sizes, color=c, edgecolor=SURFACE, linewidth=0.8,
                   zorder=2)
        # Direct label at the low-toxicity end of each trajectory.
        ax.text(risk[0], net[0] + 0.6, label[name], color=c, fontsize=9.5,
                ha="center", va="bottom")

    ax.set_xlabel("inventory risk  (std of terminal inventory)")
    ax.set_ylabel("mean net P&L per session")
    ax.set_title("Same money, a fraction of the risk: skewing barely changes return\n"
                 "but collapses inventory risk (marker size grows with toxicity)",
                 fontsize=11, loc="left")
    ax.margins(x=0.12, y=0.18)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig3_risk_return.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    _style()
    d = load()
    fig2_optimal_width(d)     # -> fig1_optimal_width.png (headline)
    fig3_attribution(d)       # -> fig2_attribution.png  (mechanism)
    fig3_risk_return(d)       # -> fig3_risk_return.png  (the MM payoff)
    fig1_heatmap(d)           # -> fig4_width_heatmap.png (appendix landscape)
    print(f"Figures written to {FIGDIR}")


if __name__ == "__main__":
    main()
