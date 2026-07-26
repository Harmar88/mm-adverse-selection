"""When does market making stop being profitable?

In the base (liquid) regime the answer is "never": a maker free to choose their
width can always retreat to a half-spread >= J, where informed traders never
trade with them, and harvest uninformed flow with zero adverse selection. Since
uninformed volume is always positive, that retreat is always (weakly) profitable.
So unprofitability requires a *friction* that prevents the retreat.

The natural friction is **competition**. If rivals will undercut any quote wider
than some competitive half-spread `h_c`, the maker cannot escape past the
informed edge `J`; they are forced to quote inside the cliff and absorb adverse
selection on every jump. This script asks: at a given competitive width, how
toxic must flow become before even the best-permitted maker loses money?

To make the frontier visible we use a **thin-flow regime** (`A = 15`, a less
liquid instrument) -- in the liquid `A = 140` regime the spread harvest is so
large that even a constrained maker stays profitable across any plausible
toxicity. This is stated plainly as a regime choice, not hidden.

Four makers are compared as toxicity rises:
  * three constrained to a fixed competitive width `h_c in {0.3, 0.5, 0.7}` (all
    inside the cliff, since `J = 1`);
  * one "free" maker quoting at `h = 1.1 >= J`, immune to informed flow.

The constrained makers cross zero at a critical toxicity; the free maker does
not. That contrast *is* the answer to the question.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(_SRC))

from mmsim import MarketParams, FixedSpread
from mmsim.batch import simulate_fair_value_batch, draw_uninformed_batch
from mmsim.engine_vec import run_batch

# --- Palette (shared with make_figures) ---------------------------------
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
RED, ORANGE, AQUA, BLUE = "#e34948", "#eb6834", "#1baf7a", "#2a78d6"

# --- Configuration ------------------------------------------------------
A_THIN = 15.0
JUMP_SIZE = 1.0
N_PATHS = 4000
LAMBDA_GRID = np.linspace(0.0, 30.0, 16)
COMPETITIVE_H = [0.3, 0.5, 0.7]     # forced inside the cliff (h < J)
FREE_H = 1.1                        # free to escape past J (h >= J), immune
SEED = 424242

FIGDIR = Path(__file__).resolve().parent.parent / "reports" / "figures"


def main() -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    all_h = COMPETITIVE_H + [FREE_H]
    pnl = {h: np.zeros(len(LAMBDA_GRID)) for h in all_h}
    pnl_se = {h: np.zeros(len(LAMBDA_GRID)) for h in all_h}

    for li, lam in enumerate(LAMBDA_GRID):
        params = MarketParams(jump_intensity=float(lam), jump_size=JUMP_SIZE, A=A_THIN)
        rng = np.random.default_rng(SEED + li)
        values, jump_dir = simulate_fair_value_batch(params, rng, N_PATHS)
        u_bid, u_ask = draw_uninformed_batch(params, rng, N_PATHS)
        for h in all_h:
            b = run_batch(FixedSpread(float(h)), values, jump_dir, u_bid, u_ask, params)
            pnl[h][li] = b.total_pnl.mean()
            pnl_se[h][li] = b.total_pnl.std(ddof=1) / np.sqrt(N_PATHS)
        print(f"  lambda_J={lam:5.1f} done ({time.perf_counter()-t0:5.1f}s)")

    # --- Locate each constrained maker's zero-crossing (linear interp) ----
    def zero_crossing(y: np.ndarray) -> float:
        for i in range(len(y) - 1):
            if y[i] >= 0 >= y[i + 1]:
                x0, x1 = LAMBDA_GRID[i], LAMBDA_GRID[i + 1]
                return x0 + (x1 - x0) * y[i] / (y[i] - y[i + 1])
        return float("nan")

    # --- Plot -------------------------------------------------------------
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"], "font.size": 10,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    ax.axhline(0.0, color=MUTED, lw=1.2)

    constrained_colours = [RED, ORANGE, AQUA]
    for h, c in zip(COMPETITIVE_H, constrained_colours):
        ax.plot(LAMBDA_GRID, pnl[h], color=c, lw=2.0, marker="o", ms=4)
        xc = zero_crossing(pnl[h])
        lbl = f"  h={h}"
        if not np.isnan(xc):
            ax.axvline(xc, color=c, lw=1.0, ls=":", alpha=0.7)
            lbl += f"  (unprofitable past $\\lambda_J$≈{xc:.0f})"
        ax.text(LAMBDA_GRID[-1], pnl[h][-1], lbl, color=c, va="center", fontsize=9)

    # Free maker: quotes past J, immune, stays positive.
    ax.plot(LAMBDA_GRID, pnl[FREE_H], color=BLUE, lw=2.4, marker="s", ms=4)
    ax.text(LAMBDA_GRID[-1], pnl[FREE_H][-1], f"  h={FREE_H} ≥ J (free to widen)",
            color=BLUE, va="center", fontsize=9)

    ax.set_xlabel("toxicity  $\\lambda_J$  (informed events / session)")
    ax.set_ylabel("mean P&L per session")
    ax.set_title("A maker forced by competition to quote inside the informed edge\n"
                 f"turns unprofitable past a critical toxicity — one free to widen never does\n"
                 f"(thin-flow regime, A={A_THIN:g}, J={JUMP_SIZE:g})",
                 fontsize=11, loc="left")
    ax.margins(x=0.14)
    fig.tight_layout()
    out = FIGDIR / "fig5_profitability_frontier.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\nSaved -> {out}\nTotal time: {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
