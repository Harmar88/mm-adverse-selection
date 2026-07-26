"""Compute the study's headline results and cache them to disk.

Two experiments, both driven by the vectorised engine:

1.  **Quote-width sweep.** For a grid of toxicity levels `lambda_J` and a grid
    of fixed half-spreads `h`, the mean P&L of a `FixedSpread(h)` market maker.
    Within each toxicity level every half-spread is evaluated on the *same*
    batch of paths (common random numbers), so the P&L-versus-`h` curve is
    smooth and its argmax -- the optimal width -- is well determined even at a
    moderate path count. This produces the optimal-width-versus-toxicity result.

2.  **Strategy attribution across toxicity.** For the three strategies, the
    mean P&L decomposed into spread / adverse-selection / inventory as toxicity
    rises. This shows *how* each strategy's economics change, not just that they
    do.

Results are written to `reports/data/sweep.npz`. Plotting is a separate script
so figures can be re-tuned without recomputing (the sweep takes a few minutes).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

# Make the package importable whether run from repo root or the experiments dir.
_SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(_SRC))

from mmsim import MarketParams, FixedSpread, LinearSkew, AvellanedaStoikov
from mmsim.batch import simulate_fair_value_batch, draw_uninformed_batch
from mmsim.engine_vec import run_batch

# --- Experiment configuration -------------------------------------------
JUMP_SIZE = 1.0          # informed trader's edge; the width scale everything is measured against
GAMMA = 0.1              # Avellaneda-Stoikov risk aversion
N_PATHS = 2500           # paths per (toxicity) batch
LAMBDA_GRID = np.linspace(0.0, 25.0, 11)     # toxicity levels (jumps per session)
H_GRID = np.linspace(0.1, 1.8, 24)           # candidate fixed half-spreads
SEED = 20260723

OUT = Path(__file__).resolve().parent.parent / "reports" / "data" / "sweep.npz"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    n_lam, n_h = len(LAMBDA_GRID), len(H_GRID)

    # Experiment 1 output: mean P&L on the (toxicity x half-spread) grid.
    pnl_mean = np.zeros((n_lam, n_h))
    pnl_std = np.zeros((n_lam, n_h))

    # Experiment 2 output: per-strategy P&L attribution vs toxicity.
    strat_names = ["fixed_0.5", "linear_skew", "avellaneda_stoikov"]
    attr = {
        name: {k: np.zeros(n_lam) for k in ("total", "spread", "adverse", "inventory",
                                            "inv_risk", "picked")}
        for name in strat_names
    }

    for li, lam in enumerate(LAMBDA_GRID):
        params = MarketParams(jump_intensity=float(lam), jump_size=JUMP_SIZE)
        rng = np.random.default_rng(SEED + li)

        # One shared batch of markets for this toxicity level. Every strategy
        # and every candidate half-spread below trades against these exact
        # paths, which is what makes the comparisons controlled.
        values, jump_dir = simulate_fair_value_batch(params, rng, N_PATHS)
        u_bid, u_ask = draw_uninformed_batch(params, rng, N_PATHS)

        # --- Experiment 1: sweep half-spread -----------------------------
        for hi, h in enumerate(H_GRID):
            b = run_batch(FixedSpread(float(h)), values, jump_dir, u_bid, u_ask, params)
            pnl_mean[li, hi] = b.total_pnl.mean()
            pnl_std[li, hi] = b.total_pnl.std(ddof=1)

        # --- Experiment 2: three strategies on the same batch ------------
        strategies = [
            FixedSpread(half_spread=0.5, name="fixed_0.5"),
            LinearSkew(half_spread=0.6, skew=0.15, name="linear_skew"),
            AvellanedaStoikov(gamma=GAMMA, market=params, name="avellaneda_stoikov"),
        ]
        for strat in strategies:
            b = run_batch(strat, values, jump_dir, u_bid, u_ask, params)
            a = attr[strat.name]
            a["total"][li] = b.total_pnl.mean()
            a["spread"][li] = b.spread.mean()
            a["adverse"][li] = b.adverse_selection.mean()
            a["inventory"][li] = b.inventory.mean()
            a["inv_risk"][li] = b.final_inventory.std(ddof=1)
            a["picked"][li] = b.n_informed_fills.mean()

        print(f"  lambda_J={lam:5.1f}  done  "
              f"({time.perf_counter() - t_start:5.1f}s elapsed)")

    # Flatten the attribution dict into arrays for npz storage.
    save_kwargs = dict(
        lambda_grid=LAMBDA_GRID,
        h_grid=H_GRID,
        pnl_mean=pnl_mean,
        pnl_std=pnl_std,
        jump_size=JUMP_SIZE,
        n_paths=N_PATHS,
        strat_names=np.array(strat_names),
    )
    for name in strat_names:
        for k, arr in attr[name].items():
            save_kwargs[f"{name}__{k}"] = arr

    np.savez(OUT, **save_kwargs)
    print(f"\nSaved -> {OUT}")
    print(f"Total time: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
