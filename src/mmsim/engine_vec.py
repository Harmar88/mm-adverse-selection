"""Vectorised engine: run one strategy over many paths simultaneously.

Same model, same accounting, same P&L attribution as `engine.run_path` -- but
instead of looping over paths in Python, it loops over the `n_steps` time steps
and does every path at once with NumPy. There are only ~2000 Python iterations
regardless of how many paths are simulated, so 20,000 paths cost barely more
than 2,000.

The idea that makes this possible
---------------------------------
Within a single time step the paths are *independent*: each path's fill depends
only on its own current fair value, its own inventory, and its own random
draws. The sequential dependence is purely *across* steps (today's inventory
feeds tomorrow's). So we keep the step loop -- it is genuinely sequential and
cannot be vectorised away -- but collapse the path loop into array operations.
State that was a scalar per path (inventory, cash, ...) becomes a length-`P`
vector; a fill "event" becomes a boolean mask over paths.

Correctness is not assumed
--------------------------
This engine is validated by feeding it the *identical* pre-built market arrays
that the reference `engine.run_path` consumes, and requiring per-path P&L to
match to floating-point tolerance (see the validation script / tests). The
readable engine is the source of truth; this one only has to agree with it.

Why the strategy objects need no changes
----------------------------------------
Every strategy's `quote` method is written as elementwise arithmetic on its
inputs. NumPy broadcasting means calling `strategy.quote(s_vec, inv_vec, t)`
with a fair-value vector and an inventory vector returns bid/ask *vectors* with
no special-casing. The one scalar piece (Avellaneda-Stoikov's `ln(1+gamma/k)`
spread term) depends only on `t`, so it stays a scalar and broadcasts. The
strategies are thus shared verbatim between the two engines, which is itself
part of why the two agree.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .params import MarketParams
from .strategy import Strategy


@dataclass
class BatchResult:
    """Per-path outcomes from running one strategy over a batch of paths.

    Every array has shape `(n_paths,)` and entry `p` is exactly what
    `engine.run_path` would have returned for path `p` in its scalar fields.
    Keeping the full per-path vectors (rather than only their means) lets the
    caller compute any statistic -- mean, std, Sharpe, quantiles, tail risk --
    without re-running anything.

    Attributes
    ----------
    total_pnl:
        `cash + inventory * S_T` per path.
    final_inventory:
        Inventory carried into the close per path.
    max_abs_inventory:
        Peak absolute inventory reached per path (a risk-limit proxy).
    n_informed_fills:
        Number of times each path was picked off by informed flow.
    spread, adverse_selection, inventory:
        The three P&L attribution components per path. By construction
        `spread + adverse_selection + inventory == total_pnl` for every path.
    """

    total_pnl: np.ndarray
    final_inventory: np.ndarray
    max_abs_inventory: np.ndarray
    n_informed_fills: np.ndarray
    spread: np.ndarray = field(repr=False)
    adverse_selection: np.ndarray = field(repr=False)
    inventory: np.ndarray = field(repr=False)

    def check_identity(self, tol: float = 1e-6) -> None:
        """Verify the attribution identity holds for every path.

        The three components are built to sum to the total exactly, so a
        violation means an accounting bug. We check it here rather than trust
        it, on the same principle as the reference engine.
        """
        residual = np.abs(
            self.spread + self.adverse_selection + self.inventory - self.total_pnl
        )
        worst = float(residual.max()) if residual.size else 0.0
        if worst > tol:
            raise AssertionError(
                f"Vectorised P&L attribution identity violated: max residual "
                f"{worst:.3e} exceeds tol {tol:.0e} across {residual.size} paths."
            )


def run_batch(
    strategy: Strategy,
    values: np.ndarray,
    jump_dir: np.ndarray,
    u_bid: np.ndarray,
    u_ask: np.ndarray,
    params: MarketParams,
) -> BatchResult:
    """Run `strategy` over a whole batch of pre-drawn paths.

    Parameters
    ----------
    values:
        `(n_paths, n_steps + 1)` fair-value trajectories from
        `simulate_fair_value_batch`.
    jump_dir:
        `(n_paths, n_steps)` jump signs.
    u_bid, u_ask:
        `(n_paths, n_steps)` uninformed-arrival uniforms from
        `draw_uninformed_batch`.
    params:
        The market environment. Must match the one the arrays were drawn under.

    Returns
    -------
    A `BatchResult` whose per-path entries equal the scalar `RunResult` fields
    of the reference engine, path for path.
    """
    params.validate()

    n_paths = values.shape[0]
    n = params.n_steps
    dt = params.dt
    J = params.jump_size

    times = np.linspace(0.0, params.T, n + 1)

    # Per-path running state. Everything that was a scalar in the reference
    # engine is now a length-`n_paths` vector.
    inv = np.zeros(n_paths, dtype=np.int64)
    cash = np.zeros(n_paths, dtype=np.float64)
    spread_pnl = np.zeros(n_paths, dtype=np.float64)
    adverse_pnl = np.zeros(n_paths, dtype=np.float64)
    n_informed = np.zeros(n_paths, dtype=np.int64)
    max_abs_inv = np.zeros(n_paths, dtype=np.int64)

    for i in range(n):
        s = values[:, i]                    # fair value quoted around, per path
        t = times[i]
        bid, ask = strategy.quote(s, inv, t)  # broadcasts -> two (n_paths,) arrays

        jd = jump_dir[:, i]
        future_jump = J * jd                # signed jump, 0 where no jump
        s_after = s + future_jump           # markout reference for this step

        # A local helper that applies one class of fill (a boolean mask over
        # paths, a fixed side, and a price vector) to every running total at
        # once. This is the vectorised analogue of the reference engine's
        # `for fill in fills:` body, and encodes the exact same four updates:
        #   inventory  += side
        #   cash       -= side * price
        #   spread_pnl += side * (fair_value - price)
        #   adverse    += side * (fair_value_after_jump - fair_value)
        def apply(mask: np.ndarray, side: int, price: np.ndarray) -> None:
            m = mask.astype(np.float64)
            inv[:] = inv + side * mask                 # int update
            cash[:] = cash - side * m * price
            spread_pnl[:] = spread_pnl + side * m * (s - price)
            adverse_pnl[:] = adverse_pnl + side * m * (s_after - s)

        # --- Informed trader (resolved first, as in the reference) -----------
        # Up-jump coming: informed lifts the ask iff it is stale (ask < S + J).
        sell_informed = (jd == 1) & (ask < s_after)
        # Down-jump coming: informed hits the bid iff bid > S - J.
        buy_informed = (jd == -1) & (bid > s_after)
        apply(sell_informed, -1, ask)
        apply(buy_informed, +1, bid)
        n_informed[:] = (
            n_informed + sell_informed.astype(np.int64) + buy_informed.astype(np.int64)
        )

        # --- Uninformed traders ---------------------------------------------
        # Fill probability per side, clamped at delta=0 so quoting through the
        # mid cannot manufacture unbounded volume (same clamp as the reference).
        delta_bid = np.maximum(s - bid, 0.0)
        delta_ask = np.maximum(ask - s, 0.0)
        p_bid = 1.0 - np.exp(-params.A * np.exp(-params.k * delta_bid) * dt)
        p_ask = 1.0 - np.exp(-params.A * np.exp(-params.k * delta_ask) * dt)
        buy_unf = u_bid[:, i] < p_bid
        sell_unf = u_ask[:, i] < p_ask
        apply(buy_unf, +1, bid)
        apply(sell_unf, -1, ask)

        # Peak-inventory tracking, once per step after all fills (matches the
        # reference engine's placement exactly).
        np.maximum(max_abs_inv, np.abs(inv), out=max_abs_inv)

    terminal = values[:, -1]
    total_pnl = cash + inv * terminal
    # Inventory/diffusion P&L is the residual, which makes the split an exact
    # identity; `check_identity` then verifies it.
    inventory_pnl = total_pnl - spread_pnl - adverse_pnl

    result = BatchResult(
        total_pnl=total_pnl,
        final_inventory=inv.copy(),
        max_abs_inventory=max_abs_inv.copy(),
        n_informed_fills=n_informed.copy(),
        spread=spread_pnl,
        adverse_selection=adverse_pnl,
        inventory=inventory_pnl,
    )
    result.check_identity()
    return result
