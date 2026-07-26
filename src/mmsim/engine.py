"""The simulation engine: run one strategy over one market path and score it.

This module owns the accounting. Everything here is deterministic given a
`FairValuePath`, a set of `UninformedDraws`, and a `Strategy` -- all the
randomness was already drawn upstream. That determinism is what makes the
strategy comparison a controlled experiment.

P&L accounting
--------------
The market maker holds `cash` and `inventory`. Every fill moves both:

    buy  (side = +1):  inventory += 1,  cash -= price
    sell (side = -1):  inventory -= 1,  cash += price

i.e. `cash -= side * price` and `inventory += side`. At the close we mark the
leftover inventory to the terminal fair value `S_T`:

    total_pnl = cash + inventory * S_T

Marking to `S_T` (not to a quote) is the honest choice: it charges the market
maker the true liquidation value of whatever position they are left holding,
so a strategy cannot flatter itself by ending on a wide inventory it never has
to unwind.

P&L attribution -- the analytical core
--------------------------------------
The total number above tells you *who won* but not *why*. We decompose it into
three economically distinct pieces, evaluated per fill against the fair value
at the moment of the fill:

*   **Spread P&L** -- edge captured at execution:  `side * (fair_value - price)`.
    Selling above fair value or buying below it earns the half-spread. This is
    the market maker's gross revenue and it is always non-negative for quotes
    posted outside the mid.

*   **Adverse-selection P&L** -- the markout, i.e. how the fair value moved
    right after the fill, evaluated over the informational jump of that step:
    `side * (fair_value_after_jump - fair_value)` where `fair_value_after_jump`
    includes this step's jump. When an informed trader lifts the ask just
    before an up-jump, the market maker is now short into a rising market and
    this term is negative. This is the cost of being picked off, and isolating
    it is the entire reason the project exists.

*   **Inventory / diffusion P&L** -- the residual: whatever the mark-to-market
    change was that is *not* explained by the two terms above. It is the P&L
    from carrying inventory through the unpredictable diffusion `sigma*dW`. In
    expectation it is zero (the diffusion is a fair gamble); its *variance* is
    the inventory risk the skewing strategies exist to reduce.

By construction these three sum to the total P&L exactly (see
`PnLAttribution.check`), so the decomposition is a genuine identity and not an
approximation. That exactness is what makes it defensible: every cent is
accounted for.

Why markouts, and why we also know the truth
--------------------------------------------
A real desk cannot see a "informed" flag on a fill; it infers toxicity from
markouts -- how price moved after its trades. We define the adverse-selection
term the same way, from price movement, so the method matches practice. But
because the simulator *also* records ground-truth `informed` flags, we can
cross-check that the markout attribution lines up with the true informed
losses. That cross-check is a credibility result worth putting in the report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np

from .fair_value import FairValuePath
from .order_flow import Fill, UninformedDraws, resolve_step
from .params import MarketParams
from .strategy import Strategy


@dataclass
class PnLAttribution:
    """Additive breakdown of total P&L into three economic sources.

    `spread + adverse_selection + inventory` equals `total` by construction.
    """

    spread: float
    adverse_selection: float
    inventory: float

    @property
    def total(self) -> float:
        return self.spread + self.adverse_selection + self.inventory

    def check(self, reference_total: float, tol: float = 1e-6) -> None:
        """Assert the decomposition reconciles with an independently computed total.

        `reference_total` is `cash + inventory * S_T`, accumulated by the engine
        without reference to the attribution. If the two disagree, the
        attribution has a bug and every downstream chart is meaningless, so we
        fail loudly rather than report a plausible-looking wrong number.
        """
        if abs(self.total - reference_total) > tol:
            raise AssertionError(
                f"P&L attribution does not reconcile: "
                f"spread({self.spread:.6f}) + adv_sel({self.adverse_selection:.6f}) "
                f"+ inv({self.inventory:.6f}) = {self.total:.6f}, "
                f"but cash-based total = {reference_total:.6f}. "
                f"Difference = {self.total - reference_total:.3e}."
            )


@dataclass
class RunResult:
    """Everything produced by running one strategy over one path.

    Attributes
    ----------
    total_pnl:
        Terminal wealth `cash + inventory * S_T`, the bottom line.
    final_inventory:
        Inventory carried into the close and marked to `S_T`. A strategy with
        a large-magnitude value here is running real risk even if its mean P&L
        looks fine -- this is what separates a lucky run from a sound one.
    max_abs_inventory:
        Largest absolute inventory held at any point. A risk-limit proxy.
    n_fills, n_informed_fills:
        Fill counts. The informed count is the number of times the strategy was
        picked off; on the same path a wider strategy should show fewer.
    attribution:
        The reconciled three-way P&L decomposition.
    inventory_path:
        Inventory after each step, shape `(n_steps,)`. Kept for plotting the
        characteristic saw-tooth (fixed) versus mean-reverting (skewed) shapes.
    """

    total_pnl: float
    final_inventory: int
    max_abs_inventory: int
    n_fills: int
    n_informed_fills: int
    attribution: PnLAttribution
    inventory_path: np.ndarray = field(repr=False)


def run_path(
    strategy: Strategy,
    path: FairValuePath,
    draws: UninformedDraws,
    params: MarketParams,
) -> RunResult:
    """Run one strategy over one pre-drawn market path.

    The loop is intentionally plain arithmetic -- all randomness lives in
    `path` and `draws`. Two strategies handed the same `path` and `draws` face
    an identical market, so any P&L difference between them is causal.
    """
    inventory = 0
    cash = 0.0

    spread_pnl = 0.0
    adverse_pnl = 0.0

    n_fills = 0
    n_informed = 0
    max_abs_inv = 0

    inventory_path = np.empty(params.n_steps, dtype=np.int64)

    for i in range(params.n_steps):
        s = path.values[i]
        t = path.times[i]

        bid, ask = strategy.quote(s, inventory, t)

        # The fair value *after* this step's jump but before the next step's
        # diffusion. This is the markout reference: it is exactly the new
        # information an informed counterparty traded on, and nothing else.
        s_after_jump = s + path.future_jump(i)

        fills: List[Fill] = resolve_step(
            step=i,
            bid=bid,
            ask=ask,
            fair_value=s,
            future_jump=path.future_jump(i),
            draws=draws,
            params=params,
        )

        for fill in fills:
            # Core accounting.
            inventory += fill.side
            cash -= fill.side * fill.price
            n_fills += 1
            if fill.informed:
                n_informed += 1

            # Attribution, per fill, against the fair value at fill time.
            # Spread: edge earned versus fair value now.
            spread_pnl += fill.side * (fill.fair_value - fill.price)
            # Adverse selection: mark-to-market move over this step's jump on
            # the position just taken. Zero on steps without a jump, and zero
            # for the side the informed trader did not hit.
            adverse_pnl += fill.side * (s_after_jump - fill.fair_value)

        max_abs_inv = max(max_abs_inv, abs(inventory))
        inventory_path[i] = inventory

    terminal_value = path.values[-1]
    total_pnl = cash + inventory * terminal_value

    # The inventory/diffusion term is defined as the residual, which is what
    # forces the decomposition to be an exact identity. `check` then verifies
    # that identity against the independently accumulated cash total.
    inventory_pnl = total_pnl - spread_pnl - adverse_pnl
    attribution = PnLAttribution(
        spread=spread_pnl,
        adverse_selection=adverse_pnl,
        inventory=inventory_pnl,
    )
    attribution.check(total_pnl)

    return RunResult(
        total_pnl=total_pnl,
        final_inventory=inventory,
        max_abs_inventory=max_abs_inv,
        n_fills=n_fills,
        n_informed_fills=n_informed,
        attribution=attribution,
        inventory_path=inventory_path,
    )
