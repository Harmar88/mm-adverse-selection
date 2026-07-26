"""Quoting strategies: how the market maker decides where to post.

Three strategies, in increasing order of sophistication. They are built in this
order on purpose -- each one isolates a single idea, so that when we compare
their P&L we can attribute the difference to that one idea rather than to a
tangle of changes.

1.  `FixedSpread`      -- symmetric, constant half-spread. Ignores inventory
                          entirely. The straw man, and the baseline every other
                          strategy must beat to justify its extra machinery.

2.  `LinearSkew`       -- same constant width, but the whole quote pair is
                          shifted against inventory by a linear rule. Isolates
                          exactly one idea: *lean your price to shed risk*.

3.  `AvellanedaStoikov`-- the closed-form optimal quotes from the 2008 paper.
                          Both the skew *and* the width now respond to
                          inventory, volatility and time-to-close, and every
                          term falls out of a stochastic-control problem rather
                          than being chosen by hand.

The common thread: a strategy sees only the *fair value*, its own *inventory*,
and the *time*. It never sees the coming jump -- that asymmetry of information
is the market maker's fundamental disadvantage and the reason quote width is
their only defence against adverse selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Tuple

import numpy as np

from .params import MarketParams


class Strategy(Protocol):
    """Anything that can turn (fair value, inventory, time) into a bid and ask.

    Deliberately minimal. A strategy is a pure function of observable state; it
    holds no fill history and does no learning within a path. That keeps the
    comparison clean -- differences in P&L come from the *quoting rule*, not
    from some strategies secretly conditioning on more of the past than others.
    """

    name: str

    def quote(self, fair_value: float, inventory: int, t: float) -> Tuple[float, float]:
        """Return `(bid, ask)` in absolute price for the current state."""
        ...


@dataclass(frozen=True)
class FixedSpread:
    """Post a constant, symmetric half-spread around the fair value.

    bid = S - h,   ask = S + h

    The market maker charges the same edge on both sides regardless of how much
    inventory they are carrying. This is the pedagogical baseline: it will earn
    the raw spread but has no mechanism to control inventory, so a run of
    same-side fills leaves it dangerously long or short with no corrective
    pull. Its terminal-inventory risk is therefore the highest of the three,
    and that cost is exactly what the next two strategies are built to reduce.

    Parameters
    ----------
    half_spread:
        `h`, the distance from fair value to each quote. Comparing this
        directly to the jump size `J` tells you, before running anything,
        whether this strategy is inside or outside the adverse-selection cliff.
    """

    half_spread: float
    name: str = "fixed"

    def quote(self, fair_value: float, inventory: int, t: float) -> Tuple[float, float]:
        return fair_value - self.half_spread, fair_value + self.half_spread


@dataclass(frozen=True)
class LinearSkew:
    """Constant width, but lean the whole quote pair against inventory.

    Define a *reservation price* -- the price at which the market maker is
    indifferent to holding their current inventory:

        r = S - c * q

    then quote symmetrically around it:

        bid = r - h,   ask = r + h

    Read the mechanism off the formula. When the market maker is long (`q>0`),
    `r` sits *below* the fair value, so both the bid and the ask move down. The
    now-lower ask is closer to fair value and gets lifted more often (shedding
    the long); the now-lower bid is further from fair value and gets hit less
    often (slowing further accumulation). Inventory is mean-reverted back
    toward zero by price alone, without ever refusing to quote.

    This isolates the single idea of *skew*. The width `h` is still a constant
    the modeller picks, so any improvement over `FixedSpread` is attributable
    purely to leaning, not to any change in how much edge is charged.

    Parameters
    ----------
    half_spread:
        `h`, as in `FixedSpread`.
    skew:
        `c >= 0`, price shift per unit of inventory. `c = 0` collapses exactly
        back to `FixedSpread`, which is a useful internal check. Larger `c`
        controls inventory more aggressively at the cost of conceding edge
        (you systematically quote away from fair value), so there is a genuine
        trade-off to tune rather than a free lunch.
    """

    half_spread: float
    skew: float
    name: str = "linear_skew"

    def quote(self, fair_value: float, inventory: int, t: float) -> Tuple[float, float]:
        reservation = fair_value - self.skew * inventory
        return reservation - self.half_spread, reservation + self.half_spread


@dataclass(frozen=True)
class AvellanedaStoikov:
    """Closed-form optimal quotes from Avellaneda & Stoikov (2008).

    The market maker maximises the expected exponential utility of terminal
    wealth. Solving the resulting Hamilton-Jacobi-Bellman equation (in the
    paper's small-inventory approximation) gives two pieces.

    Reservation price -- where they are indifferent to their inventory:

        r(S, q, t) = S - q * gamma * sigma^2 * (T - t)

    This is `LinearSkew`'s reservation price, but now the skew coefficient is
    *derived* rather than guessed: `c = gamma * sigma^2 * (T - t)`. Read off the
    three forces it encodes:

      * `gamma`  -- more risk-averse market makers lean harder;
      * `sigma^2`-- inventory is more dangerous when the asset is more volatile,
                    so they lean harder;
      * `(T - t)`-- the danger is proportional to how long they must still hold
                    the position, so the lean *fades to zero as t -> T*. Near
                    the close there is no time left for inventory to hurt them,
                    so they stop distorting their price to shed it. `FixedSpread`
                    and a constant `LinearSkew` both miss this time dependence.

    Optimal total spread -- how wide to quote:

        delta_ask + delta_bid = gamma * sigma^2 * (T - t)
                                + (2 / gamma) * ln(1 + gamma / k)

    The first term is an inventory-risk premium that shrinks toward the close;
    the second is a pure microstructure term set by how spread-sensitive the
    (uninformed) flow is via `k`. Crucially, in the original model this width
    knows *nothing* about jumps -- there are none. That is precisely why we
    expect it to be systematically too tight once we switch adverse selection
    on, and watching it get picked off is one of the study's results.

    The quotes are then symmetric around the reservation price:

        bid = r - spread/2,   ask = r + spread/2

    Parameters
    ----------
    gamma:
        Risk-aversion coefficient of the exponential utility. Sets how strongly
        the market maker trades edge for inventory control.
    market:
        The `MarketParams`. The strategy legitimately reads `sigma`, `k` and
        `T` from it -- these are properties of the world the market maker is
        assumed to know. It never reads `jump_size` or `jump_intensity`: the
        market maker cannot see the toxicity, which is the whole point.
    """

    gamma: float
    market: MarketParams
    name: str = "avellaneda_stoikov"

    def _reservation(self, fair_value: float, inventory: int, t: float) -> float:
        time_left = self.market.T - t
        return fair_value - inventory * self.gamma * self.market.sigma**2 * time_left

    def _total_spread(self, t: float) -> float:
        time_left = self.market.T - t
        inventory_term = self.gamma * self.market.sigma**2 * time_left
        micro_term = (2.0 / self.gamma) * np.log(1.0 + self.gamma / self.market.k)
        return inventory_term + micro_term

    def quote(self, fair_value: float, inventory: int, t: float) -> Tuple[float, float]:
        r = self._reservation(fair_value, inventory, t)
        half = 0.5 * self._total_spread(t)
        return r - half, r + half
