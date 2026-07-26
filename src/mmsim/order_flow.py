"""Who trades against the market maker, and when.

Two counterparty types, with deliberately different behaviour. The asymmetry
between them *is* the research question, so it is worth stating precisely.

Uninformed flow -- elastic to spread
------------------------------------
Arrives on each side as a Poisson process with intensity

    lambda(delta) = A * exp(-k * delta)

where `delta >= 0` is the distance of the quote from the current fair value.
Direction is independent of everything else. These traders have a reason to
trade that has nothing to do with the asset's value (hedging, liquidity,
rebalancing), so they will pay *some* spread -- but exponentially fewer of
them show up as you widen. This is the standard Avellaneda-Stoikov intensity
and it is where the market maker's revenue comes from.

The response to widening is **smooth**: a marginal widening loses a marginal
amount of volume.

Informed flow -- elastic to edge
--------------------------------
Arrives only when an informational jump is about to occur, and trades only if
doing so is profitable against the quote on screen:

*   Jump up (`+J`):  lifts the ask  iff  `ask  < S + J`
*   Jump down (`-J`): hits the bid   iff  `bid  > S - J`

They are indifferent to the spread as such. What they care about is whether
their edge `J` exceeds the market maker's half-spread. The response to
widening is therefore **a cliff, not a curve**: as long as your half-spread is
below `J` you get picked off on every single jump, and the instant it exceeds
`J` you are picked off never.

Why this matters
----------------
The market maker faces two opposing forces with different shapes. Widening
sacrifices uninformed revenue exponentially but eliminates informed losses
discontinuously. That mismatch is what creates a non-trivial optimal spread,
and what makes the optimum move as toxicity `lambda_J` rises. A model where
both flows responded the same way would have nothing interesting to say.

Note on the informed trader's information set
---------------------------------------------
They see the *jump* component of the coming increment, not the diffusion. This
is a modelling choice and a defensible one: real informed traders have an
edge about discrete events (news, a large parent order, a stale quote after a
move elsewhere), not about Brownian noise. Giving them the diffusion too would
make them omniscient and the market maker's problem trivially unprofitable.

All orders are unit size. Size is a pure scale factor here -- it multiplies
every P&L component identically -- so carrying it around would add parameters
without adding insight.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .params import MarketParams


#: Market maker buys (their bid was hit). Inventory increases.
SIDE_BUY = 1
#: Market maker sells (their ask was lifted). Inventory decreases.
SIDE_SELL = -1


@dataclass(frozen=True)
class Fill:
    """A single execution, recorded from the market maker's perspective.

    Attributes
    ----------
    step:
        Index of the time step during which the fill occurred.
    side:
        `SIDE_BUY` (+1) if the market maker bought, `SIDE_SELL` (-1) if sold.
        Signed this way so inventory updates are just `inventory += side` and
        P&L is `cash -= side * price`.
    price:
        Execution price -- the market maker's own quote. They are the passive
        side and always trade at their posted price.
    fair_value:
        Fair value at the moment of the fill, i.e. `values[step]`. Stored so
        that spread capture can be computed later without re-deriving it.
    informed:
        Whether the counterparty was informed. **This is not information the
        market maker has** -- it is recorded for our post-hoc attribution only.
        A real desk cannot label a counterparty at fill time; it infers
        toxicity statistically from markouts. We give ourselves ground truth
        precisely so we can check that markout-based attribution, which is what
        a desk actually uses, recovers the right answer.
    """

    step: int
    side: int
    price: float
    fair_value: float
    informed: bool


@dataclass(frozen=True)
class UninformedDraws:
    """Pre-drawn uniforms governing uninformed arrivals.

    Why pre-draw? Because the uninformed fill *probability* depends on the
    strategy's chosen quote distance, we cannot pre-compute the fill events
    themselves. But we can fix the underlying uniforms and let each strategy
    compare them against its own threshold.

    This is the **common random numbers** technique. Its effect is that a
    strategy quoting slightly tighter gets a superset of the fills that a
    wider strategy gets, on the same path, driven by the same draws. Strategy
    comparisons then differ because of the strategies rather than because one
    of them drew a luckier sequence of customers. It cuts the variance of the
    *difference* in P&L by an order of magnitude and is the difference between
    needing 1,000 simulations and needing 100,000.

    Attributes
    ----------
    u_bid, u_ask:
        Shape `(n_steps,)`, i.i.d. uniform on [0, 1). Independent across sides
        so that a step can produce a fill on both.
    """

    u_bid: np.ndarray
    u_ask: np.ndarray


def draw_uninformed(params: MarketParams, rng: np.random.Generator) -> UninformedDraws:
    """Draw the uniforms that will drive uninformed arrivals on one path."""
    return UninformedDraws(
        u_bid=rng.random(params.n_steps),
        u_ask=rng.random(params.n_steps),
    )


def uninformed_fill_prob(delta: float, params: MarketParams) -> float:
    """Probability of at least one uninformed fill on one side in one step.

    A Poisson process of rate `lambda(delta)` produces no event over `dt` with
    probability `exp(-lambda*dt)`, so at least one arrives with probability
    `1 - exp(-lambda*dt)`. We treat that as exactly one fill, which is why
    `MarketParams.validate` keeps `A*dt` small -- otherwise we would be
    discarding genuine multiple arrivals and understating volume.

    A quote at or through the fair value (`delta <= 0`) is capped at intensity
    `A`. Without the clamp, `exp(-k*delta)` explodes for negative delta and a
    strategy could manufacture unlimited volume by crossing its own mid, which
    is an artefact of the functional form rather than a real opportunity.
    """
    effective_delta = max(delta, 0.0)
    intensity = params.A * np.exp(-params.k * effective_delta)
    return float(1.0 - np.exp(-intensity * params.dt))


def resolve_step(
    step: int,
    bid: float,
    ask: float,
    fair_value: float,
    future_jump: float,
    draws: UninformedDraws,
    params: MarketParams,
) -> List[Fill]:
    """Determine every fill the market maker receives during one step.

    Ordering is deliberate and matches the timing convention documented in
    `fair_value`: the informed trader is resolved *first*, because being fast
    is what being informed means. In this model the ordering happens not to
    change the outcome -- quotes are not consumed by size and both counterparty
    types trade against the same posted prices -- but it would matter the
    moment quote depth were finite, so the code commits to the realistic order
    now rather than encoding an accident.

    Parameters
    ----------
    bid, ask:
        The market maker's posted quotes for this step, in absolute price.
    fair_value:
        `values[step]`, the fair value these quotes were set around.
    future_jump:
        Signed jump arriving at the end of this step; `0.0` if none. The
        informed trader sees this; the market maker does not.

    Returns
    -------
    A list of fills, possibly empty, possibly containing both an informed and
    an uninformed fill on the same side.
    """
    fills: List[Fill] = []

    # --- Informed trader -------------------------------------------------
    # Arrives only when there is something to know. Trades only on a strict
    # inequality: at exactly break-even they are indifferent, and excluding
    # that knife-edge keeps the "half-spread == J makes you immune" boundary
    # exact rather than measure-zero-ambiguous.
    if future_jump > 0.0:
        # Price about to rise: the informed trader wants to be long, so they
        # lift the ask -- but only if the ask is stale relative to the value
        # they know is coming.
        if ask < fair_value + future_jump:
            fills.append(
                Fill(
                    step=step,
                    side=SIDE_SELL,
                    price=ask,
                    fair_value=fair_value,
                    informed=True,
                )
            )
    elif future_jump < 0.0:
        # Price about to fall: they want to be short, so they hit the bid.
        if bid > fair_value + future_jump:
            fills.append(
                Fill(
                    step=step,
                    side=SIDE_BUY,
                    price=bid,
                    fair_value=fair_value,
                    informed=True,
                )
            )

    # --- Uninformed traders ----------------------------------------------
    # Distances are measured from the fair value, and each side is resolved
    # against its own pre-drawn uniform.
    delta_bid = fair_value - bid
    delta_ask = ask - fair_value

    if draws.u_bid[step] < uninformed_fill_prob(delta_bid, params):
        fills.append(
            Fill(
                step=step,
                side=SIDE_BUY,
                price=bid,
                fair_value=fair_value,
                informed=False,
            )
        )

    if draws.u_ask[step] < uninformed_fill_prob(delta_ask, params):
        fills.append(
            Fill(
                step=step,
                side=SIDE_SELL,
                price=ask,
                fair_value=fair_value,
                informed=False,
            )
        )

    return fills
