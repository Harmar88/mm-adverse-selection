"""The fair-value process: what the asset is actually worth, moment to moment.

Model
-----
    dS_t = sigma * dW_t  +  J * dN_t

Two components, and the distinction between them is the point of the whole
project:

*   `sigma * dW_t` is **noise**. Nobody can predict it. It moves the market
    maker's inventory around and therefore creates *inventory risk*, but it is
    a fair gamble -- the market maker is not being exploited by it.

*   `J * dN_t` is **information**. Jumps of fixed magnitude `J` and random sign
    arrive as a Poisson process with rate `lambda_J`. Informed traders observe
    the jump an instant before it happens; the market maker does not. This is
    the sole source of *adverse selection* in the model.

Keeping these two separate is what lets us later decompose P&L into inventory
risk and adverse selection and get an answer that actually means something.
If volatility and information were the same object we could not attribute
losses to either.

Timing convention within one step `i`
-------------------------------------
This is the fiddly part, and getting it wrong invalidates the results, so it
is stated explicitly and enforced by the engine:

1.  The market maker observes `values[i]` and posts a bid and an ask.
2.  If `jump_dir[i] != 0`, an informed trader arrives. They know the jump
    component of this step's increment and trade against the quotes from (1)
    if and only if it is profitable.
3.  Uninformed traders may arrive and trade against those same quotes.
4.  The price updates: `values[i+1] = values[i] + diffusion[i] + J*jump_dir[i]`.

So every trade during step `i` executes at a price quoted around `values[i]`,
and the informed trader's entire edge is advance knowledge of the jump term in
step 4. The market maker's *only* defence is quote width.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import MarketParams


@dataclass(frozen=True)
class FairValuePath:
    """One realised trajectory of the fair value, with its jumps labelled.

    Pre-generating the entire path (rather than drawing randomness inside the
    simulation loop) buys us three things:

    *   **Reproducibility.** The path depends only on the seed, not on how many
        random draws a particular strategy happened to consume. This is what
        makes the strategy comparison a genuine controlled experiment: every
        strategy faces the *identical* market, so differences in P&L are
        attributable to the strategy and not to luck.
    *   **Speed.** All the RNG work is vectorised; the per-step loop is pure
        arithmetic.
    *   **A well-defined informed trader.** "Knowing the future jump" is
        trivial to express when the jumps already exist.

    Attributes
    ----------
    times:
        Shape `(n_steps + 1,)`. Grid points from 0 to T.
    values:
        Shape `(n_steps + 1,)`. `values[i]` is the fair value the market maker
        quotes around during step `i`. `values[-1]` is the terminal value used
        to mark remaining inventory.
    jump_dir:
        Shape `(n_steps,)`, entries in `{-1, 0, +1}`. `jump_dir[i]` is the sign
        of the informational jump occurring at the *end* of step `i`; `0` means
        no jump and hence no informed trader during that step.
    jump_size:
        The magnitude `J`. Carried alongside so consumers do not need the
        params object to reconstruct the informed trader's edge.
    """

    times: np.ndarray
    values: np.ndarray
    jump_dir: np.ndarray
    jump_size: float

    @property
    def n_steps(self) -> int:
        return len(self.times) - 1

    @property
    def n_jumps(self) -> int:
        """How many informational events actually occurred on this path."""
        return int(np.count_nonzero(self.jump_dir))

    def future_jump(self, step: int) -> float:
        """Signed jump the informed trader sees coming during `step`.

        Returns 0.0 when no jump occurs, in which case no informed trader
        arrives at all.
        """
        return self.jump_size * float(self.jump_dir[step])


def simulate_fair_value(
    params: MarketParams,
    rng: np.random.Generator,
) -> FairValuePath:
    """Draw one fair-value path.

    Parameters
    ----------
    params:
        Market environment. Validated here so that a bad discretisation is
        caught before any results are produced rather than after.
    rng:
        NumPy generator. Passed in rather than seeded internally so the caller
        controls the experimental design -- in particular so that the same
        seed can be replayed across strategies.

    Notes
    -----
    Jumps are drawn by *Bernoulli thinning*: over a step of length `dt`, a
    Poisson process of rate `lambda_J` produces at least one event with
    probability `1 - exp(-lambda_J*dt)`. We model at most one jump per step,
    which is why `validate()` insists `lambda_J * dt` stays small -- there the
    probability of two or more events in a step is `O((lambda_J*dt)^2)` and
    genuinely negligible.

    Using `1 - exp(-lambda*dt)` rather than the cruder `lambda*dt` costs
    nothing and keeps the realised jump rate unbiased even at the coarse end
    of the allowed range.
    """
    params.validate()

    n = params.n_steps
    dt = params.dt

    times = np.linspace(0.0, params.T, n + 1)

    # Diffusive increments: N(0, sigma^2 * dt) each. Arithmetic, not geometric
    # -- the price can in principle go negative. That is a real limitation of
    # Avellaneda-Stoikov and we keep it deliberately, because it is what makes
    # the closed-form optimal quotes available. Over a single session with
    # sigma small relative to s0 it is immaterial.
    diffusion = rng.normal(loc=0.0, scale=params.sigma * np.sqrt(dt), size=n)

    # Informational jumps: Bernoulli occurrence, then a fair coin for direction.
    # Direction is independent of the diffusion, so information and noise are
    # genuinely orthogonal and the P&L decomposition is well posed.
    jump_prob = 1.0 - np.exp(-params.jump_intensity * dt)
    occurs = rng.random(n) < jump_prob
    signs = rng.choice(np.array([-1, 1]), size=n)
    jump_dir = np.where(occurs, signs, 0).astype(np.int8)

    increments = diffusion + params.jump_size * jump_dir
    values = np.empty(n + 1)
    values[0] = params.s0
    values[1:] = params.s0 + np.cumsum(increments)

    return FairValuePath(
        times=times,
        values=values,
        jump_dir=jump_dir,
        jump_size=params.jump_size,
    )
