"""Parameter containers for the market-making simulation.

Everything that defines *the world* lives in `MarketParams`; everything that
defines *the market maker's choices* lives in the strategy classes. Keeping
that boundary clean matters: a sweep over market conditions must never
accidentally change the strategy, and vice versa.

Defaults are taken from Avellaneda & Stoikov (2008), "High-frequency trading
in a limit order book", Table 1. Using their numbers means our zero-toxicity
case can be checked against a published result rather than against our own
intuition.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MarketParams:
    """The environment the market maker trades in.

    Attributes
    ----------
    s0:
        Initial fair value. Purely a level; nothing in the model depends on it
        because the price process is arithmetic (additive), not geometric.
    sigma:
        Diffusive volatility of the fair value, in *price units per sqrt(time)*.
        This is the unpredictable component. It creates inventory risk but not
        adverse selection: nobody can forecast it, so holding inventory through
        it is a fair gamble.
    jump_size:
        `J`, the size of an informational jump. This is the *edge available to
        an informed trader*, and therefore the natural scale against which the
        market maker's half-spread must be compared. A half-spread of exactly J
        makes the market maker immune to informed flow.
    jump_intensity:
        `lambda_J`, expected number of informational jumps per unit time. This
        is our toxicity dial. Setting it to 0.0 recovers the classic
        Avellaneda-Stoikov world with no adverse selection.
    A:
        Base arrival intensity of uninformed market orders, per side, per unit
        time, at zero quote distance. The ceiling on how much flow you could
        ever capture.
    k:
        Decay rate of uninformed arrival intensity in quote distance. Large k
        means uninformed traders are very spread-sensitive and walk away as
        soon as you widen. Small k means captive flow you can charge for.
    T:
        Length of the trading session in the same time units as the rates
        above. In Avellaneda-Stoikov this is a genuine horizon: the market
        maker is penalised on inventory held at T, which is what drives them
        to skew quotes harder as T approaches.
    n_steps:
        Number of discrete time steps. The continuous-time model is
        approximated on a grid; `dt = T / n_steps`. This must be small enough
        that the per-step fill probability stays well below 1 (see `dt_ok`).
    """

    s0: float = 100.0
    sigma: float = 2.0
    jump_size: float = 1.0
    jump_intensity: float = 10.0
    A: float = 140.0
    k: float = 1.5
    T: float = 1.0
    # 2000 steps keeps A*dt = 0.035 at the Avellaneda-Stoikov base intensity
    # A=140, comfortably inside the "at most one arrival per step" regime that
    # `validate` enforces. The classic AS default of 200 steps is far too
    # coarse for A this large and is rejected on purpose.
    n_steps: int = 2000

    @property
    def dt(self) -> float:
        """Length of one time step."""
        return self.T / self.n_steps

    @property
    def max_fill_prob(self) -> float:
        """Per-step uninformed fill probability at zero quote distance.

        This is the worst case (`delta = 0`, intensity `A`). We model arrivals
        with a Poisson thinning argument, so we need `A * dt` to be small for
        the discretisation to be faithful -- otherwise we are silently capping
        multiple arrivals per step at one.
        """
        return self.A * self.dt

    def validate(self) -> None:
        """Fail loudly on parameter choices that break the discretisation.

        Silent discretisation error is the most common way a simulation study
        produces a confident, wrong number. We would rather crash.
        """
        if self.sigma < 0:
            raise ValueError(f"sigma must be non-negative, got {self.sigma}")
        if self.jump_size < 0:
            raise ValueError(f"jump_size must be non-negative, got {self.jump_size}")
        if self.jump_intensity < 0:
            raise ValueError(
                f"jump_intensity must be non-negative, got {self.jump_intensity}"
            )
        if self.A <= 0:
            raise ValueError(f"A must be positive, got {self.A}")
        if self.k <= 0:
            raise ValueError(f"k must be positive, got {self.k}")
        if self.T <= 0:
            raise ValueError(f"T must be positive, got {self.T}")
        if self.n_steps <= 0:
            raise ValueError(f"n_steps must be positive, got {self.n_steps}")
        if self.max_fill_prob > 0.1:
            raise ValueError(
                f"Time step too coarse: A * dt = {self.max_fill_prob:.3f} exceeds 0.1. "
                f"At most one uninformed fill per side per step is modelled, so a "
                f"large A*dt silently truncates arrivals and understates volume. "
                f"Increase n_steps above {int(self.A * self.T / 0.1)}."
            )
        jump_prob = self.jump_intensity * self.dt
        if jump_prob > 0.1:
            raise ValueError(
                f"Time step too coarse: lambda_J * dt = {jump_prob:.3f} exceeds 0.1. "
                f"At most one jump per step is modelled. "
                f"Increase n_steps above {int(self.jump_intensity * self.T / 0.1)}."
            )
