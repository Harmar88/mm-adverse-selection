"""Batch generation of many market paths at once, as dense arrays.

The reference generators in `fair_value` and `order_flow` produce one path at a
time as tidy objects -- ideal for reading and for the reference engine, but too
slow to draw the tens of thousands of paths the toxicity sweep needs.

These functions draw an entire batch in one vectorised call. The mathematics is
identical to the per-path versions; only the shape changes, from `(n_steps,)`
to `(n_paths, n_steps)`. Each *row* is one independent path and is
distributionally identical to what `simulate_fair_value` would have produced.

Why this is safe to run alongside the reference implementation
--------------------------------------------------------------
Because the per-element formulas are the same, the batch output is validated in
two ways downstream:

*   `tests`/validation feed *identical pre-built arrays* to both the reference
    engine and the vectorised engine and require the P&L to agree to floating
    point. That checks the *engine*, holding the market fixed.
*   Separately, the batch *generator* is checked distributionally (realised
    jump rate, terminal variance) exactly as the single-path generator was.

So "fast" never means "trust me": the fast path is always pinned to the slow,
readable one.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .params import MarketParams


def simulate_fair_value_batch(
    params: MarketParams,
    rng: np.random.Generator,
    n_paths: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Draw `n_paths` fair-value paths at once.

    Returns
    -------
    values:
        Shape `(n_paths, n_steps + 1)`. Row `p` is one fair-value trajectory;
        `values[p, i]` is the fair value path `p` quotes around during step `i`.
    jump_dir:
        Shape `(n_paths, n_steps)`, entries in `{-1, 0, +1}`. `jump_dir[p, i]`
        is the sign of the informational jump at the end of step `i` on path
        `p`; `0` means no jump and hence no informed trader.

    Notes
    -----
    Same Bernoulli-thinning construction as the single-path generator: over a
    step of length `dt`, a jump occurs with probability `1 - exp(-lambda_J*dt)`,
    and `validate()` keeps that probability small so modelling at most one jump
    per step is faithful.
    """
    params.validate()
    n = params.n_steps
    dt = params.dt

    diffusion = rng.normal(
        loc=0.0, scale=params.sigma * np.sqrt(dt), size=(n_paths, n)
    )

    jump_prob = 1.0 - np.exp(-params.jump_intensity * dt)
    occurs = rng.random((n_paths, n)) < jump_prob
    signs = rng.choice(np.array([-1, 1]), size=(n_paths, n))
    jump_dir = np.where(occurs, signs, 0).astype(np.int8)

    increments = diffusion + params.jump_size * jump_dir
    values = np.empty((n_paths, n + 1))
    values[:, 0] = params.s0
    # cumsum along the time axis builds each row's trajectory independently.
    values[:, 1:] = params.s0 + np.cumsum(increments, axis=1)

    return values, jump_dir


def draw_uninformed_batch(
    params: MarketParams,
    rng: np.random.Generator,
    n_paths: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Draw the uninformed-arrival uniforms for `n_paths` paths.

    Returns two `(n_paths, n_steps)` arrays of i.i.d. uniforms, one per side.
    As in the single-path version these are the *common random numbers*: every
    strategy compared on this batch is handed the same uniforms, so a strategy
    quoting tighter receives a superset of another's uninformed fills and the
    P&L comparison is a controlled experiment rather than a race between luckier
    draws.
    """
    n = params.n_steps
    return rng.random((n_paths, n)), rng.random((n_paths, n))
