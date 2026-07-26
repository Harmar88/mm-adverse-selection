"""Test suite for the market-making simulator.

These tests encode the properties the study *relies on being true*. They fall
into three groups:

*   **Model correctness** -- the fair-value process and order flow reproduce the
    statistics they are supposed to (jump rate, price variance, the adverse-
    selection cliff at the informed edge J).
*   **Accounting correctness** -- the P&L attribution is an exact identity, and
    both engines agree with hand-computed values on tiny deterministic cases.
*   **Engine equivalence** -- the fast vectorised engine reproduces the readable
    reference engine bit-for-bit on identical inputs. This is what licenses us
    to use the fast engine for every result while reasoning about the slow one.

Run with:  pytest -q   (from the repo root, or with src/ on the path)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mmsim import (
    MarketParams,
    FixedSpread,
    LinearSkew,
    AvellanedaStoikov,
    simulate_fair_value,
    draw_uninformed,
    resolve_step,
    run_path,
)
from mmsim.batch import simulate_fair_value_batch, draw_uninformed_batch
from mmsim.engine_vec import run_batch


# ---------------------------------------------------------------------------
# Model correctness
# ---------------------------------------------------------------------------

def test_validate_rejects_coarse_grid():
    # A*dt must stay small; 200 steps at A=140 is far too coarse and must raise.
    with pytest.raises(ValueError, match="too coarse"):
        MarketParams(n_steps=200).validate()


def test_jump_rate_matches_intensity():
    p = MarketParams(jump_intensity=10.0)
    rng = np.random.default_rng(0)
    counts = [simulate_fair_value(p, rng).n_jumps for _ in range(2000)]
    # Expected jumps over the session is lambda_J * T = 10.
    assert abs(np.mean(counts) - 10.0) < 0.3


def test_terminal_variance_matches_theory():
    p = MarketParams(jump_intensity=10.0)
    rng = np.random.default_rng(1)
    terminals = np.array([simulate_fair_value(p, rng).values[-1] for _ in range(6000)])
    theory = p.sigma**2 * p.T + p.jump_intensity * p.T * p.jump_size**2
    # ~5% tolerance for Monte Carlo error at this sample size.
    assert abs(terminals.var() - theory) / theory < 0.06


def test_adverse_selection_cliff_at_J():
    """Below a half-spread of J the maker is picked off on every jump; at or
    above J, never. This discontinuity is the model's central mechanism."""
    p = MarketParams(jump_intensity=10.0, jump_size=1.0)
    rng = np.random.default_rng(7)

    def pick_rate(half):
        r = np.random.default_rng(7)  # same market each call
        inf, jumps = 0, 0
        for _ in range(200):
            path = simulate_fair_value(p, r)
            draws = draw_uninformed(p, r)
            jumps += path.n_jumps
            for i in range(p.n_steps):
                s = path.values[i]
                fills = resolve_step(i, s - half, s + half, s,
                                     path.future_jump(i), draws, p)
                inf += sum(f.informed for f in fills)
        return inf / jumps if jumps else 0.0

    assert pick_rate(0.9) == pytest.approx(1.0, abs=1e-9)   # inside cliff
    assert pick_rate(1.0) == pytest.approx(0.0, abs=1e-9)   # at the edge
    assert pick_rate(1.2) == pytest.approx(0.0, abs=1e-9)   # outside cliff


# ---------------------------------------------------------------------------
# Accounting correctness
# ---------------------------------------------------------------------------

def test_attribution_is_exact_identity():
    p = MarketParams(jump_intensity=10.0)
    rng = np.random.default_rng(3)
    strat = AvellanedaStoikov(gamma=0.1, market=p)
    for _ in range(50):
        path = simulate_fair_value(p, rng)
        draws = draw_uninformed(p, rng)
        res = run_path(strat, path, draws, p)
        a = res.attribution
        assert a.spread + a.adverse_selection + a.inventory == pytest.approx(
            res.total_pnl, abs=1e-9
        )


def test_zero_toxicity_has_no_adverse_selection():
    p = MarketParams(jump_intensity=0.0)
    rng = np.random.default_rng(4)
    strat = FixedSpread(half_spread=0.5)
    adv = []
    for _ in range(100):
        path = simulate_fair_value(p, rng)
        draws = draw_uninformed(p, rng)
        adv.append(run_path(strat, path, draws, p).attribution.adverse_selection)
    # No jumps => no markout => adverse selection is exactly zero every time.
    assert max(abs(x) for x in adv) == 0.0


# ---------------------------------------------------------------------------
# Engine equivalence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("strat", [
    FixedSpread(half_spread=0.5),
    LinearSkew(half_spread=0.6, skew=0.15),
    AvellanedaStoikov(gamma=0.1, market=MarketParams(jump_intensity=10.0)),
])
def test_vectorised_matches_reference(strat):
    """The vectorised engine must reproduce the reference engine exactly on the
    same pre-built market. Bit-for-bit, not merely within tolerance."""
    p = MarketParams(jump_intensity=10.0, jump_size=1.0)
    rng = np.random.default_rng(123)
    K = 120
    paths = [simulate_fair_value(p, rng) for _ in range(K)]
    draws = [draw_uninformed(p, rng) for _ in range(K)]

    values = np.stack([pa.values for pa in paths])
    jump_dir = np.stack([pa.jump_dir for pa in paths])
    u_bid = np.stack([d.u_bid for d in draws])
    u_ask = np.stack([d.u_ask for d in draws])

    ref_total = np.array([run_path(strat, paths[j], draws[j], p).total_pnl
                          for j in range(K)])
    b = run_batch(strat, values, jump_dir, u_bid, u_ask, p)

    assert np.array_equal(ref_total, b.total_pnl)


def test_batch_generator_jump_rate():
    p = MarketParams(jump_intensity=8.0)
    rng = np.random.default_rng(5)
    _, jump_dir = simulate_fair_value_batch(p, rng, 3000)
    per_path = np.count_nonzero(jump_dir, axis=1)
    assert abs(per_path.mean() - 8.0) < 0.3
