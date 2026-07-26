"""Run many strategies over many shared paths and aggregate the results.

The one idea that matters here is **common random numbers across strategies**.
For each simulation `i` we draw exactly one fair-value path and one set of
uninformed uniforms, and we run *every* strategy against that same pair. So on
simulation `i`, all strategies see the identical sequence of price moves,
jumps, and customer-arrival draws. The only thing that differs is where each
strategy chose to quote.

The payoff is variance reduction on the *comparison*. We do not really care
about each strategy's absolute P&L to three decimals; we care which strategy is
better and by how much. Because the strategies share the noise, that
difference is estimated far more precisely than either level -- the shared
market movements cancel when you subtract. In practice it turns a comparison
that would need ~100k paths into one that is clean at a few thousand.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from .engine import RunResult, run_path
from .fair_value import simulate_fair_value
from .order_flow import draw_uninformed
from .params import MarketParams
from .strategy import Strategy


@dataclass
class StrategySummary:
    """Monte Carlo summary statistics for one strategy.

    Attributes
    ----------
    name:
        Strategy identifier.
    mean_pnl, std_pnl:
        Sample mean and standard deviation of total P&L across paths. The mean
        is the expected profit; the std is the run-to-run risk. A market maker
        cares about both -- a high mean with a huge std can still blow up.
    sharpe:
        `mean_pnl / std_pnl`. A scale-free way to rank strategies that trade
        off profit against variability. Not annualised -- it is per session,
        which is all the comparison needs.
    mean_final_inventory, std_final_inventory:
        Terminal inventory distribution. A well-behaved market maker ends near
        flat; a large std here is a warning that the strategy is dumping
        unhedged risk into the mark-to-market.
    mean_informed_fills:
        Average number of times the strategy was picked off per session. The
        direct, physical measure of how much adverse selection it absorbed.
    mean_spread, mean_adverse, mean_inventory:
        The three P&L attribution components, averaged. These are the numbers
        that turn "strategy A beat strategy B" into "...because it gave up X of
        spread revenue to avoid Y of adverse selection".
    """

    name: str
    mean_pnl: float
    std_pnl: float
    sharpe: float
    mean_final_inventory: float
    std_final_inventory: float
    mean_informed_fills: float
    mean_spread: float
    mean_adverse: float
    mean_inventory: float


def _summarise(name: str, results: Sequence[RunResult]) -> StrategySummary:
    pnl = np.array([r.total_pnl for r in results])
    final_inv = np.array([r.final_inventory for r in results])
    informed = np.array([r.n_informed_fills for r in results])
    spread = np.array([r.attribution.spread for r in results])
    adverse = np.array([r.attribution.adverse_selection for r in results])
    inv = np.array([r.attribution.inventory for r in results])

    std = float(pnl.std(ddof=1))
    mean = float(pnl.mean())
    return StrategySummary(
        name=name,
        mean_pnl=mean,
        std_pnl=std,
        sharpe=mean / std if std > 0 else float("nan"),
        mean_final_inventory=float(final_inv.mean()),
        std_final_inventory=float(final_inv.std(ddof=1)),
        mean_informed_fills=float(informed.mean()),
        mean_spread=float(spread.mean()),
        mean_adverse=float(adverse.mean()),
        mean_inventory=float(inv.mean()),
    )


def run_experiment(
    strategies: Sequence[Strategy],
    params: MarketParams,
    n_paths: int,
    seed: int = 0,
) -> Dict[str, StrategySummary]:
    """Run every strategy over `n_paths` shared paths; return per-strategy summaries.

    Parameters
    ----------
    strategies:
        The strategies to compare. All of them see the same markets.
    params:
        The market environment, shared by all strategies and all paths.
    n_paths:
        Number of Monte Carlo paths.
    seed:
        Master seed. A single generator produces, in a fixed order, every
        path and every uninformed-draw set, so the whole experiment is
        reproducible from this one integer.

    Returns
    -------
    Mapping from strategy name to its `StrategySummary`.
    """
    params.validate()
    rng = np.random.default_rng(seed)

    results: Dict[str, List[RunResult]] = {s.name: [] for s in strategies}

    for _ in range(n_paths):
        # One market, drawn once, reused by every strategy this iteration.
        path = simulate_fair_value(params, rng)
        draws = draw_uninformed(params, rng)
        for strat in strategies:
            results[strat.name].append(run_path(strat, path, draws, params))

    return {name: _summarise(name, runs) for name, runs in results.items()}
