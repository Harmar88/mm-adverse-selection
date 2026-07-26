"""Market-making under adverse selection: a simulation study.

Research question
-----------------
As the proportion of informed order flow rises, how should a market maker
widen and skew their quotes -- and at what point does market making stop being
profitable at all?
"""

from .fair_value import FairValuePath, simulate_fair_value
from .order_flow import (
    SIDE_BUY,
    SIDE_SELL,
    Fill,
    UninformedDraws,
    draw_uninformed,
    resolve_step,
    uninformed_fill_prob,
)
from .engine import PnLAttribution, RunResult, run_path
from .monte_carlo import StrategySummary, run_experiment
from .params import MarketParams
from .strategy import (
    AvellanedaStoikov,
    FixedSpread,
    LinearSkew,
    Strategy,
)

__all__ = [
    "MarketParams",
    "FairValuePath",
    "simulate_fair_value",
    "Fill",
    "UninformedDraws",
    "draw_uninformed",
    "resolve_step",
    "uninformed_fill_prob",
    "SIDE_BUY",
    "SIDE_SELL",
    "Strategy",
    "FixedSpread",
    "LinearSkew",
    "AvellanedaStoikov",
    "PnLAttribution",
    "RunResult",
    "run_path",
    "StrategySummary",
    "run_experiment",
]
