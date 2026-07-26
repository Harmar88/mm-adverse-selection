# Market Making Under Adverse Selection

A simulation study of a single question:

> **As the proportion of informed order flow rises, how should a market maker
> widen and skew their quotes — and at what point does market making stop being
> profitable?**

The market maker earns the spread from uninformed traders but loses to informed
traders who pick off stale quotes just before the price moves. Those two flows
respond to quote width in *opposite shapes* — one smoothly, one as a cliff — and
that mismatch is what determines the optimal spread. This repo builds the
market, three quoting strategies, and an exact P&L attribution, then sweeps
toxicity to locate the optimum and the point of unprofitability.

## The model in one paragraph

Fair value follows `dS = σ dW + J dN`: a diffusion (unpredictable **noise**,
the source of inventory risk) plus jumps (discrete **information**, the source
of adverse selection). Uninformed traders arrive with intensity
`λ(δ) = A e^{-kδ}` in the quote distance `δ` — spread-elastic, decaying
smoothly. Informed traders arrive just before a jump and trade only when their
edge `J` exceeds the maker's half-spread — edge-elastic, a step function. The
maker sees the fair value but never the coming jump; quote width is their only
defence. Defaults are Avellaneda–Stoikov (2008) Table 1, so the zero-toxicity
case is checkable against a published result.

## Layout

```
src/mmsim/
  params.py        Market parameters + a discretisation guard (A·dt, λ_J·dt small)
  fair_value.py    The fair-value path: noise + information, kept orthogonal
  order_flow.py    The two counterparty types; the adverse-selection cliff
  strategy.py      FixedSpread → LinearSkew → AvellanedaStoikov (each isolates one idea)
  engine.py        Reference engine: per-step accounting + exact 3-way P&L attribution
  engine_vec.py    Vectorised engine: all paths at once, ~40× faster, matches engine.py bit-for-bit
  batch.py         Batch path/draw generators for the vectorised engine
  monte_carlo.py   Common-random-numbers experiment runner over the reference engine

experiments/
  run_sweep.py          Computes the toxicity × half-spread sweep; caches to reports/data/
  make_figures.py       Renders figures 1–4 from the cached data
  run_profitability.py  The profitability-frontier experiment (thin-flow regime); renders figure 5

tests/
  test_mmsim.py    Model stats, attribution identity, and reference==vectorised equivalence
```

## Key design decisions (and why)

- **Two engines, one pinned to the other.** The readable per-step engine is the
  source of truth; the vectorised engine exists only for speed and is tested to
  reproduce it *bit-for-bit* on identical inputs. Speed never means "trust me".
- **Common random numbers.** Every strategy and every candidate spread is
  evaluated on the *same* drawn markets, so P&L differences are causal, not
  luck. This cuts the paths needed for a clean comparison by ~100×.
- **Exact P&L attribution.** Total P&L splits into `spread + adverse_selection +
  inventory` as an identity (the inventory term is the residual), asserted on
  every run. Adverse selection is measured by *markout* — how price moved after
  the fill — which is how a real desk infers toxicity; the simulator also keeps
  ground-truth informed flags to cross-check that the markout attribution is
  right.
- **Discretisation is guarded, not assumed.** The time step is validated so that
  `A·dt` and `λ_J·dt` stay small; a too-coarse grid raises rather than silently
  understating volume.

## Running it

```bash
# from the repo root, with the scientific Python stack (numpy, scipy, matplotlib)
python experiments/run_sweep.py          # compute + cache sweep results  (~5 min)
python experiments/make_figures.py       # render figures 1–4 into reports/figures/
python experiments/run_profitability.py  # profitability frontier -> figure 5  (~3 min)
pytest -q                                # run the test suite
```

## Results

See [`reports/report.md`](reports/report.md) for the full write-up and
[`reports/figures/`](reports/figures/) for the figures. Headlines:

1. The optimal quote width climbs *toward* the informed edge `J` as flow gets
   toxic, but rich uninformed flow keeps it just short of `J`.
2. The three strategies earn *similar* expected P&L but carry *wildly different*
   inventory risk (fixed ≈12, Avellaneda–Stoikov ≈3.5, linear skew ≈1.5) — the
   real decision is risk, not return.
3. A maker free to widen past `J` is always weakly profitable; market making
   turns unprofitable only when competition forces quotes *inside* the cliff,
   at a toxicity threshold that falls the tighter the forced spread.

## Limitations

Arithmetic (not geometric) price; unit order size; single informed edge size
`J`; no queue position or partial fills; fill intensity and toxicity are
*assumed*, not estimated from real book data. Each is a deliberate simplification
made to keep the mechanism legible and the Avellaneda–Stoikov benchmark exact;
the natural next step is to calibrate `A`, `k`, and `λ_J` to real limit-order-book
data.
