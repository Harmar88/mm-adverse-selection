# Market Making Under Adverse Selection

*A simulation study of optimal quote width when order flow is toxic.*

---

## Abstract

A market maker earns the bid–ask spread from uninformed traders but loses to
informed traders who pick off stale quotes just before the price moves. These
two flows respond to quote width in **opposite shapes** — uninformed volume
decays smoothly as you widen, while informed pick-off vanishes discontinuously
once your half-spread clears the informed trader's edge `J`. That mismatch is
what determines the optimal spread. Using a discrete-time simulated exchange
calibrated to Avellaneda & Stoikov (2008), I show that (i) the optimal quote
width climbs toward `J` as flow turns toxic but, under rich uninformed flow,
stops short of it; (ii) the three canonical quoting strategies earn *similar*
expected P&L but carry *wildly different* inventory risk — the real decision is
risk, not return; and (iii) market making is always weakly profitable when the
maker is free to widen, and becomes unprofitable **only** when competition forces
quotes inside the informed edge, at a critical toxicity that falls the tighter
the maker is constrained.

---

## 1. The question

> As the proportion of informed order flow rises, how should a market maker widen
> and skew their quotes — and at what point does market making stop being
> profitable at all?

Everything below is built to answer exactly this, with each modelling choice made
to keep the mechanism legible rather than realistic-at-all-costs.

---

## 2. The model

### 2.1 Fair value: noise plus information

The asset's fair value follows

$$dS_t = \sigma\, dW_t + J\, dN_t.$$

Two components, deliberately kept orthogonal:

- **Diffusion** `σ dW` — unpredictable **noise**. It moves the maker's inventory
  around and so creates *inventory risk*, but it is a fair gamble: nobody can
  forecast it, so carrying a position through it is not being exploited.
- **Jumps** `J dN` — discrete **information**. Jumps of fixed size `J` and random
  sign arrive as a Poisson process of rate `λ_J`. Informed traders observe the
  jump an instant before it happens; the maker does not. This is the *sole*
  source of adverse selection.

Keeping noise and information separate is what makes the later P&L decomposition
meaningful — losses can be attributed to one or the other because they are
independent by construction. Parameters default to Avellaneda–Stoikov (2008)
Table 1 (`σ=2, A=140, k=1.5, γ=0.1, T=1`), so the zero-toxicity case is checkable
against a published result.

### 2.2 Order flow: two counterparties, two shapes

**Uninformed traders** arrive on each side as a Poisson process with intensity

$$\lambda(\delta) = A\, e^{-k\delta},$$

where `δ ≥ 0` is the quote's distance from fair value. They trade for reasons
unrelated to value (hedging, liquidity, rebalancing), so they pay *some* spread —
but exponentially fewer of them appear as you widen. Their response to widening
is **smooth**.

**Informed traders** arrive only just before a jump, and trade only when it is
profitable against the quote on screen:

- up-jump (`+J`): lift the ask iff `ask < S + J`;
- down-jump (`−J`): hit the bid iff `bid > S − J`.

They are indifferent to the spread as such; they care whether their edge `J`
exceeds the maker's half-spread. Their response to widening is **a cliff, not a
curve**: as long as the half-spread is below `J` they pick you off on *every*
jump, and the instant it clears `J` they pick you off *never*.

**This asymmetry is the whole study.** Widening sacrifices uninformed revenue
exponentially but eliminates informed losses discontinuously; the tension between
the two shapes is what creates a non-trivial optimal spread.

### 2.3 The cliff, confirmed

Simulating quotes at a range of fixed half-spreads against `J = 1` confirms the
mechanism exactly: at any half-spread below `1.0` the maker is picked off on
**100%** of jumps; at `1.0` and above, on **0%**. Uninformed fill volume,
meanwhile, decays smoothly and matches `A e^{-kδ} T` to within 2%. Two forces,
two shapes, as designed.

---

## 3. Strategies

Three quoting rules, each isolating one additional idea so that any change in
P&L is attributable to that idea alone.

| Strategy | Rule | Isolates |
|---|---|---|
| **Fixed spread** | `bid = S − h`, `ask = S + h` | the baseline: charge a constant edge, ignore inventory |
| **Linear skew** | quote around `r = S − c·q` | *leaning* price against inventory `q` to shed risk |
| **Avellaneda–Stoikov** | `r = S − qγσ²(T−t)`, width `= γσ²(T−t) + (2/γ)ln(1+γ/k)` | the *optimal* skew and width from stochastic control |

The Avellaneda–Stoikov quotes were verified term-by-term against the paper: the
reservation price leans down when long, the lean is proportional to risk aversion
`γ`, volatility `σ²`, and time-to-close `(T−t)` — and therefore **vanishes at the
close**, when there is no time left for inventory to hurt. A fixed or
constant-skew maker misses that time dependence.

Every strategy sees only the fair value, its own inventory, and the clock. None
sees the coming jump — the maker's information disadvantage is absolute, and quote
width is their only defence.

---

## 4. Method

- **Two engines, one pinned to the other.** A readable per-step reference engine
  is the source of truth; a vectorised engine runs all Monte-Carlo paths at once
  for speed. The vectorised engine is tested to reproduce the reference
  **bit-for-bit** (`max|Δ| = 0`, not merely within tolerance) — so "fast" never
  means "trust me". The speed-up is ~40×.
- **Common random numbers.** Every strategy and every candidate width is
  evaluated on the *same* drawn markets, so P&L differences are causal, not luck.
  This cuts the paths needed for a clean comparison by roughly two orders of
  magnitude.
- **Exact P&L attribution.** Total P&L splits, as an identity asserted on every
  run, into

  $$\text{P\&L} = \underbrace{\text{spread}}_{\text{edge earned}} + \underbrace{\text{adverse selection}}_{\text{markout on fills}} + \underbrace{\text{inventory}}_{\text{residual: carry through diffusion}}.$$

  Adverse selection is measured by *markout* — how the fair value moved right
  after each fill — which is exactly how a real desk infers toxicity. The
  simulator also stores ground-truth informed flags, and the two agree, which is
  itself a credibility check.
- **Discretisation is guarded.** The time step is validated so `A·dt` and `λ_J·dt`
  stay small; a too-coarse grid raises rather than silently understating volume.
  (This caught a real bug: the Avellaneda–Stoikov default of 200 steps is far too
  coarse at `A=140` and is rejected.)

---

## 5. Results

### 5.1 Optimal quote width climbs toward the informed edge

![Optimal width and adaptive vs static profit](figures/fig1_optimal_width.png)

Sweeping toxicity `λ_J` against a grid of fixed half-spreads and taking the
profit-maximising width at each level, the optimal half-spread rises from `≈0.69`
at `λ_J = 0` to `≈0.9` at `λ_J = 25` — climbing **toward** the informed edge
`J = 1` but, notably, **not reaching it**. With uninformed flow this rich
(`A = 140`), some pick-off is worth tolerating in exchange for the spread revenue
of quoting tight; full immunity is not worth its cost in lost volume.

The lower panel makes the cost of *not* adapting concrete. A maker who keeps
quoting tight (`h = 0.3`) sheds a third of its profit as flow turns toxic
(54 → 36); the adaptive optimum barely dents (68 → 62); a maker who quotes wide
(`h = 1.3 ≥ J`) is immune and flat (~52) but leaves money on the table when flow
is benign. The gap between adaptive and static *widens* with toxicity — that gap
is the value of reading your flow.

### 5.2 Getting picked off still earns the spread

![P&L attribution across toxicity](figures/fig2_attribution.png)

Decomposing each strategy's P&L as toxicity rises reveals a subtlety worth
stating carefully: **spread capture *increases* with toxicity** (e.g. 65 → 77 for
the fixed maker). This is not a contradiction — an informed trader who lifts your
ask still pays you the half-spread; the adverse-selection loss is the markout
*on top* of that. Both the spread and the (negative) adverse-selection term grow
with informed volume, and the net erodes only slowly. The maker is not
"losing on every toxic fill"; they are earning the spread and then giving back
the markout.

### 5.3 The real decision is risk, not return

![Risk–return across strategies](figures/fig3_risk_return.png)

Here is the result a trading desk cares about most. The three strategies earn
**similar net P&L** (~52–56 per session at high toxicity). Where they differ
enormously is **inventory risk**: the standard deviation of the position they
carry into the close is `≈12` for the fixed maker, `≈3.5` for Avellaneda–Stoikov,
and `≈1.5` for the linear-skew maker. Same money, a fraction of the risk. A
strategy with the same expected P&L and a third of the inventory risk is strictly
better, and this is precisely what skewing buys: it does not raise the mean, it
collapses the variance. Averaging over noise (as a naive P&L comparison does)
hides the entire point.

### 5.4 When does market making stop being profitable?

![Profitability frontier under a competitive spread cap](figures/fig5_profitability_frontier.png)

In the liquid regime above, the answer is **never**: a maker free to choose their
width can always retreat to `h ≥ J`, where informed traders never trade with them,
and harvest uninformed flow with **zero** adverse selection. Since uninformed
volume is always positive, that retreat is always weakly profitable.
Unprofitability therefore requires a *friction* that prevents the retreat.

The natural friction is **competition**: if rivals undercut any quote wider than a
competitive width `h_c`, the maker cannot escape past `J` and must absorb adverse
selection on every jump. In a thin-flow regime (`A = 15`, a less liquid
instrument, chosen so the effect is visible rather than drowned by spread
revenue), a maker forced inside the cliff turns unprofitable past a critical
toxicity — and the tighter the constraint, the sooner:

| Forced competitive half-spread | Turns unprofitable past |
|---|---|
| `h = 0.7` | `λ_J ≈ 24` |
| `h = 0.5` | `λ_J ≈ 15` |
| `h = 0.3` | `λ_J ≈ 8` |
| `h = 1.1 ≥ J` (free to widen) | never |

So the full answer to the research question: **market making stops being
profitable only when competition forces the maker to quote inside the informed
edge, at a toxicity threshold that falls as the forced spread tightens. A maker
free to widen past `J` is always weakly profitable.**

---

## 6. Limitations

Each is a deliberate simplification, made to keep the mechanism legible and the
Avellaneda–Stoikov benchmark exact:

- **Arithmetic price** (can go negative) rather than geometric — this is what
  makes the closed-form optimal quotes available; immaterial over one session
  with `σ` small relative to `S₀`.
- **Unit order size**; size is a pure scale factor here and would add parameters
  without insight.
- **A single informed edge size `J`.** Real toxicity is a distribution of edges;
  a distribution would round the cliff into a steep ramp but not change its logic.
- **No queue position or partial fills** — fills are modelled as arrival
  intensities, not a real matching engine.
- **Fill intensity `A, k` and toxicity `λ_J` are assumed, not estimated** from
  real limit-order-book data.

## 7. Next steps

The single most valuable extension is **calibration**: estimate `A`, `k`, and the
markout that stands in for `λ_J·J` from real book data (e.g. free LOBSTER
samples), turning this from a mechanism study into a measurement. A rounded edge
distribution and a finite-depth book would follow.

---

### Reproducing this report

```bash
python experiments/run_sweep.py          # §5.1–5.3 data  (~5 min)
python experiments/make_figures.py       # figures 1–4
python experiments/run_profitability.py  # §5.4 figure    (~3 min)
pytest -q                                # model + engine-equivalence tests
```

*Defaults follow Avellaneda, M. & Stoikov, S. (2008), "High-frequency trading in
a limit order book", Quantitative Finance 8(3).*
