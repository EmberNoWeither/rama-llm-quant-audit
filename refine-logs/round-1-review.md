# Round-0 Proposal Review — "Auditing the Backtest Mirage / RAMA"

## 1. Seven Dimension Scores + Weighted Overall

| Dimension (weight) | Score | Rationale |
|---|---:|---|
| Problem Fidelity (15%) | 8 | Problem anchor and EP013 diagnostics are exactly right (top-1 val Sharpe → worst OOS −32.23%, DSR top-1 → −2.18%, 1/N Sharpe −0.521). |
| Method Specificity (25%) | 6 | Mechanism is named but multiple aggregates are undefined: pillar aggregation weights absent; QP term scales inconsistent; DSR units wrong; β-constraint feasibility unchecked. |
| Contribution Quality (25%) | 6 | Timely, sharp diagnostic framing, but each ingredient is classical; the delta is the coupling, not the pieces. Over-claiming "smallest adequate" while listing 4 pillars + 6 free hyperparams. |
| Frontier Leverage (15%) | 8 | Uses 16 frozen frontier-LLM strategies + hyperopt trial counts, a genuinely scarce asset. |
| Feasibility (10%) | 6 | Data is downloadable; but a "Freqtrade-compatible" replay including 1x isolated-margin liquidation + funding is a large, unverified risk on Apple M2 in 5–15 min. |
| Validation Focus (5%) | 5 | Three benchmarks overlap the development window; 8 test families with no pre-specified primary endpoint; M=16 power under-addressed. |
| Venue Readiness (5%) | 4 | Bag-of-parts risk; "sealed OOS" and "causal audit" terminology would draw fire; no primary hypothesis. |

**Weighted OVERALL: 6.45 / 10** (0.15·8 + 0.25·6 + 0.25·6 + 0.15·8 + 0.10·6 + 0.05·5 + 0.05·4).

## 2. Critical & Important Flaws + Concrete Fixes

**C1 — Evaluation windows overlap the audit window (leakage).** `D = 2021-01 → 2025-06` is used for β, DSR, blocks, priors; but "Unseen 20-Coin (2023-07 → 2026-12)" and "US ETFs (2019 → 2026)" are then scored partly *inside D*. Also the "Primary Sealed OOS 2025-07 → 2026-12" is already published in EP013 (so not sealed). Fix: single boundary T₀ = 2025-07-01; every statistic and hyperparameter is estimated on ≤ T₀−1, every reported number is ≥ T₀ (all three universes). Confirm the EP013 hyperopt validation window ends before T₀; if not, shift T₀.

**C2 — DSR formula is dimensionally wrong as written.** With *annualized* SR and T in days, the numerator is inflated by √252; the B&LP (2014) PSR uses per-period SR with √(T−1). With "excess kurtosis γ₄" the correction is +γ₄·SR²/4, not (γ₄−1)/4 (that form assumes total kurtosis). SR₀ must use σ_trials in the same per-period units. Also: hyperopt trials are adaptive TPE draws, and were scored on the *training* sub-window, not on D — state this as an approximation, test 2–3 definitions of K, and first calibrate your DSR against EP013's published DSR/SR₀ column (a free unit test).

**C3 — β-constraint is likely to be infeasible or to dominate the QP.** Using the report's OOS betas (only four negative: −0.127, −0.051, −0.046, −0.015), with w ≤ 0.25 and Σw = 1 the smallest achievable βᵀw is 0.25·(−0.239) ≈ −0.06: satisfying |βᵀw| ≤ 0.05 forces ~85–100% of mass into the four short-beta names. The "audit-anchored" allocation then becomes a short-beta basket. Fix: relax to β_max = 0.10–0.15, or replace the hard constraint with a soft penalty; allow a cash residual (Σw ≤ 1); report standard errors of β̂_t and coverage. Also specify OLS *with* intercept, and use a trailing causal β for allocation vs the full-D β only for the audit.

**C4 — QP term scaling and double-anchoring.** ½wᵀΣw is O(1e-4) (daily) vs aᵀw, ‖w−π‖², ‖Δw‖₁ all O(1) — λ, η, γ are not scale-free. −λaᵀw and +η‖w−π‖² anchor to the same score twice. Also the "composite audit score" has no stated pillar weights. Fix: put the objective in one unit (annualized variance; aᵢ in Sharpe units), state the aggregation weights explicitly, and choose *one* anchor.

**C5 — Replay fidelity is circular and untested.** The only verification is the OOS curve you then evaluate on. Fix: independent fidelity check against EP013's validation-period statistics and daily curves; pre-register acceptance thresholds (e.g., per-strategy daily-return r ≥ 0.95, Sharpe rank ρ ≥ 0.9); if failing, use EP013's published daily MTM CSV for 2025-07→2026-12 and replay only D. Explicitly replicate the 强平 (liquidation) contribution — 强平贡献 up to +16.4% means naive replays will diverge.

**C6 — M=16 power / over-claim.** ρ = −0.50, p = 0.049 is the boundary of significance; the DSR–beta ρ = +0.144 is noise. Report CIs and a permutation test clustered by vendor/model family (16 strategies are not i.i.d.), and stop calling it "Validation-Sharpe Inversion" as a fact. Pre-specify one primary endpoint (Sharpe, Primary OOS) so the 3 universes × 6 baselines × ablations × cost grid cannot become a multiple-testing fishing expedition.

**Important:** rank-standardizing aᵢ across M=16 makes the score pool-dependent and useless for admitting a new strategy — use absolute diagnostics (DSR probability, sign counts); define the unseen-coin adapter (pair whitelists must be remapped, otherwise those strategies are not the same objects); D = 4.5 years gives 9 half-year blocks, not 8; freeze τ, λ, η, γ, w_max, β_max on D only and pre-register; rename "causal audit" to "no-look-ahead/ex-ante audit."

## 3. Simplification Opportunities
1. **Collapse to 2 audit pillars**: β-residual DSR_α (compute on the validation sub-window to absorb the train–val gap) + one block-stability scalar (worst-block residual Sharpe, or sign fraction − dispersion). Drop exposure hygiene (the QP already handles β) and drop the separate divergence term.
2. **Delete the linear tilt −λaᵀw and the optional online tilt**; keep one anchor only (η‖w−π‖²). This kills 3 free hyperparameters and the double-anchoring.
3. **Drop one benchmark** (keep primary OOS + one secondary) and reduce the QP to risk + anchor + turnover with β_t as a soft penalty.

## 4. Drift Warning
**Moderate drift.** Starts as an *audit* paper and becomes an 8-hyperparameter meta-allocator chased across three universes; the "smallest adequate mechanism" claim is not met. Mitigation: make the diagnostic audit the primary contribution and the allocator the secondary parsimonious result; delete the online-tilt branch entirely.

## 5. Novelty Check Verdict: **PROCEED WITH CAUTION**
Closest prior: Bailey & López de Prado (DSR/PBO), Harvey & Liu (multiple testing), DeMiguel et al. (1/N), Ledoit–Wolf, López de Prado (HRP), and LLM-trading benchmarks (FINSABER, StockBench, R&D-Agent-Quant). The defensible delta is narrow but real: no one couples trial-count-deflated, β-residualised audit statistics with crowding- and β-constrained convex allocation over a frozen LLM-authored pool, nor the empirical relocation of "validation Sharpe" failure to over-search + hidden beta. Risk: reviewers may see it as classical statistics + a QP. Caution because evidence is one pool of 16 strategies and one 17-month OOS.

## 6. Proposal Verdict: **REVISE**
Substantively promising, but must: fix C1–C6, cut to a two-pillar/two-term method, pre-register the primary endpoint and all hyperparameters, and make replay fidelity an independent, thresholded gate.