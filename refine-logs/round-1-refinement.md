# Round 1 Refinement

## Problem Anchor
- **Bottom-line problem**: Given a pool of $M$ frozen quantitative trading strategies autonomously authored and hyperopt-tuned by frontier LLM coding agents, how can a practitioner perform an ex-ante (no-look-ahead) overfitting audit and allocate capital across the pool so out-of-sample risk-adjusted performance survives regime shifts, strategy crowding, and transaction costs?
- **Must-solve bottleneck**: Standard selection criteria fail severely on LLM-generated strategies: on EP013 ($M=16$), reproduced validation Sharpe correlates negatively with held-out OOS MTM Sharpe ($\rho = -0.500, p = 0.049$; Top-1 validation Sharpe selects the worst OOS strategy at `-32.23%`), single-window DSR ignores directional market beta ($\rho = +0.144$; Top-1 DSR `-2.18%`), and naive `1/N` equal weighting suffers from cross-LLM crowding ($N_{\text{eff}} = 4.94$ out of 16; `-7.86%`, Sharpe `-0.521`).
- **Non-goals**: Re-generating strategies via new proprietary LLM API loops; deep neural price prediction; guaranteeing real-money alpha or offering investment advice.
- **Constraints**: Strictly no-look-ahead execution (`shift(1)` and expanding/rolling past-only windows); single immutable temporal cutoff $T_0 = \text{2025-07-01}$; CPU-only reproducibility on Apple M2 (16 GB); CVPR 2026 8-page paper format.
- **Success condition**: (1) Verified replay fidelity across both development and held-out OOS windows (pre-registered gates: median daily return correlation $\ge 0.95$, cross-strategy Sharpe Spearman $\ge 0.90$) plus evaluation directly on official EP013 published OOS daily returns; (2) superior risk-adjusted performance on the pre-specified primary endpoint (OOS MTM Sharpe on `ep013_20`, $\ge T_0$) and secondary unseen-universe/cost-stress checks against strong baselines; (3) clean ablations isolating every component.

## Anchor Check
- **Original bottleneck**: Backtest overfitting, unintended directional beta, and cross-LLM strategy crowding in pools of frozen LLM-authored trading strategies.
- **Why the revised method still addresses it**: By trimming bloated heuristics down to a 2-pillar absolute ex-ante audit prior coupled with a scale-unified, soft-beta-penalized de-crowding QP, the method attacks the exact three failure modes directly with zero extraneous modules.
- **Reviewer suggestions rejected as drift**: None — all six critiques (C1–C6) and all three simplification opportunities tightened problem fidelity rather than drifting from it.

## Simplicity Check
- **Dominant contribution after revision**: **RAMA** — an ex-ante two-pillar overfitting audit prior (beta-residualized DSR × purged multi-block consistency with symmetric train-val guard) coupled with a single scale-unified convex risk-and-anchor allocator.
- **Components removed or merged**:
  1. Deleted pool-dependent z-score standardization and arbitrary pillar weights — replaced by bounded, absolute $[0,1]$ multiplicative pillars.
  2. Deleted the redundant linear tilt $-\lambda a^\top w$ and optional online tilt — kept ONE quadratic anchor $\frac{\eta}{2}\bar{\sigma}_t^2 \|w - \pi\|_2^2$ in unified annualized variance units.
  3. Replaced the potentially infeasible hard constraint $|\beta^\top w| \le 0.05$ with an always-feasible soft systemic-variance penalty $\frac{\kappa_\beta}{2}\hat{\sigma}_{m,t}^2(\hat{\beta}_t^\top w)^2$.
  4. Removed US ETFs (whose lack of funding-rate series breaks carry strategies and overlapped $\mathcal{D}$); replaced with two disjoint unseen 20-coin perpetual futures universes (`unseen_a_20`, `unseen_b_20`) evaluated strictly post-$T_0$ ($\ge \text{2025-07-01}$), where all 16 strategies execute natively with real funding rates.
- **Why the remaining mechanism is the smallest adequate route**: Every surviving term maps 1-to-1 to one empirically verified failure mode: $\pi$ addresses backtest overfitting, $\hat{\Sigma}_t^{\text{ann}}$ addresses cross-LLM crowding, and $\kappa_\beta \hat{\sigma}_{m,t}^2 (\hat{\beta}_t^\top w)^2$ addresses hidden directional beta.

## Changes Made
1. **Fixed C1 (Temporal Leakage & Terminology)**: Established a single immutable cutoff $T_0 = \text{2025-07-01}$. All audit statistics, prior scores $\pi$, and frozen hyperparameters are estimated strictly on $\mathcal{D} = [\text{2021-01-01}, \text{2025-06-30}]$ ($< T_0$). All primary and secondary OOS evaluations (`ep013_20`, `unseen_a_20`, `unseen_b_20`) are scored strictly on $[\text{2025-07-01}, \text{2026-11-30}]$ ($\ge T_0$). Additionally, an expanding walk-forward multi-regime stress test on unseen universes (`2023–2026`) estimates audit scores strictly from pre-year data ($< Y$). Renamed "causal audit" → "ex-ante (no-look-ahead) audit" and "sealed OOS" → "held-out OOS (post-$T_0$)".
2. **Fixed C2 (Exact DSR Units & Kurtosis)**: Corrected equations to use non-annualized per-period Sharpe $\widehat{\text{SR}}$, Pearson non-excess kurtosis $\gamma_4$ with $\frac{\gamma_4 - 1}{4}\widehat{\text{SR}}^2$, and per-period cross-trial standard deviation $\sigma_{\text{trials}}$. Added calibration against EP013's published `dsr` / `dsr_luck_baseline_sr0` and sensitivity across trial-count definitions ($K_i = \text{verified epochs}$, $K_{\text{eff}}$ via effective independent trials, and fixed $K$).
3. **Fixed C3 & C4 (Feasible Soft Beta Penalty & Unified Annualized Variance Scale)**: Replaced hard $|\beta^\top w| \le 0.05$ with $\frac{\kappa_\beta}{2}\hat{\sigma}_{m,t}^2(\hat{\beta}_t^\top w)^2$ using OLS-with-intercept trailing $\hat{\beta}_t$. Scaled the single anchor term by $\bar{\sigma}_t^2 = \frac{1}{M}\text{tr}(\hat{\Sigma}_t^{\text{ann}})$ so every QP term has identical annualized variance units and dimensionless hyperparameters $(\kappa_\beta, \eta)$.
4. **Fixed C5 (Independent Replay Fidelity Gate)**: Pre-registered replay fidelity thresholds (median daily return correlation $\ge 0.95$, cross-model Sharpe Spearman $\ge 0.90$) and added dual verification on BOTH development-period (`train_sharpe_repro`, `valid_sharpe_repro`) and held-out OOS curves. Primary OOS evaluation is run directly on EP013's published official daily MTM CSV (eliminating simulator error completely), while our verified replay engine powers development auditing, cost-stress sweeps (6–30 bps), and the two disjoint unseen 20-coin universes.
5. **Fixed C6 (Primary Endpoint & Small-$M$ Statistical Rigor)**: Pre-specified ONE primary endpoint: Held-out OOS annualized MTM Sharpe on `ep013_20` ($\ge T_0$) tested via Ledoit–Wolf (2008) stationary block bootstrap against `1/N` and `Top-1 Val`. Added bootstrap 95% CIs and vendor-clustered permutation tests (accounting for OpenAI/Anthropic/Google family dependence) for all $M=16$ diagnostic correlations, framing the validation-Sharpe inversion honestly with sample-size uncertainty.

---

## Revised Proposal

# Research Proposal: Ex-Ante Overfitting Forensics and Regime-Audited Meta-Allocation for LLM-Generated Trading Strategies

## Problem Anchor
(Verbatim from above.)

## Technical Gap
Recent benchmarks (FINSABER, StockBench, BacktestBench, EP013) document that LLM-generated trading strategies suffer severe out-of-sample degradation, while classical quantitative finance provides post-hoc multiple-testing statistics (DSR, PBO/CSCV, White's Reality Check, Hansen's SPA) and risk-based portfolio constructors (`1/N`, Ledoit–Wolf minimum variance, HRP). Two operational gaps remain:
1. **Diagnostic gap**: On EP013, validation-Sharpe selection (including asymmetric `EP004ValidLoss`) fails because it rewards validation-bull beta smuggling and excessive hyperopt trials ($200\text{--}400$ epochs) without penalizing $\text{SR}_{\text{val}} \gg \text{SR}_{\text{train}}$. Single-window raw DSR fails because it treats market beta as alpha.
2. **Allocation gap**: Across 16 models from 3 competing vendors, strategies cluster into a small subspace ($N_{\text{eff}} = 4.94$; top-3 PCs explain 68.3% of variance). Standard allocators (`1/N`, MinVar, HRP) neither filter overfit strategies nor penalize latent market-factor exposure.

## Method Thesis
- **One-sentence thesis**: An absolute, pool-independent **Ex-Ante Overfitting Audit Prior** (combining beta-residualized DSR, purged 9-block stability, and symmetric train-validation consistency) coupled with a **scale-unified, soft-beta-penalized de-crowding convex QP (RAMA)** mitigates both validation-regime overfitting and cross-LLM crowding using only development-period data ($< T_0$).
- **Primary contribution**: Empirical overfitting forensics of frontier LLM-generated strategy pools + the parsimonious RAMA audit-and-allocation coupling.
- **Secondary contribution**: Multi-universe transfer and transaction-cost stress evaluation across 60 perpetual futures contracts (`ep013_20` + two disjoint unseen 20-coin universes `unseen_a_20`, `unseen_b_20`, all evaluated natively with real funding rates strictly post-$T_0$).

## Proposed Method

### Complexity Budget
- **Frozen pool**: 16 main EP013 LLM strategies (+ 1 repeatability control `gpt_6_3_astra_run2`) with unmodified code and frozen hyperopt parameters.
- **New components**: (1) Deterministic, pool-independent ex-ante audit score $a_i \in [0,1]$ (0 learned weights); (2) Single strictly convex QP with 2 dimensionless hyperparameters $(\kappa_\beta, \eta)$ plus prior exponent $\tau$, all frozen strictly on $\mathcal{D}$ ($< T_0$).
- **Intentionally excluded**: Neural meta-learners, RL allocators, online return-chasing tilts, hard $\beta$ constraints, pool-dependent z-scoring.

### Stage 1: Absolute Ex-Ante Overfitting Audit (Strictly on $\mathcal{D} = [\text{2021-01-01}, \text{2025-06-30}]$)
For each strategy $i \in \{1,\dots,M\}$, let $r_{i,t}$ be its daily MTM return on $\mathcal{D}$ and $r_{m,t}$ be the equal-weight universe return on $\mathcal{D}$. Fit OLS *with intercept*:
$$r_{i,t} = \hat{\alpha}_i + \hat{\beta}_i r_{m,t} + \varepsilon_{i,t}, \qquad \tilde{r}_{i,t} := r_{i,t} - \hat{\beta}_i r_{m,t} = \hat{\alpha}_i + \varepsilon_{i,t}.$$
Compute two bounded, scale-free, pool-independent diagnostic pillars strictly on $\mathcal{D}$:

1. **Beta-Residualized Deflated Sharpe Probability ($\text{DSR}_{\alpha,i} \in (0,1)$)**:
   Let $\widehat{\text{SR}}_{\alpha,i} = \bar{\tilde{r}}_i / s_{\tilde{r},i}$ be the **non-annualized daily** residual Sharpe ratio over $T_{\mathcal{D}}$ days, $\hat{\gamma}_{3,i}$ its sample skewness, and $\hat{\gamma}_{4,i}$ its **Pearson (non-excess) kurtosis**. Given verified hyperopt trial count $K_i$ and per-period cross-trial Sharpe dispersion $\hat{\sigma}_{\text{trials},i}$ (converted from `hyperopt_results.json` by dividing annualized std by $\sqrt{365}$, with theoretical fallback $1/\sqrt{T_{\mathcal{D}}-1}$ if unavailable):
   $$\text{SR}_{0,i} = \hat{\sigma}_{\text{trials},i}\!\left[(1-\gamma_E)\Phi^{-1}\!\left(1 - \tfrac{1}{K_i}\right) + \gamma_E \Phi^{-1}\!\left(1 - \tfrac{1}{K_i e}\right)\right],$$
   $$\text{DSR}_{\alpha,i} = \Phi\!\left(\frac{(\widehat{\text{SR}}_{\alpha,i} - \text{SR}_{0,i})\sqrt{T_{\mathcal{D}} - 1}}{\sqrt{\max\!\left(1 - \hat{\gamma}_{3,i}\widehat{\text{SR}}_{\alpha,i} + \frac{\hat{\gamma}_{4,i} - 1}{4}\widehat{\text{SR}}_{\alpha,i}^2,\; \epsilon\right)}}\right).$$
   *(Note: hyperopt trials are adaptive TPE draws scored on the train/val objective rather than i.i.d. residual draws on $\mathcal{D}$; we explicitly state this approximation, calibrate against EP013's published DSR column, and test sensitivity across trial-count definitions $K_i$, $K_{\text{eff}}$, and fixed $K=100$.)*

2. **Purged 9-Block Cross-Regime Stability & Symmetric Divergence Guard ($S_{\text{reg},i} \in [0,1]$)**:
   Partition the 4.5-year development history $\mathcal{D}$ into $B=9$ chronological half-year blocks (each ~182 days, spanning 2021 bull, 2022 bear crash, 2023 sideways, and 2024–2025 bull) with a 3-day purge buffer at block boundaries. Let $\text{SR}_{\alpha,i}^{(b)}$ be the annualized residual Sharpe on block $b$, and let $\widehat{\text{SR}}_{\alpha,i}^{\text{train}}$, $\widehat{\text{SR}}_{\alpha,i}^{\text{val}}$ be the annualized residual Sharpes on `TRAIN` (`2021-01–2024-06`) and `VALID` (`2024-07–2025-06`). Define:
   $$S_{\text{reg},i} = \left(\frac{1}{B}\sum_{b=1}^{B}\mathbb{I}\!\left[\text{SR}_{\alpha,i}^{(b)} > 0\right]\right) \cdot \exp\!\left(-\frac{\left|\widehat{\text{SR}}_{\alpha,i}^{\text{val}} - \widehat{\text{SR}}_{\alpha,i}^{\text{train}}\right|}{2}\right) \in [0, 1].$$

Combine multiplicatively with **zero arbitrary pillar weights**:
$$a_i = \text{DSR}_{\alpha,i} \cdot S_{\text{reg},i} \in [0, 1], \qquad \pi_i = \frac{a_i^{\tau}}{\sum_{j=1}^M a_j^{\tau}}.$$

### Stage 2: Scale-Unified De-Crowded & Beta-Averse Convex Allocation (RAMA)
At each bi-weekly rebalance date $t \ge T_0$, using **strictly causal data up to $t-1$** (expanding window initialized from $\mathcal{D}$ with exponential decay half-life $H = 180$ days for responsiveness without noisy short-window collapse):
- Compute Ledoit–Wolf shrunk annualized covariance matrix $\hat{\Sigma}_t^{\text{ann}} = 365 \cdot \hat{\Sigma}_t^{\text{LW}}$ and average diagonal variance $\bar{\sigma}_t^2 = \frac{1}{M}\text{tr}(\hat{\Sigma}_t^{\text{ann}})$.
- Estimate trailing OLS-with-intercept market betas $\hat{\beta}_t$ (with 180-day trailing window shrunk 50% toward development $\hat{\beta}_{\text{dev}}$) and trailing annualized market variance $\hat{\sigma}_{m,t}^2$.
- Solve the strictly convex, always-feasible QP (every term in annualized variance units):
  $$w_t = \arg\min_{w \in \mathbb{R}^M} \;\; \frac{1}{2} w^\top \hat{\Sigma}_t^{\text{ann}} w + \frac{\kappa_\beta}{2} \hat{\sigma}_{m,t}^2 (\hat{\beta}_t^\top w)^2 + \frac{\eta}{2} \bar{\sigma}_t^2 \|w - \pi\|_2^2 + c_{\text{turn}} \|w - w_{t-1}\|_1$$
  $$\text{s.t.} \quad \mathbf{1}^\top w = 1, \quad 0 \le w_i \le w_{\max} = 0.25.$$
- **Pre-registered default hyperparameters** (selected strictly via nested block-CV inside $\mathcal{D}$ and frozen prior to $T_0$, with full grid sensitivity reported): $(\tau, \kappa_\beta, \eta, c_{\text{turn}})$ — default principled baseline $(\tau=2.0, \kappa_\beta=2.0, \eta=1.0, c_{\text{turn}}=0.002)$. Rebalance meta-turnover fee (`6 bps` on $\frac{1}{2}\|w_t - w_{t-1}\|_1$) is deducted from net meta-portfolio returns on top of underlying strategy fees.
- **Cash-buffer variant (secondary diagnostic)**: Also test allowing $\sum_i w_i \le 1$ (cash residual) in sensitivity analysis while keeping fully invested $\sum_i w_i = 1$ as the fair primary benchmark matching `1/N`, MinVar, and HRP.

## Pre-Registered Experimental Design & Endpoints
- **Independent Replay Fidelity Gate (Prerequisite)**:
  - Check both OOS daily curves (`ep013_20`, `2025-07–2026-11`) against `EP013_每日盯市净值曲线.csv` AND development-period Sharpes (`2021-01–2024-06`, `2024-07–2025-06`) against EP013's `train_sharpe_repro` / `valid_sharpe_repro`.
  - Pre-registered thresholds: median daily return Pearson $r \ge 0.95$, cross-strategy Sharpe Spearman $\rho \ge 0.90$.
  - On Primary Held-out OOS (`ep013_20`, `2025-07–2026-11` at 6 bps), evaluate RAMA and all baselines directly on **official EP013 published daily MTM returns** (zero simulator drift!) AND verify consistency on replayed curves.
- **Primary Endpoint (Pre-Specified)**: Held-out OOS annualized MTM Sharpe ratio on `ep013_20` ($\ge T_0 = \text{2025-07-01}$), tested via Ledoit–Wolf (2008) stationary block bootstrap (5,000 resamples) against `1/N` Equal-Weight and `Top-1 Val`.
- **Secondary Endpoints**:
  1. Max Drawdown, Calmar, realized Beta, and 4 sub-regime breakdowns inside `ep013_20` post-$T_0$ (Jul–Sep 2025 Rally, Oct 2025–Mar 2026 Crash, Apr–Sep 2026 Recovery, Oct–Nov 2026 Drawdown).
  2. **Unseen Perpetual Universes (Strictly post-$T_0$)**: Replay all 16 frozen strategies (with pair whitelists cleanly remapped to each 20-coin universe, zero re-optimization!) on `unseen_a_20` and `unseen_b_20` over $[\text{2025-07-01}, \text{2026-11-30}]$ using the exact frozen audit prior $\pi$ from EP013 $\mathcal{D}$.
  3. **Multi-Year Expanding Walk-Forward on Unseen Universes (`2023–2026`)**: At each calendar year $Y \in \{2023, 2024, 2025, 2026\}$, estimate audit prior strictly from data $< Y$ on that unseen universe (spanning 2023 sideways, 2024 bull, 2025 mixed, 2026 bear!) — zero temporal leakage.
  4. **Transaction-Cost Stress Sweep**: 6, 12, 20, 30 bps per side on `ep013_20` post-$T_0$.
  5. **Strict Ablation Table**: Full RAMA vs (i) `Audit-Prior Only` ($\pi$ directly, no covariance/beta QP), (ii) `w/o Audit` ($\eta=0$: MinVar + soft $\beta$), (iii) `w/o Beta-Penalty` ($\kappa_\beta=0$), (iv) `w/o De-Crowding` (diagonal $\hat{\Sigma}_t$), (v) `w/o DSR` ($S_{\text{reg}}$ only), (vi) `w/o Regime-Block` ($\text{DSR}_\alpha$ only).
- **Baselines (Strong & Compact)**: `Top-1 Val`, `Top-3 Val`, `Top-1 DSR`, `1/N Equal-Weight`, `Ledoit-Wolf MinVar`, `HRP (Lopez de Prado 2016)`, `Online Exp-Weights (Hedge)`.
- **Statistical Rigor for $M=16$**: Report bootstrap 95% CIs + vendor-clustered permutation p-values for diagnostic correlations; Ledoit–Wolf (2008) Sharpe difference test + Hansen (2005) SPA test for portfolio comparisons.
