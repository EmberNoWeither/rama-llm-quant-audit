# Research Proposal: Auditing the Backtest Mirage — Overfitting Forensics and Regime-Robust Meta-Allocation for LLM-Generated Trading Strategies

## Problem Anchor
- **Bottom-line problem**: Given a pool of $M$ frozen quantitative trading strategies autonomously authored and hyperopt-tuned by frontier LLM coding agents, how can a practitioner causally audit backtest overfitting and allocate capital across the pool so out-of-sample risk-adjusted performance survives regime shifts, strategy crowding, and transaction costs?
- **Must-solve bottleneck**: Standard selection criteria fail severely on LLM-generated strategies: validation Sharpe exhibits **Validation-Sharpe Inversion** ($\rho = -0.500, p = 0.049$ on EP013, where Top-1 validation Sharpe picks the worst OOS strategy at `-32.23%`), single-window Deflated Sharpe Ratio (DSR) ignores unintended market beta ($\rho = +0.144$, Top-1 DSR `-2.18%`), and naive `1/N` equal weighting suffers from severe cross-LLM crowding ($N_{\text{eff}} = 4.94$ out of 16; `-7.86%`, Sharpe `-0.521`).
- **Non-goals**: Re-generating strategies via new proprietary LLM API loops; predicting asset prices directly with deep neural nets; guaranteeing real-money alpha or offering investment advice.
- **Constraints**: Strictly causal execution (`shift(1)` and expanding/rolling past-only windows); CPU-only reproducibility on Apple M2 (16 GB); zero look-ahead leakage; multi-regime and unseen-asset validation beyond EP013's single 17-month bear window; CVPR 2026 8-page paper format.
- **Success condition**: (1) Faithful replay of all 16 (+1 control) frozen EP013 strategies over 2021–2026 verified against EP013's official OOS equity curves; (2) statistically meaningful improvement in OOS Sharpe, drawdown, and regime stability over strong baselines (`Top-1 Val`, `Top-K Val`, `Top-1 DSR`, `1/N`, `HRP`, `Min-Variance`, `Online Hedge/Exp3`) across Primary Sealed OOS, Unseen 20-Coin Universe, and Cross-Asset US ETFs; (3) clean ablations proving each mechanism component is necessary and non-bloated.

## Technical Gap
Recent benchmarks (FINSABER, StockBench, BacktestBench, EP013) document that LLM-generated trading strategies frequently degrade out-of-sample, while classical quantitative finance offers post-hoc statistical tests (DSR, PBO/CSCV, White's Reality Check, Hansen's SPA) and portfolio construction methods (`1/N`, Ledoit-Wolf minimum variance, HRP). However, a concrete operational gap separates these two literatures:
1. **Why naive validation selection fails**: Asymmetric validation penalties (like EP013's `EP004ValidLoss`) penalize `SR_train > SR_val` but *reward* `SR_val >> SR_train`. When validation coincides with a directional bull market, LLM hyperopt loops exploit unhedged long beta and over-search (200–400 trials), inflating validation Sharpe while destroying cross-regime generalization (`SR_val - SR_train` correlates at $\rho = -0.644$ with OOS Sharpe).
2. **Why single-window DSR fails**: DSR adjusts raw validation Sharpe for trial count, skewness, and kurtosis, but treats directional market beta as alpha and evaluates only a single contiguous validation regime.
3. **Why naive diversification (`1/N`, standard HRP) fails**: Across 16 distinct LLMs from 3 vendors, strategies cluster into a small number of crowded factor families (momentum/trend with positive net exposure; $N_{\text{eff}} = 4.94$). Standard risk-based allocators (`1/N`, MinVar, HRP) weight strategies without auditing overfitting or constraining latent market beta, allowing crowded beta-smugglers to dominate portfolio risk.

## Method Thesis
- **One-sentence thesis**: Combining a strictly causal **Three-Pillar Pre-Deployment Overfitting Audit** (beta-neutralized DSR, multi-block cross-regime alpha stability, and symmetric train-validation divergence control) with **Audit-Anchored Crowding- and Beta-Constrained Convex Meta-Allocation (RAMA)** breaks Validation-Sharpe Inversion and eliminates cross-LLM crowding without fragile black-box learning.
- **Why this is the smallest adequate intervention**: Rather than training a complex neural meta-learner (which itself overfits with $M=16$ strategies) or building an expensive multi-agent LLM re-optimization loop, RAMA uses only two mathematically transparent stages: (1) a deterministic statistical audit prior $\pi \in \Delta^{M-1}$ computed strictly from development-period return streams and hyperopt trial logs, and (2) a single convex quadratic program balancing Ledoit-Wolf shrunk covariance de-crowding, audit-prior anchoring, turnover regularization, and explicit market-beta neutrality.
- **Why this route is timely in the foundation-model era**: As organizations increasingly deploy autonomous coding agents (Claude Code, Codex, Antigravity) to generate pools of candidate quantitative strategies in parallel, the core bottleneck shifts from *generating code* to *statistically auditing and combining agent-generated strategy pools* under regime shifts.

## Contribution Focus
- **Dominant contribution**: **RAMA** — a strictly causal, mathematically unified framework coupling **Pre-Deployment Overfitting Forensics** (residual-alpha DSR + cross-regime block stability + symmetric overfit gap) with **De-Crowded, Beta-Neutral Convex Meta-Allocation** for pools of LLM-generated strategies.
- **Supporting contribution**: **Multi-Regime & Cross-Market Replay Audit of Frontier LLM Quant Strategies** — faithfully replaying 16+1 frozen LLM strategies from EP013 across 5.9 years of crypto regimes (2021–2026), 20 unseen perpetual futures pairs, and 20 US ETFs, quantitatively exposing Validation-Sharpe Inversion, Hyperopt Winner's Curse, and Cross-LLM Crowding.
- **Explicit non-contributions**: No new LLM prompt engineering or RL-trained alpha generator; no real-money trading claims.

## Proposed Method

### Complexity Budget
- **Frozen / reused backbone**: All 16 (+1 repeatability control) frozen EP013 LLM strategy implementations and their frozen hyperopt configurations; causal Freqtrade-compatible execution semantics (`shift(1)`, `1x` leverage, `0.06%` fee + funding settlement).
- **New components (minimal, 0 neural parameters)**:
  1. **Causal Audit Prior $\pi$** (3 scalar statistical diagnostics computed strictly on development data $\mathcal{D}$);
  2. **Audit-Anchored De-Crowded Convex Allocator** (single convex QP in `cvxpy`, solved causally on rolling/expanding history).
- **Tempting additions intentionally excluded**: Deep meta-learners / RL allocators (severe overfitting risk at $M=16$); HMM with many latent states (estimation instability); LLM-in-the-loop runtime trading judge (unreproducible, costly, and vulnerable to knowledge-cutoff leakage).

### System Overview
```text
Frozen Pool of M LLM Strategies {s_1, ..., s_M} + Hyperopt Logs {K_i}
        │
        ▼  [Strictly Causal Replay on Development History D (2021-01 .. 2025-06)]
  Development Return Matrix R_dev (T_dev × M) + Market Benchmark r_m
        │
        ├─► STAGE 1: Pre-Deployment Overfitting Audit (strictly on D)
        │     1. Residual-Alpha Extraction: r~_{i,t} = r_{i,t} - beta_i * r_{m,t}
        │     2. Alpha-DSR: DSR_alpha(i; K_i) correcting for hyperopt trials & non-normality
        │     3. Cross-Regime Block Stability: S=8 purged blocks spanning Bull/Bear/Sideways
        │        + Symmetric Train-Val Divergence penalty |SR_val - SR_train|
        │     4. Exposure Hygiene: penalty on |beta_i| & bull/bear beta asymmetry
        │     ──► Audit Score a_i  ──► Soft Audit Prior pi_i = softmax(a_i / tau)
        │
        ▼  [Live / Sealed OOS Rebalancing at t = t_1, t_2, ... (strictly data <= t-1)]
  STAGE 2: Audit-Anchored De-Crowded & Beta-Neutral Allocation (RAMA)
        │  - Ledoit-Wolf shrunk covariance Sigma_t (neutralizes LLM crowding)
        │  - Causal rolling/shrunk strategy beta vector beta_t
        │  - Convex QP: min_w  0.5 * w^T Sigma_t w - lambda * a^T w
        │                      + eta * ||w - pi||_2^2 + gamma * ||w - w_{t-1}||_1
        │               s.t.   w >= 0, sum(w) = 1, w <= w_max, |beta_t^T w| <= beta_max
        ▼
  Meta-Portfolio Weights w_t ──► Sealed OOS Evaluation (Crypto OOS, Unseen Coins, US ETFs)
```

### Core Mechanism

#### Stage 1: Three-Pillar Causal Overfitting Audit (Development Data $\mathcal{D}$ Only)
Let $r_{i,t}$ be the daily mark-to-market return of strategy $i \in \{1,\dots,M\}$ and $r_{m,t}$ be the equal-weight universe return on development period $\mathcal{D} = \mathcal{D}_{\text{train}} \cup \mathcal{D}_{\text{val}}$.

1. **Market-Neutralized Residual Alpha & Alpha-DSR ($\text{DSR}_\alpha$)**:
   Estimate development-period OLS exposure $\hat{\beta}_i = \frac{\text{Cov}_{\mathcal{D}}(r_i, r_m)}{\text{Var}_{\mathcal{D}}(r_m)}$ and extract residual alpha returns $\tilde{r}_{i,t} = r_{i,t} - \hat{\beta}_i r_{m,t}$. Compute annualized residual Sharpe $\widehat{\text{SR}}_{\alpha,i}$, skewness $\hat{\gamma}_{3,i}$, and excess kurtosis $\hat{\gamma}_{4,i}$, and evaluate the Bailey–López de Prado Deflated Sharpe Ratio using the strategy's disclosed hyperopt trial count $K_i$ (and cross-trial variance $\hat{\sigma}^2_{\text{trials}}$ from `hyperopt_results.json`):
   $$\text{SR}_{0,i} = \hat{\sigma}_{\text{trials},i} \left[(1-\gamma_E)\Phi^{-1}(1 - 1/K_i) + \gamma_E \Phi^{-1}(1 - 1/(K_i e))\right],$$
   $$\text{DSR}_{\alpha,i} = \Phi\!\left(\frac{(\widehat{\text{SR}}_{\alpha,i} - \text{SR}_{0,i})\sqrt{T_{\mathcal{D}} - 1}}{\sqrt{1 - \hat{\gamma}_{3,i}\widehat{\text{SR}}_{\alpha,i} + \frac{\hat{\gamma}_{4,i}-1}{4}\widehat{\text{SR}}_{\alpha,i}^2}}\right) \in (0,1).$$
   *Why this fixes DSR*: Unlike raw DSR on validation returns, $\text{DSR}_\alpha$ strips out directional bull-market beta before evaluating multiple-testing significance over the full multi-regime development history.

2. **Purged Multi-Block Regime Stability ($S_{\text{reg},i}$) & Symmetric Divergence Guard ($D_{\text{tv},i}$)**:
   Partition $\mathcal{D}$ into $B$ chronological purged blocks (e.g., $B=8$ half-year blocks with a 5-day purge buffer, naturally spanning 2021 bull, 2022 bear crash, 2023 sideways, and 2024–2025 bull). Let $\text{SR}_{\alpha,i}^{(b)}$ be strategy $i$'s residual Sharpe on block $b$. Define:
   - **Worst-Regime / Block Consistency**: $S_{\text{reg},i} = \frac{1}{B}\sum_{b=1}^B \mathbb{I}[\text{SR}_{\alpha,i}^{(b)} > 0] - \kappa \cdot \text{Std}_b(\text{SR}_{\alpha,i}^{(b)})$, plus **Bear-Block Resilience** (minimum residual Sharpe across negative-market blocks in $\mathcal{D}$).
   - **Symmetric Train-Validation Divergence Penalty**: $D_{\text{tv},i} = \left|\widehat{\text{SR}}_{\alpha,i}^{\text{val}} - \widehat{\text{SR}}_{\alpha,i}^{\text{train}}\right|$, directly closing the loophole in `EP004ValidLoss` that ignored validation-overfit spikes ($\text{SR}_{\text{val}} \gg \text{SR}_{\text{train}}$).

3. **Unintended Exposure Hygiene ($E_{\beta,i}$)**:
   Penalize both magnitude of static exposure $|\hat{\beta}_i|$ and regime-conditional beta instability $|\hat{\beta}_i^{\text{bull}} - \hat{\beta}_i^{\text{bear}}|$ measured strictly within $\mathcal{D}$.

Each pillar is rank-standardized (z-scored across the $M$ strategies on $\mathcal{D}$ only, avoiding fragile scale tuning) to produce a composite audit score $a_i$ and soft audit prior $\pi_i = \frac{\exp(a_i / \tau)}{\sum_j \exp(a_j / \tau)}$ with a single temperature hyperparameter $\tau$ fixed via nested development cross-validation (never tuned on OOS!).

#### Stage 2: Audit-Anchored De-Crowded & Beta-Neutral Convex Allocation (RAMA)
At each periodic rebalance date $t$ (weekly or bi-weekly), using **strictly causal data up to $t-1$**:
- Estimate the shrunk return covariance matrix $\hat{\Sigma}_t = (1-\delta_t) S_t + \delta_t F_t$ via Ledoit-Wolf shrinkage on the expanding/rolling return window (regularizing the $M \times M$ covariance when $M=16$ and de-crowding correlated LLM clones).
- Estimate each strategy's causal trailing beta $\hat{\beta}_{i,t}$ (shrunk toward development beta $\hat{\beta}_{i,\text{dev}}$).
- Optionally include a lightweight **causal online audit tilt** $\tilde{a}_{i,t}$ blending the static audit score $a_i$ with exponentially decayed trailing residual Sharpe (we explicitly test **Static RAMA** vs **Online RAMA** in ablations to verify whether online tilting actually helps!).
- Solve the strictly convex quadratic program:
  $$w_t = \arg\min_{w \in \mathbb{R}^M} \; \frac{1}{2} w^\top \hat{\Sigma}_t w - \lambda \, \tilde{a}_t^\top w + \eta \|w - \pi\|_2^2 + \gamma_{\text{turn}} \|w - w_{t-1}\|_1$$
  $$\text{s.t.} \quad \mathbf{1}^\top w = 1, \quad 0 \le w_i \le w_{\max}, \quad \left|\hat{\beta}_t^\top w\right| \le \beta_{\max}.$$
Here $w_{\max} = 0.25$ prevents single-model concentration risk, and $\beta_{\max} = 0.05$ enforces near-zero portfolio market exposure. Rebalancing turnover cost is accounted for explicitly in meta-portfolio returns (`meta_fee_bps` applied to $\frac{1}{2}\|w_t - w_{t-1}\|_1$ on top of each underlying strategy's own `6 bps` fees!).

### Failure Modes and Diagnostics
1. **Replay Fidelity Drift**: If our Python Freqtrade-compatible backtester deviates materially from EP013's published Freqtrade 2026.6 results on 2025-07–2026-12, historical audit numbers could be misaligned. *Diagnostic*: Compute exact daily return correlation, Sharpe correlation, and rank correlation against `EP013_每日盯市净值曲线.csv` for all 16 strategies before running any Stage 1/2 experiment! (If any individual strategy has subtle Freqtrade edge-case drift, debug until correlation is high, AND report exact fidelity metrics transparently in the paper!)
2. **Hyperparameter Overfitting in RAMA itself**: Tuning $(\tau, \lambda, \eta, \beta_{\max})$ on OOS would violate scientific integrity. *Mitigation*: Fix all hyperparameters **by principled defaults / nested walk-forward CV strictly inside 2021–2025 development data**, freeze them once, and run a full **sensitivity grid** reported transparently in the paper.
3. **Small Pool Size ($M=16$) Statistical Power**: With $M=16$ models, rank correlations can have wide confidence intervals. *Mitigation*: Supplement strategy-level tests with **stationary block bootstrap** (Politis & Romano 1994, 5,000 resamples), **Ledoit-Wolf Sharpe difference test (2008)**, **Hansen's SPA test (2005)**, and **3 distinct OOS benchmarks** (Primary Crypto OOS, Unseen 20-Coin Crypto Universe, and Cross-Asset 20 US ETFs).

### Novelty and Elegance Argument
- **Closest prior work**: (a) Bailey & López de Prado (2014, 2017) DSR/PBO for single-strategy multiple testing; (b) López de Prado (2016) HRP and DeMiguel et al. (2009) `1/N` for diversification; (c) FINSABER (2025), StockBench (2025), and R&D-Agent-Quant (2025) for LLM trading evaluation/generation.
- **Exact differentiation**: Prior LLM-trading studies stop at *generating* strategies or *documenting* OOS failure; classical quant statistics stop at *pass/fail diagnostics* without coupling them to de-crowded portfolio construction. RAMA bridges both with a minimal convex formulation specifically addressing the empirical failure triad of LLM-authored strategy pools (**Validation-Regime Inversion**, **Hidden Beta Smuggling**, and **Cross-LLM Crowding**).

## Claim-Driven Validation Sketch
- **Claim 1 (Diagnostic Audit)**: Naive validation-Sharpe and single-window DSR fail on LLM strategy pools due to hidden market beta and validation-bull inflation; RAMA's Stage 1 residual-alpha audit score achieves substantially higher rank correlation with OOS risk-adjusted performance across both primary and unseen-universe benchmarks.
- **Claim 2 (Meta-Allocation Performance & Regime Robustness)**: RAMA outperforms all single-strategy selectors (`Top-1 Val`, `Top-3 Val`, `Top-1 DSR`, `Median LLM`) and portfolio baselines (`1/N`, `Min-Variance`, `HRP`, `Online Hedge/Exp-Weights`) in OOS Sharpe, Calmar, and Max Drawdown across: (a) EP013 Sealed Crypto OOS (`2025-07–2026-12` + 4 sub-regimes), (b) Unseen 20-Coin Crypto Universe (`2023-07–2026-12`, multi-regime Bull/Bear/Sideways), and (c) Cross-Asset 20 US ETFs (`2019–2026`), remaining robust under 6–30 bps cost stress.
- **Claim 3 (Parsimony & Necessity via Ablation)**: Deleting any pillar of RAMA (`w/o Audit Prior`, `w/o De-Crowding`, `w/o Beta-Constraint`, `Static vs Online`) degrades risk-adjusted OOS performance or tail risk, confirming every term is load-bearing and no extra complexity is needed.

## Compute & Timeline Estimate
- **Hardware**: Apple M2 (16 GB RAM), CPU-only.
- **Data Download**: ~3 minutes (Binance Vision S3 monthly zips for 40 crypto pairs + `yfinance` for 20 US ETFs).
- **Full Strategy Replay & Verification**: ~5–15 minutes vectorized/event-driven Python replay across all 17 strategies × 3 datasets.
- **Experiments, Ablations, Cost Sweeps & 5,000-Bootstrap Statistical Tests**: ~5 minutes.
