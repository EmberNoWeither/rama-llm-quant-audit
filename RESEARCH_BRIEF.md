# Research Brief

## Problem Statement & Context
Frontier LLM coding agents (from OpenAI, Anthropic, and Google) can now autonomously design, code, tune, and validate complete quantitative trading strategies inside realistic backtesting harnesses. In the open-source **EP013 Sixteen-LLM Quant Benchmark**, 16 frontier models independently developed long-short perpetual-futures strategies over a fixed 20-cryptocurrency universe under identical rules (`1x` leverage, `0.06%` taker fee per side, causal `shift(1)` guard, unified `EP004ValidLoss` objective, strict train `2021-01–2024-06` and validation `2024-07–2025-06` split).

When evaluated out-of-sample (`2025-07-01` to `2026-12-01`), **11 of 16 models lost money**, and our initial audit reveals three severe structural pathologies:
1. **Validation-Sharpe Inversion**: Reproduced validation Sharpe (and `EP004ValidLoss`) correlates *negatively* with OOS mark-to-market Sharpe ($\rho = -0.500, p = 0.049$). Selecting Top-1 validation Sharpe picks the single worst OOS strategy (`-32.23%`, max drawdown `42.61%`).
2. **Hidden Exposure & Validation-Bull Inflation**: The validation-minus-train Sharpe gap correlates strongly negatively with OOS Sharpe ($\rho = -0.644, p = 0.007$), and net market exposure/beta correlates at $\rho = -0.771$ ($p = 0.0005$). Standard Deflated Sharpe Ratio (DSR) alone ignores directional beta and regime asymmetry, yielding only $\rho = +0.144$ ($p = 0.594$) and losing money as a selector (`-2.18%`).
3. **Cross-LLM Strategy Crowding**: Across 16 supposedly independent models from 3 competing vendors, the effective number of independent strategies (participation ratio) is only $N_{\text{eff}} = 4.94$ (top 3 PCs explain 68.3% of variance; pairwise correlations up to `0.804`). Consequently, naive `1/N` equal-weight allocation still loses `-7.86%` (Sharpe `-0.521`).

## Research Goal
Develop and rigorously evaluate a **strictly causal, model-agnostic Overfitting Audit & Regime-Robust Meta-Allocation framework (RAMA)** that audits a pool of frozen LLM-generated trading strategies using only development-period evidence (`TRAIN + VALID` returns, hyperopt trial budgets, and causal market exposure) and constructs a de-crowded, exposure-controlled portfolio that generalizes across unseen market regimes, unseen asset universes, and elevated transaction costs.

## Constraints
- **Hardware**: Apple M2 (16 GB RAM, CPU-only). All backtesting, statistical testing, and convex optimization must run deterministically and reproducibly on CPU in minutes.
- **Zero Data Leakage**: All strategy replays must honor causal `shift(1)` execution; all meta-selection parameters, audit scores, covariance estimates, and regime filters at time $t$ must depend strictly on information $\le t-1$.
- **Multi-Regime & Cross-Market Rigor**: Never rely solely on one single 17-month bear window. Evaluate on:
  1. **Primary Sealed OOS**: EP013 20-coin universe (`2025-07-01` to `2026-12-01`), decomposed by market sub-regimes (rally, crash, recovery, drawdown) and cross-verified against official EP013 Freqtrade equity curves;
  2. **Unseen-Universe Multi-Regime OOS**: 20 completely unseen Binance USDT-M perpetual futures spanning full bull, sideways, and bear cycles (`2023-07` to `2026-12`);
  3. **Cross-Asset OOS**: 20 liquid US Sector/Macro ETFs (`2019` to `2026`) testing transfer across asset classes;
  4. **Transaction-Cost Stress Test**: 6, 12, 20, and 30 bps per side.
- **Deliverable**: English academic paper in official CVPR 2026 LaTeX format (8-page body limit excluding references), verified under ARIS `assurance: submission` with independent cross-family review (`claude-opus-5-5`), plus a clean, reproducible public GitHub repository.

## Non-Goals
- We do **not** claim to discover a guaranteed real-money trading edge or give financial advice.
- We do **not** re-run 16 proprietary LLM APIs from scratch at large cost; we reuse the 17 publicly frozen, reproducible EP013 strategy submissions as our realistic LLM strategy pool.
