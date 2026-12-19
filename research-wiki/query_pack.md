# Research Wiki Query Pack

_Auto-generated. Do not edit._

## Project Direction
**Problem**

Frontier LLM coding agents (from OpenAI, Anthropic, and Google) can now autonomously design, code, tune, and validate complete quantitative trading strategies inside realistic backtesting harnesses. In the open-source **EP013 Sixteen-LLM Quant Benchmark**, 16 frontier models independently developed long-short perpetual-futures strategies over a fixed 20-cryptocurrency universe under identical rules (`1x` leverage, `0.06%` taker fee per side, causal `shift(1)` guard, unified `EP004ValidLoss` objective, strict train `2021-01–2024-06` and validation `2024-07–2025-06` split).

When evaluated out-of-sample (`2025-07-01` to `2026-12-01`), **11 of 16 models lost money**, and our initial audit reveals three severe structural pathologies:
1. **Validation-Sharpe Inversion**: Reproduced validation Sharpe (and `EP004ValidLoss`) correlates *negatively* with OOS mark-to-market Sharpe ($\rho = -0.500, p = 0.049$). Selecting Top-1 validation Sharpe picks the single worst OOS strategy (`-32.23%`, max drawdown `42.61%`).
2. **Hidden Exposure & Validation-Bull Inflation**: The validation-minus-train Sharpe gap correlates strongly negatively with OOS Sharpe ($\rho = -0.644, p = 0.007$), and net market exposure/beta correlates at $\rho = -0.771$ ($p = 0.0005$). Standard Deflated Sharpe Ratio (DSR) alone ignores directional beta and regime asymmetry, yielding only $\rho = +0.144$ ($p = 0.594$) and losing money as a selector (`-2.18%`).
3. **Cross-LLM Strategy Crowding**: Across 16 supposedly independent models from 3 competing vendors, the effective number of independent strategies (participation ratio) is only $N_{\text{eff}} = 4.94$ (top 3 PCs explain 68.3% of variance; pairwise correlations up to `0.804`). Consequently, naive `1/N` equal-weight allocation still loses `-7.86%` (Sharpe `-0.521`).

**Constraints**

- **Hardware**: Apple M2 (16 GB RAM, CPU-only). All backtesting, statistical testing, and convex optimization must run deterministically and reproducibly on CPU in minutes.
- **Zero Data Leakage**: All strategy replays must honor causal `shift(1)` execution; all meta-selection parameters, audit scores, covariance estimates, and regime filters at time $t$ must depend strictly on information $\le t-1$.
- **Multi-Regime & Cross-Market Rigor**: Never rely solely on one single 17-month bear window. Evaluate on:
  1. **Primary Sealed OOS**: EP013 20-coin universe (`2025-07-01` to `2026-12-01`), decomposed by market sub-regimes (rally, crash, recovery, drawdown) and cross-verified against official EP013 Freqtrade equity curves;
  2. **Unseen-Universe Multi-Regime OOS**: 20 completely unseen Binance USDT-M perpetual futures spanning full bull, sideways, and bear cycles (`2023-07` to `2026-12`);
  3. **Cross-Asset OOS**: 20 liquid US Sector/Macro ETFs (`2019` to `2026`) testing transfer across asset classes;
  4. **Transaction-Cost Stress Test**: 6, 12, 20, and 30 bps per side.
- **Deliverable**: English academic paper in official CVPR 2026 LaTeX format (8-page body limit excluding references), verified under ARIS `assurance: submission` with independent cross-family review (`claude-opus-5-5`), plus a clean, reproducible public GitHub repository.

**Non-goals**

- We do **not** claim to discover a guaranteed real-money trading edge or give financial advice.
- We do **not** re-run 16 proprietary LLM APIs from scratch at large cost; we reuse the 17 publicly frozen, reproducible EP013 strategy submissions as our realistic LLM strategy pool.
## Key Papers (12 total)
- [paper:bailey2014_deflated_sharpe_ratio] The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality: Corrects Sharpe ratio for selection bias across multiple backtest trials and non-normal return moments.
- [paper:bailey2017_probability_backtest_overfitting] The Probability of Backtest Overfitting: Uses Combinatorially Symmetric Cross-Validation (CSCV) to estimate the probability that IS-optimal strategies underperform OOS.
- [paper:chen2025_stockbench_can_llm] StockBench: Can LLM Agents Trade Stocks Profitably In Real-world Markets?: StockBench evaluates LLM trading agents in contamination-free environments and finds most fail to beat passive buy-and-hold.
- [paper:demiguel2009_optimal_versus_naive] Optimal Versus Naive Diversification: How Inefficient is the 1/N Portfolio Strategy?: Naive 1/N diversification outperforms sample mean-variance optimization out of sample due to estimation error.
- [paper:hansen2005_test_superior_predictive] A Test for Superior Predictive Ability: Improves White's Reality Check against irrelevant poor models for multiple-hypothesis trading rule evaluation.
- [paper:ledoit2004_honey_shrunk_sample] Honey, I Shrunk the Sample Covariance Matrix: Linear shrinkage of sample covariance toward a structured target reduces estimation error in portfolio optimization.
- [paper:ledoit2008_robust_performance_hypothesis] Robust performance hypothesis testing with the Sharpe ratio: Studentized circular block bootstrap test for comparing Sharpe ratios under autocorrelation and fat tails.
- [paper:li2025_can_llmbased_financial] Can LLM-based Financial Investing Strategies Outperform the Market in Long Run?: FINSABER shows LLM-based investing strategies degrade significantly under long-horizon unbiased backtesting acr
