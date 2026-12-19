# Idea Discovery Report

**Direction**: Ex-Ante Overfitting Forensics and Regime-Robust Meta-Allocation for LLM-Generated Quantitative Trading Strategies
**Date**: 2026-12-19
**Pipeline**: research-lit → idea-creator → novelty-check → research-review → research-refine-pipeline (cross-family reviewer: `claude-opus-5-5`)

## Executive Summary
Using the 16 (+1 repeatability control) frozen frontier LLM strategies from EP013 across OpenAI, Anthropic, and Google, our empirical audit uncovers a sharp failure triad: negative rank correlation between reproduced validation Sharpe and held-out OOS Sharpe ($\rho = -0.500, p = 0.049$), persistent ex-ante directional beta ($\rho_{\text{dev,oos}} = +0.870, p = 1.2 \times 10^{-5}$; $\rho_{\text{dev}\beta,\text{OOS SR}} = -0.679, p = 0.0038$), and severe cross-LLM strategy crowding ($N_{\text{eff}} = 4.94$ effective bets out of 16). Following two rounds of independent cross-family review by `claude-opus-5-5` (score `6.45 → 7.70/10`, verdict `READY`, novelty `PROCEED WITH CAUTION`), we lock **RAMA** — an absolute, pool-independent ex-ante overfitting audit prior coupled with a scale-unified, soft-beta-averse de-crowding convex allocator.

## Literature Landscape
All 25 candidate references were verified via `.aris/tools/verify_papers.py` (CrossRef + arXiv APIs, 0.0% hallucination rate) and 12 core papers were ingested into `research-wiki/`.
1. **LLM Quantitative Trading & Evaluation**: Alpha-GPT (Wang et al., 2023), FinMem (Yu et al., 2023), FinCon (Yu et al., 2024), TradingAgents (Xiao et al., 2024), R&D-Agent-Quant (Li et al., 2025), QuantAgent (Xiong et al., 2025), FINSABER (Li et al., 2025), StockBench (Chen et al., 2025), BacktestBench (2026). Recurring gap: prior work generates strategies or documents OOS decay, without solving ex-ante auditing and de-crowded combination of frozen LLM strategy pools.
2. **Backtest Overfitting & Multiple-Testing Statistics**: White's Reality Check (White, 2000), Hansen's SPA test (Hansen, 2005), Deflated Sharpe Ratio (Bailey & López de Prado, 2014), Probability of Backtest Overfitting / CSCV (Bailey et al., 2017), multiple-testing factor thresholds (Harvey, Liu & Zhu, 2016), robust Sharpe hypothesis testing (Ledoit & Wolf, 2008), Stationary Bootstrap (Politis & Romano, 1994).
3. **Diversification & Portfolio Allocation**: Markowitz (1952), Ledoit–Wolf Covariance Shrinkage (Ledoit & Wolf, 2004), `1/N` Naive Diversification (DeMiguel, Garlappi & Uppal, 2009), Hierarchical Risk Parity (López de Prado, 2016), Universal Portfolios & Online Learning (Cover, 1991; Freund & Schapire, 1997; Li & Hoi, 2014).

## Ranked Ideas
1. **🏆 Idea 1 (RECOMMENDED): RAMA — Ex-Ante Overfitting Forensics & Regime-Audited Meta-Allocation**
   - Pilot signal: **STRONG POSITIVE** — verified pure-Python replay matches official EP013 Freqtrade curves at median daily $r = 0.9969$ (mean $0.9806$, Sharpe Spearman $0.9824$), Train Sharpe fidelity $\rho = 0.9206$ ($p = 4.3 \times 10^{-7}$), and ex-ante development beta predicts OOS beta at $\rho = 0.8704$ ($p = 1.2 \times 10^{-5}$).
   - Cross-family review: **7.70 / 10 (`READY`)** by `claude-opus-5-5` (trace `.aris/traces/research-refine/2026-12-19_run04/`).
2. **Idea 2 (ELIMINATED): Ticker-Anonymized LLM Re-Generation Benchmark**
   - Eliminated due to proprietary API cost across 16 frontier models and higher reproducibility barrier for TAs.
3. **Idea 3 (ELIMINATED): Deep / RL Meta-Allocator over LLM Strategies**
   - Eliminated due to severe overfitting risk with $M=16$ candidate strategies and violation of parsimony.

## Novelty Verification
- **Reviewer**: `claude-opus-5-5` (independent `anthropic` family; trace `.aris/traces/research-refine/2026-12-19_run03/`)
- **Verdict**: **`PROCEED WITH CAUTION`**
- **Closest Prior Work**: Bailey & López de Prado (2014, 2017) DSR/PBO; Ledoit & Wolf (2004) shrinkage & López de Prado (2016) HRP; FINSABER (2025) & StockBench (2025).
- **Exact Differentiation**: First study to empirically diagnose the failure triad (validation-regime inversion, persistent ex-ante hidden beta, and cross-LLM crowding) across 16 frozen frontier LLM trading agents from 3 labs, and couple a pool-independent, beta-residualized ex-ante overfitting audit prior directly with a scale-unified, soft-beta-penalized de-crowding convex allocator validated across 60 perpetual futures contracts (EP013 + two disjoint unseen 20-coin universes) strictly post-$T_0$.

## External Critical Review
- **Round 1 (`claude-opus-5-5`, trace `.aris/traces/research-refine/2026-12-19_run03/`)**: Score `6.45/10`, Verdict `REVISE`. Flagged 6 critical issues: temporal overlap across universes (C1), DSR per-period units & Pearson kurtosis (C2), hard beta constraint infeasibility (C3), QP scale mismatch & double anchoring (C4), independent replay fidelity gate (C5), and small-$M$ power / pre-specified primary endpoint (C6).
- **Round 2 (`claude-opus-5-5`, trace `.aris/traces/research-refine/2026-12-19_run04/`)**: Score **`7.70/10`**, Verdict **`READY`**. All 6 critiques (C1–C6) confirmed resolved; Problem Anchor preserved with zero drift.

## Refined Proposal
- Canonical proposal: `refine-logs/FINAL_PROPOSAL.md`
- Experiment plan: `refine-logs/EXPERIMENT_PLAN.md`
- Experiment tracker: `refine-logs/EXPERIMENT_TRACKER.md`
- Research contract: `idea-stage/docs/research_contract.md`
