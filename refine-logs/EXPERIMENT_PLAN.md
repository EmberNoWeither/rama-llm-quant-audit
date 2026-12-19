# Experiment Plan

**Problem**: Ex-ante overfitting auditing and regime-robust meta-allocation over pools of frozen LLM-generated quantitative trading strategies.
**Method Thesis**: Combining a pool-independent, beta-residualized ex-ante overfitting audit prior ($a_i = \text{DSR}_{\alpha,i} \cdot S_{\text{reg},i}$) with a scale-unified, soft-beta-averse de-crowding convex QP (RAMA) mitigates validation-Sharpe inversion, hidden market beta, and cross-LLM strategy crowding strictly using pre-$T_0$ data.
**Date**: 2026-12-19

## Claim Map
| Claim | Why It Matters | Minimum Convincing Evidence | Linked Blocks |
|---|---|---|---|
| C1 (Overfitting Forensics & Audit) | Explains *why* LLM strategy pools collapse OOS despite causal guards | Quantified validation-Sharpe inversion, ex-ante beta persistence, crowding ($N_{\text{eff}}$), CSCV/PBO, and audit rank correlation with bootstrap CIs + vendor-clustered permutations | B0, B1 |
| C2 (RAMA Meta-Allocation & Generalization) | Proves the parsimonious audit-to-QP coupling beats baselines without over-engineering | Pre-specified primary endpoint (OOS MTM Sharpe on `ep013_20`, $\ge T_0$) + LW-2008 & SPA tests + transfer to `unseen_a_20` & `unseen_b_20` ($\ge T_0$ & expanding walk-forward) + 6–30 bps cost stress | B2, B3, B4 |
| C3 (Parsimony & Necessity) | Rules out "bag of heuristics" / "just a beta hedge" anti-claims | 6-variant deletion ablation + hyperparameter/assumption sensitivity grid (divergence scale, $\beta$ shrinkage, window, $K_i$ definition, additive vs multiplicative prior) | B5 |

## Experiment Blocks
- **B0 — Dual-Period Replay Fidelity & DSR Calibration (Prerequisite, MUST-RUN)**:
  - Verify pure-Python Freqtrade-compatible backtester on `ep013_20` OOS (`2025-07–2026-11`, median $r \ge 0.95$, Sharpe $\rho \ge 0.90$) and development period (`2021-01–2024-06` Train Sharpe $\rho \ge 0.90$). Calibrate DSR helper against EP013's published `dsr` / `dsr_luck_baseline_sr0`.
- **B1 — Ex-Ante Overfitting & Crowding Forensics (Main Paper, MUST-RUN)**:
  - Compute full development-period ($< T_0$) diagnostics across $M=16$ strategies: raw Val Sharpe, Train Sharpe, `EP004ValidLoss`, raw DSR, $\text{DSR}_\alpha$, 9-block stability $S_{\text{reg}}$, RAMA audit score $a_i$, dev Beta, hyperopt trials $K_i$, CSCV/PBO, and return-correlation crowding ($N_{\text{eff}}$, PCA spectrum, vendor clustering). Report Spearman/Kendall correlations with held-out OOS MTM Sharpe with 5,000-resample bootstrap 95% CIs and vendor-clustered permutation p-values.
- **B2 — Primary Held-Out OOS Evaluation (`ep013_20`, $\ge T_0 = \text{2025-07-01}$, Main Paper, MUST-RUN)**:
  - Evaluated directly on EP013 official published daily MTM returns (zero simulator drift) AND cross-checked on replayed curves.
  - Baselines: `Market (20-Coin EW)`, `Top-1 Val`, `Top-3 Val`, `Top-1 DSR`, `Median LLM`, `1/N Equal-Weight`, `Ledoit-Wolf MinVar`, `HRP (Lopez de Prado 2016)`, `Online Exp-Weights (Hedge)`, `Oracle Best Single (reference ceiling)`.
  - Pre-specified primary metric: Annualized MTM Sharpe (LW-2008 bootstrap p-value vs `1/N` & `Top-1 Val`, Hansen SPA test). Secondary metrics: Total/Ann Return, Max Drawdown, Calmar, Sortino, Realized Beta, Turnover, plus 4 internal market sub-regimes (Rally, Crash, Recovery, Drawdown).
- **B3 — Cross-Universe Transfer & Multi-Regime Walk-Forward (Main Paper, MUST-RUN)**:
  - Strictly post-$T_0$ (`2025-07–2026-11`) zero-shot transfer of the 16 frozen strategies + frozen EP013 audit prior $\pi$ to `unseen_a_20` and `unseen_b_20` (40 completely unseen perpetual futures contracts with real funding rates).
  - Strictly expanding multi-year walk-forward (`2024–2026`, $\ge 2$ years pre-year history, spanning 2024 Bull, 2025 Mixed, 2026 Bear!) on `unseen_a_20` and `unseen_b_20` where audit priors are recomputed strictly from years $< Y$.
- **B4 — Transaction-Cost Stress Test (Main Paper, MUST-RUN)**:
  - Evaluate RAMA and baselines on `ep013_20` post-$T_0$ across `6, 12, 20, 30 bps` per-side fees (on top of underlying strategy fees + meta-rebalancing fees).
- **B5 — Ablations, Robustness & Failure Analysis (Main Paper + Appendix, MUST-RUN)**:
  - Deletion ablations: `RAMA (Full)`, `Audit-Prior Only` ($\pi$ directly), `w/o Audit` ($\eta=0$), `w/o Beta-Penalty` ($\kappa_\beta=0$), `w/o De-Crowding` (diagonal $\hat{\Sigma}_t$), `w/o DSR` ($S_{\text{reg}}$ only), `w/o Block-Stability` ($\text{DSR}_\alpha$ only), `RAMA + Cash Residual` ($\sum w_i \le 1$).
  - Hyperparameter sensitivity grid over $(\tau, \kappa_\beta, \eta)$, plus one-point sensitivity for divergence scale, $\beta$-shrinkage, rolling half-life, trial-count definition $K_i$, additive vs multiplicative prior, and inclusion of `gpt_6_3_astra_run2` ($M=17$).

## Run Order & Milestones
| Milestone | Goal | Decision Gate |
|---|---|---|
| M0 | Data fetch (`ep013_20`, `unseen_a_20`, `unseen_b_20`) + B0 replay fidelity | Median daily $r \ge 0.95$, Sharpe $\rho \ge 0.90$ (PASSED: $0.9969$, $0.9824$) |
| M1 | Nested CV inside $\mathcal{D}$ ($< T_0$) to freeze RAMA hyperparameters; implement `src/rama.py` & baselines | Pass independent `claude-opus-5-5` code/leakage review BEFORE running OOS |
| M2 | Run B1–B5 full experimental suite & save canonical JSON/CSV results | Zero errors, all results saved cleanly under `results/` |
| M3 | Independent `/experiment-audit` by `claude-opus-5-5` (fresh session, read-only code+results inspection) | Verdict `PASS` or `WARN` (zero leakage/fabrication flags) |
