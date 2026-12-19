# Round 2 Re-Evaluation — RAMA

## 1. Re-scored Dimensions

| Dimension (weight) | R1 | R2 | Note |
|---|---:|---:|---|
| Problem Fidelity (15%) | 8 | 8.5 | T₀ boundary, terminology, one primary endpoint all fixed. |
| Method Specificity (25%) | 6 | 7.5 | DSR now dimensionally correct (daily SR, Pearson kurtosis, per-period SR₀); QP in one unit; soft β penalty. |
| Contribution Quality (25%) | 6 | 7 | Multiplicative pool-independent prior + 2-term QP is the minimal coupling; still classical parts. |
| Frontier Leverage (15%) | 8 | 8 | 16 frozen LLM strategies + trial logs, now used without leakage. |
| Feasibility (10%) | 6 | 9 | Harness fact: replay in <15 s, median daily r = 0.9969, Sharpe ρ = 0.9824 — both pre-registered gates pass. |
| Validation Focus (5%) | 5 | 8 | Single primary endpoint; 6 ablations; strong baselines; vendor-clustered tests. |
| Venue Readiness (5%) | 4 | 6.5 | Cleaner, but the core contribution remains "classical DSR × block-stability + QP". |

**Weighted OVERALL: 7.7 / 10** (was 6.45).

## 2. Anchor & Critique Resolution

**Problem anchor: preserved.** Same bottleneck (validation-Sharpe inversion, hidden beta, crowding), same must-solve claim; no drift.

- **C1 — RESOLVED.** Immutable T₀ = 2025-07-01; all audit statistics and frozen hyperparameters < T₀; all primary/secondary reports ≥ T₀. US ETFs (overlap + no funding series) correctly dropped; unseen-coin walk-forward uses only <Y for its prior. Correct.
- **C2 — RESOLVED.** Per-period SR, Pearson γ₄ with (γ₄−1)/4, per-period σ_trials, max(·, ε) guard; calibration vs EP013's published DSR column and K-sensitivity retained. The TPE non-i.i.d. caveat is stated honestly.
- **C3 — RESOLVED.** Hard β-constraint replaced by κ_β σ²_m (βᵀw)² — always feasible, and the prior feasibility arithmetic (only 4 negative-β names) no longer binds.
- **C4 — RESOLVED (one nit).** Everything is scaled by σ̄²_t in annualized variance units; double-anchoring removed. Nit: c_turn‖Δw‖₁ remains in weight units, so "every term in annualized variance units" is not literally true — state it as a cost proxy.
- **C5 — RESOLVED, with evidence.** Dual dev + OOS fidelity gate is pre-registered and the numbers (median r 0.9969, Sharpe ρ 0.9824) clear both thresholds; primary OOS runs on the official published daily MTM CSV (zero simulator drift). 
- **C6 — RESOLVED.** One pre-specified endpoint (OOS MTM Sharpe on ep013_20, ≥T₀), LW-2008 bootstrap + vendor-clustered permutations, bootstrap CIs, inversion claims softened.

## 3. Residual (non-blocking) concerns
1. `exp(−|ΔSR|/2)` in S_reg and the 50% β-shrinkage / 180-day window are un-tuned constants — report one-point sensitivity; they do not need CV but should be named as assumptions.
2. Multiplicative a_i = DSR_α·S_reg is itself a weighting choice; justify briefly (both are probabilities in [0,1], so the product is the natural "joint plausibility").
3. Walk-forward year 2023 on unseen universes has ≤ 2 years of pre-year data for a DSR — note the short-history caveat.
4. M=16 still caps statistical power; the pre-specified single endpoint plus CIs is the correct response, not a blocker.

## 4. Verdict

**READY.** All six Round-1 critiques are cleanly and substantively resolved; simplification requests were executed (2 pillars, one anchor, soft β penalty, no online tilt, no US ETFs); the replay feasibility claim is now empirically verified. No substantive blocker remains — the small residual items are execution notes, not design changes.