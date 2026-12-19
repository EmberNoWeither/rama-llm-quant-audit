# ARIS Independent Cross-Family Audit — Layer 1 (`/experiment-audit`) + Workflow 2 (`/auto-review-loop`) — 2026-12-19

## Part A — `/experiment-audit` (Code & Data Integrity)

**1. Look-ahead / leakage — PASS.** `compute_exante_audit` enforces `df.index.max() < t0_cutoff` (src/rama.py L62‑64). In `simulate_meta_portfolio`, every rebalance reads only `df_all.loc[df_all.index < dt]` (L374): LW covariance, rolling beta, `beta_dev`, `mkt_var_ann` all precede `dt`; weights chosen at `dt` score `r_today` (L454‑458); `Online_Hedge` updates only after observing `r_today` (L460‑463). No future-information path found. Two residual risks to close: (i) the "3-year expanding walk-forward 2024–2026" overlaps the dev window (2021‑01..2025‑06) from which `prior_pi` is computed — confirm the prior is recomputed causally per step (and 2024–25H1 is not scored with a prior fitted on those same days); (ii) block Sharpe imputes missing returns as zero via `.fillna(0.0)` (L119).

**2. Verbatim consistency — WARN, 4 mismatches.**
- Narrative "Hansen SPA vs Zero: stat=1.120, p=0.3203" → JSON is **1.1159 / 0.3221**.
- Hyperparameter grid claimed Sharpe `[0.55, 0.99]` → actual max **0.9304** (min 0.5525 ✓).
- One-point sensitivity claimed `[0.70, 0.84]` → actual min **0.6956** (`div_scale=4.0`).
- **"Ranks #1 among all portfolio allocators on both post-T₀ zero-shot" is false against the JSON.** `unseen_a_20`: `Audit_Prior_Only` 2.061 and `Abl_NoAudit` 2.028 > RAMA 1.940; `unseen_b_20`: `Top1_DSR` −0.980, `Top1_Val` −1.389, `Audit_Prior_Only` −0.592 > RAMA −1.136. Expanding 2024–26 `unseen_b`: `Top1_Val` 0.545, `Top1_DSR` 0.593 > RAMA −0.640. The rank-1 claim survives only vs. the named allocators (MinVar/HRP/1N/Hedge) on primary B2 and on `unseen_a_20` — reword to "best among the seven portfolio baselines".
- Numbers not present in the supplied JSONs: 41.50% / 17.45% leakage, 12 losers' mean OOS Sharpe −0.432, "0.00% to 5 worst", max π=0.679, β-persistence p=1.16e‑5, cost break-even 16–17 bps (b4 not read). Each must cite its key.

**3. Selective reporting — the largest issue.** `Abl_NoAudit` (η=0) has **Sharpe 0.8795 vs RAMA_Full 0.7923** on primary B2 and 2.028 vs 1.940 on `unseen_a_20` — the audit anchor *lowers* Sharpe. RAMA wins on total return (9.07 vs 7.17), Calmar (1.096 vs 1.059), and on `unseen_b` (−1.136 vs −1.715); but Sortino on primary favors NoAudit (1.463 vs 1.389). The ablation paragraph quotes only L2→KL (0.578→0.792) and hides this reversal. Also unreported: `Sens_M17` 0.998, `RAMA_CashAllowed` 1.141 at mean gross weight 0.32. The "Validation-Sharpe Inversion" headline (ρ=−0.500) has asymptotic p=0.0486 but **vendor-clustered p=0.112, CI includes 0**; only the val−train gap (ρ=−0.644) is cluster-robust. R3 "#1" holds by total return only (Sharpe: MinVar 2.052 > RAMA 1.970). Cell-level checks otherwise replicate: B0 gates (0.9969/0.9806/0.9824/0.9206), B1 ρ's, crowding N_eff 4.94 / PC1–3 68.33%, all B2 headline metrics, LW p's, and B5 ablations all match.

**4. Scope.** M=16 power limitation is stated honestly (p₂ₛ=0.937 vs MinVar; SPA 0.078/0.322), but `Oracle_Best_Single` (1.302) should be quoted to bound the claim. Default config (τ=2, κ=2, η=1) is exactly one grid point — confirm it was frozen ex-ante, not picked from the OOS grid.

```json
{"audit_skill": "experiment-audit", "verdict": "WARN", "reason_code": "SELECTIVE_ABLATION_AND_OVERCLAIM", "summary": "No look-ahead/leakage found: audit and simulator are strictly causal. But Abl_NoAudit (Sharpe 0.8795) beats RAMA_Full (0.7923) on primary OOS and on unseen_a_20 (2.028 vs 1.940) and is omitted from the narrative; '#1 among all allocators' is false in raw JSON on unseen_a_20 and unseen_b_20; four numeric misquotes (SPA-zero 1.120/0.3203 vs 1.1159/0.3221; grid max 0.99 vs 0.9304; sensitivity min 0.70 vs 0.6956); several claimed leakage/π figures are not in the supplied JSON; validation-Sharpe inversion is not vendor-cluster robust (p=0.112)."}
```

## Part B — `/auto-review-loop` (Top-Venue Standard)

**Score: 6.5 / 10** (ICAIF shortlist; NeurIPS/KDD borderline without fixes).

**Strongest aspects.** (a) Split-gate replication of an external benchmark (r=0.9969, Spearman 0.98/0.92) and a clean causal audit/simulator; (b) the β-residualized audit design is conceptually sharp — ex-ante β predicts OOS collapse (ρ=−0.679) and the DSR gate genuinely improves ranking (0.144→0.571); (c) crowding forensics (N_eff 4.94) motivate de-crowding; (d) breadth: 2 unseen universes, 3-yr walk-forward, cost stress, 48-pt grid, 10 one-point checks, and unusually candid negative results (unseen_b collapse, cost ceiling, Audit_Prior_Only trade-off).

**Must fix before writing.**
1. Rewrite the ablation claim: the central "audit prior helps" story is contradicted on Sharpe by `Abl_NoAudit`; reframe to tail/regime risk and drawdown (unseen_b, Calmar), or run one confirmatory pre-specified test.
2. Delete/correct the "#1 among all allocators" sentences for unseen_a_20/unseen_b_20 and expanding-WF unseen_b; state the exact comparator list.
3. Fix numeric mismatches (SPA-zero, grid max, sensitivity min) and attach a JSON key to every leakage/π/break-even figure; reconcile the reproducibility table in `paper/` against `results/` one-to-one.
4. Proposition 1 (KL vs L2 Hessian match) and Proposition 2 (additive leakage bound) must carry formal statements, assumptions on π and w_max, and proofs — and the 41.50%→17.45% leakage figures must live in a results JSON, not narrative.
5. `Audit_Prior_Only` framing: say plainly it dominates RAMA on raw Sharpe in all three universes when uncapped; justify the 25% cap as an institutional constraint, not a performance claim.
6. Statistical honesty: report vendor-clustered p for the ρ=−0.500 inversion; call out that paired LW significance exists only vs. Top1/Top3 Val, 1/N, Online Hedge; show Oracle gap; pre-register τ, κ, η.
7. Confirm walk-forward causality (no overlap-fitted prior) and explain `fillna(0.0)`.

**Decision: `NEEDS_MORE_EXPERIMENTS`** — specifically: a confirmatory, pre-registered ablation re-framing plus the walk-forward causality check. The workload is modest (most fixes are reporting), but the current text cannot be written as-is: the headline ablation and rank claims are contradicted by the raw JSON.