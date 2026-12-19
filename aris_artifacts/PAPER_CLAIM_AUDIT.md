## `/paper-claim-audit` — Independent Cross-Family Audit

**Verdict: PASS** — all material numerical, comparator/ranking, and caveat claims reproduced; one immaterial rounding nit and one presentation nit.

### Discrepancies found
1. **§5.5 item 3 (immaterial rounding).** "`+23.7%` higher `unseen_a_20` return (`+54.21%` vs. `+43.84%`)": exact `54.2063/43.8412 − 1 = +23.64%` → **+23.6%** at 1 d.p. The quoted +23.7% only arises from already-rounded operands (`54.21/43.84 = +23.65%`). Difference 0.06 pp.
2. **Table 4 emphasis (presentation only).** Bold on `RAMA_Full` leakage cells (`17.45/25.34`, `0.01/0.12`) is not the table minimum: uncapped `Audit_Prior_Only` shows `1.71/1.71` and `0.00/0.00`. Values are correct; caption defines no "bold = best" for that column.
3. **Traceability note (not a mismatch).** `Audit_Prior_Only` leakage cells are absent from `b5_ablations_and_sensitivity.json → weight_leakage_diagnostics.by_method`; they reproduce exactly from `b1_strategy_audit_table.csv` (sum of `prior_pi` over the 12 low-audit agents = `0.017105` → 1.71%; worst-5 ≈ 0.00).
4. **Coverage note.** `"unseen_b_post_t0_negative_agents":"15/16"` appears only in the bundle's compact B3 header (attributed to `unseen_b_full_6bps_returns.csv`), not in `b3_unseen_universes.json`; not independently re-read.

### Coverage checklist (all remaining claims matched)
- **Abstract**: every figure traced to b0/b1/b2/b5 (0.9969; 0.9824; 0.9206; −0.644/0.0040; +0.870/1.16e-5; −0.679; 4.94; +0.618; 41.5/43.7; 17.5/25.3; 0.578→0.792; −44.0; 9.07/0.792/1.096) ✓
- **§1**: vendor counts 7/5/4; 11/16 negative & 10 negative-Sharpe; −11.38%/−0.257; Sonnet 2.797 vs −32.23/−1.213/42.61; bullet-3 stats, p₂ₛ ≤ 0.0368 ✓
- **§3 + Table 1**: all 9 diagnostics, CIs, p_asymp, p_vperm; PBO 78.57/92.86%, logit −0.770; 4.04/66.74, 4.94/68.33, 0.8044, 0.2627/0.2357, 0.4044/0.4099; Top1_DSR −2.10/−0.009; p_vperm=0.1120 as non-significant ✓
- **§4**: 0.6792, Δ_ex=0.4292, ν* ≥ 2.86%, ≥34.3% over 12 low-audit; DSRα 0.144→0.571 (0.0112); defaults τ,κβ,η,wmax ✓
- **§5.2 + Table 2 + Fig 3**: all 12 rows, both p-value columns, bold bests/p<0.05; SPA 2.1464/0.0778 & 1.1159/0.3221; 6-bps replay (8.62/0.736 vs 6.26/0.760); R2 "+0.42% only positive" & R3 claims ✓
- **§5.3 + Table 3**: all 44 panel values, bolds, market headers; "ranks first" claims incl. the "capped … multi-strategy" qualifier for unseen_b and the Top1_DSR exception ✓
- **§5.4**: 12/20/30-bps Sharpe/returns; 17.03/16.75/19.38 bps; 48-pt grid [0.5525, 0.9304] median 0.8019; 10-point [0.6956, 0.8377] ✓
- **§5.5 + Table 4**: all ablation rows, leakage, vol, ratios (26.5%, Calmar, unseen_a, 23.7%→see nit 1); Audit_Prior_Only 20 bps +0.445, 67.92%; cash 1.141/1.26; M17 0.998/3.37 ✓
- **§6 + App. B/C**: p2s 0.937, SPA 0.322, K-sensitivity 0.721–0.792; Table all16 (16 rows, all columns, sort order); sub-regime & one-point tables; walk-forward code-overlap caveat stated ✓
- **Bundle↔disk**: `5_experiments.tex`, `b2_primary_oos_table.csv`, `b5_ablations_table.csv`, `b1_forensics_audit.json` match verbatim; compact b0/b3/b4/b5 headers match directly read JSON ✓
- *Not data-verifiable (descriptive only)*: 1× leverage, 6 bps taker, shift(1), 8h funding, replay-gate definitions.

```json
{"audit_skill": "paper-claim-audit", "verdict": "PASS", "reason_code": "ALL_CLAIMS_VERIFIED", "summary": "All numerical claims in the Abstract, Sections 1/3/4/5/6, Tables 1-7 and captions were traced to raw results/ JSON/CSV (b0-b5, nested CV, b1 strategy table) with only one immaterial rounding nit (+23.7% vs exact +23.64% for the unseen_a_20 return uplift) and one presentation nit (Table 4 bold ignores uncapped Audit_Prior_Only's lower leakage), both noted above. Every comparator/ranking claim was checked against exact values, including the 'capped' qualifier on unseen_b_20, and all key nuances (Abl_NoAudit, Audit_Prior_Only, Oracle_Best_Single, p_vperm=0.1120, SPA=1.1159/0.3221, grid [0.5525,0.9304], one-point [0.6956,0.8377], walk-forward code-overlap caveat) are accurately stated. Spot-checked raw files match the bundle verbatim; no fabricated or contradicted values found."}
```