# Paper Plan: Auditing the Backtest Mirage (CVPR 2026 LaTeX Template)

## Target Format & Page Budget
- **Template**: Official CVPR 2026 LaTeX kit (`cvpr.sty` with `[pagenumbers]`, two-column, `ieeenat_fullname.bst`, compiled via `tectonic`).
- **Main Body Limit**: Strictly $\le 8.0$ pages excluding References and Supplementary Material.
  - Page 1: Title, Abstract, Section 1 (Introduction), Figure 1 (`fig1_framework.pdf`).
  - Page 2: Section 1 end, Section 2 (Related Work), Section 3 start.
  - Page 3: Section 3 (Forensics & Dual-Period Fidelity), Figure 2 (`fig2_forensics.pdf`), Table 1.
  - Page 4: Section 4 (RAMA Method + Propositions 1 & 2 + proof sketches).
  - Page 5: Section 5.1–5.2 (Setup + Primary Official EP013 OOS), Table 2, Figure 3 (`fig3_equity_and_leakage.pdf`).
  - Page 6: Section 5.3–5.4 (40 Disjoint Unseen Contracts + Cost Stress), Table 3, Figure 4 (`fig4_generalization_and_cost.pdf`).
  - Page 7: Section 5.5 (Ablations, Leakage Telemetry & Candid Component Dissection), Table 4.
  - Page 8: Section 5.5 wrap-up, Section 6 (Limitations and Conclusion).
  - Pages 9+: References, followed by Supplementary Material (`sec/X_suppl.tex`: Appendix A Full Proofs of Propositions 1–2; Appendix B Complete 16-Strategy Audit & Fidelity Table; Appendix C One-Point Sensitivity & Sub-Regime Breakdown).

## Claims-Evidence Traceability Matrix
| Claim | Source Artifact (Verbatim Keys) |
|---|---|
| Dual-period replay fidelity PASS (median $r=0.9969$, mean $r=0.9806$, OOS SR $\rho=0.9824$, Dev train SR $\rho=0.9206, p=4.32\times 10^{-7}$) | `results/b0_fidelity_and_dsr_calibration.json` |
| Failure triad: val SR $\rho=-0.5000$ ($p_{\text{asymp}}=0.0486$, $p_{\text{vperm}}=0.1120$); val$-$train $\rho=-0.6441$ ($p_{\text{vperm}}=0.0040$); $\hat{\beta}_{\text{dev}}$ persistence $\rho=0.8704$ ($p=1.16\times 10^{-5}$) & vs OOS SR $\rho=-0.6794$ ($p_{\text{vperm}}=0.0054$); raw DSR $\rho=0.1441$; CSCV PBO `78.57%` raw / `92.86%` resid; crowding $N_{\text{eff}}=4.94/16$, PC1–3 `68.33%`, cross-vendor corr `0.2627` vs within-vendor `0.2357` | `results/b1_forensics_audit.json`, `results/b1_strategy_audit_table.csv` |
| Stage 1 audit diagnostics: $\text{DSR}_\alpha$ $\rho=0.5706$ ($p_{\text{vperm}}=0.0112$), $S_{\text{reg}}$ $\rho=0.7647$ ($p_{\text{vperm}}=0.0034$), composite $a_i$ $\rho=0.6176$ ($p_{\text{vperm}}=0.0038$) | `results/b1_forensics_audit.json` |
| Primary EP013 OOS: `RAMA_Full` `+9.07%`, SR `+0.792`, Sortino `+1.389`, Calmar `+1.095`, MDD `5.76%`, $\beta=+0.030$; LW-2008 significant vs `Top1_Val`, `Top3_Val`, `1/N`, `Online_Hedge`, marginal vs `HRP`, non-sig vs `MinVar` ($p_{2s}=0.9372$); SPA vs `1/N` `2.1464 (p=0.0778)`, vs Zero `1.1159 (p=0.3221)`; `Oracle_Best_Single` `+14.99%` (SR `+1.302`) | `results/b2_primary_oos.json` |
| Unseen universes (40 disjoint perps): post-$T_0$ `unseen_a_20` `+54.21%` (SR `+1.940`, LW vs `1/N` $p_{1s}=0.0144$), `unseen_b_20` `-13.26%` (SR `-1.136`, #1 among multi-strategy allocators); expanding WF 2024–26 `unseen_a_20` `+65.28%` (SR `+1.323`, $p_{1s}=0.0028$), `unseen_b_20` `-18.88%` (SR `-0.640`) | `results/b3_unseen_universes.json` |
| Cost stress: `RAMA_Full` #1 among 7 standard baselines at 12/20/30 bps; zero-Sharpe break-even `17.03 bps` (`MinVar 16.75`, `Abl_NoAudit 19.38`) | `results/b4_cost_stress.json` |
| Propositions 1–2 & leakage telemetry: $\max\pi=0.6792 > 0.25$; $L_2$ leaks `41.51%` initial (`43.69%` OOS mean) into 12 low-audit losers (mean OOS SR `-0.4320`); KL cuts leakage to `17.45%` initial (`25.34%` OOS mean; `0.01%`/`0.12%` on worst 5, mean OOS SR `-0.8020`) and lifts SR `+0.578 -> +0.792` | `results/b5_ablations_and_sensitivity.json` |
| Candid component dissection: `Abl_NoAudit` ($\eta=0$) beats `RAMA_Full` on EP013 SR (`0.879` vs `0.792`) and `unseen_a_20` (`2.028` vs `1.940`) via lower vol (`5.73%` vs `8.13%`), while `RAMA_Full` wins EP013 return/Calmar, `unseen_a_20` return, leakage suppression, and `unseen_b_20` crash SR (`-1.136` vs `-1.715`); uncapped `Audit_Prior_Only` dominates raw SR (`+1.121`, `+2.061`, `-0.592`) via `67.92%` single-agent concentration; 48/48 grid positive `[0.5525, 0.9304]`; 10/10 one-point `[0.6956, 0.8377]` | `results/b5_ablations_and_sensitivity.json`, `results/b3_unseen_universes.json`, `results/b4_cost_stress.json` |
