## ARIS `/kill-argument` — Independent Rejection Memo

### Strongest kill argument (single, not a laundry list)

**The paper's own ablation decomposes RAMA and shows that its advertised audit contribution does not deliver risk-adjusted performance; what does is a vanilla Ledoit–Wolf + soft-beta risk model, and the "leakage" mechanism the theorems target is empirically harmless.**

Concretely, using the paper's numbers on the primary official EP013 window:

| Variant | Sharpe | Δ vs MinVar (0.757) |
|---|---|---|
| Ledoit–Wolf MinVar | +0.757 | — |
| `Abl_NoAudit` (MinVar + soft β, no prior) | **+0.880** | +0.123 |
| `RAMA_Full` (KL + prior) | +0.792 | +0.035 (p₂ₛ = 0.937, n.s.) |
| `Abl_L2_Anchor` (same prior, L2) | +0.578 | −0.179 (worse than no prior) |

So: (i) the entire statistically defensible Sharpe gain comes from the risk model, not the audit; (ii) the audit prior, unless anchored with KL, *destroys* Sharpe (0.578 < 0.757); (iii) with KL it merely recovers MinVar parity (+0.035, indistinguishable); (iv) the same no-audit variant has **53.47%** OOS mean weight in the low-audit "failed" agents yet still achieves +0.880 Sharpe — a direct counterexample to the claim that cap-overflow leakage into failed agents drives OOS losses; (v) the same no-audit variant wins Sharpe on EP013 (+0.880), `unseen_a` post-T₀ (+2.028) and `unseen_a` walk-forward (+1.584). The causal chain "KL suppresses leakage → +0.578 to +0.792" is therefore **confounded by concentration**: KL's gain relative to L2 is mostly a multiplicative tilt onto the top-3 audit agents (GPT-6.2A, Fable 5.2, Neon), two of which happened to be OOS winners. And the entire geometry problem exists only because the authors impose `w_max = 0.25`; the uncapped prior dominates on Sharpe everywhere (+1.121 / +2.061).

### Adjudication of the four probes

**1. `Abl_NoAudit` inversion — partially defended, not fatal.** The paper is unusually candid (ablation item 3, Limitations ¶2) and the broad trade-off story is coherent: audit ⇒ return/Calmar/crash tilt; risk-only ⇒ Sharpe via vol compression. But the defense is weaker than presented:
- On EP013, `Abl_NoAudit` has **lower MDD (4.72 vs 5.76)** and Calmar within 3.5% (1.059 vs 1.096); the "crash protection" claim is only a Sharpe statement, and on `unseen_b` RAMA's **MDD is worse** (17.69 vs 16.22). Calling it "far better crash protection" is misleading.
- No `Abl_NoAudit` row exists in the R2-crash sub-regime table, so the one place the crash defense matters most on the primary benchmark is unverifiable.
- High leakage + high Sharpe is a genuine internal tension with the leakage-as-failure narrative. **Verdict: material weakening, but disclosed and rescuable by reframing the audit as a return/robustness tilt rather than a Sharpe enhancer.**

**2. M=16 / 17-month / p₂ₛ=0.937 — honestly scoped, not fatal.** Limitations ¶1 explicitly states limited power, non-significance vs MinVar, and SPA vs zero p=0.322. The 40-contract transfer is real evidence but **not independent replication**: same 16 frozen strategies, same crypto regime, same 2025–26 window across all three universes (correlated failures). The forensic triad (ΔSR ρ=−0.644, p_vperm=0.004; β persistence ρ=+0.870; N_eff=4.94) survives the power critique and is the paper's most durable contribution. **Contained.**

**3. Propositions — correct but oversold; empirical Sharpe link is confounded.** Prop 1 is a standard result: L2 projection onto a capped simplex gives `clip(π+ν)` with an additive floor; KL I-projection gives the multiplicative tilt `γπ` with support preservation. The additive floor ν* ≥ Δ_ex/(M−|C₀|) is a clean, usable corollary, not new convex analysis. Prop 2's "Hessian match" holds **only at u = 1/M** (trivial algebra), and the "risk-coupled tail bound" is **numerically vacuous**: with G_t ~ 0.3–0.5, M=16, ησ̄²_t ~ 0.25, B_t ~ 30–60, so e^{B_t} ~ 10¹³–10²⁶ — the paper never evaluates it. The leakage telemetry (41.5%→17.5%) is an exact verification of the geometry and is convincing *as geometry*; the 0.578→0.792 Sharpe link is a single realization, has no reported CI, and conflates leakage with concentration. **Incremental theory; survivable because the paper's value is empirical/forensic, not mathematical.**

**4. Remaining overclaims / integrity nits.**
- Conclusion: "transferring across 40 disjoint unseen contracts" while `unseen_b` loses −13.26% (post-T₀) and −18.88% (walk-forward). "Generalizing" should mean ranking preservation, not positive return.
- Abstract reports 0.578→0.792 flat, with no uncertainty, while the paper itself concedes no significance vs MinVar.
- The cap is self-imposed but no `w_max` sensitivity is reported — the geometry's "overflow" magnitude is a direct function of an unablated hyperparameter.
- Minor traceability mismatches: `Median_Single_LLM = −11.38%` vs per-agent table implying −11.80%/−12.10%; `Oracle_Best_Single = +14.99%` vs appendix `+15.05%`. Likely compounding/accounting differences, but they violate the paper's own "trace verbatim" rule and should be reconciled.
- Unsupported leap: "RAMA ranks first among seven baselines" is descriptive and true, but the only *significant* wins are over baselines (validation selectors, 1/N, Hedge) already known to fail; no significance is established for return/Calmar or KL>L2.

### Bottom line

The kill argument lands a serious blow to the **novelty claim** (the audit prior is not the source of risk-adjusted performance and the leakage→loss mechanism is counterexemplified by the paper's own ablation), but it does **not** invalidate the paper as written: every premise is explicitly reported, the forensic benchmark audit and replay-fidelity work stand independently, the propositions are correct (if incremental), and there is a coherent regime-dependent trade-off story. This is a **WARN**: survivable with repositioning (audit = return/crash tilt; state uncertainty; add `Abl_NoAudit` sub-regime and `w_max` sensitivity), not a hidden fatal contradiction.

```json
{"audit_skill": "kill-argument", "verdict": "WARN", "reason_code": "ABLATION_INVERSION_CONTAINED", "summary": "The strongest kill argument is the paper's own ablation inversion: no-audit MinVar+soft-beta beats RAMA_Full on Sharpe (0.880 vs 0.792) and places 53% weight in audited-out losers, showing the audit is not the source of risk-adjusted performance and that leakage is not the failure mechanism, while KL only recovers MinVar parity (p=0.937) and the absolute Sharpe is indistinguishable from zero (SPA p=0.322). This materially undercuts the novelty/mechanism claims and the 'crash protection' framing (MDD is worse on unseen_b), but it is transparently disclosed and bounded, the forensic triad/replay contributions survive, and Prop 1 is correct (though Prop 2's bound is numerically vacuous), so the paper is repositionable rather than disqualified."}
```