# Research Contract (W1 → W1.5 Handoff)

## Active Selected Idea
**RAMA: Ex-Ante Overfitting Forensics and Regime-Audited Meta-Allocation for LLM-Generated Quantitative Trading Strategies**

## Selection Rationale
- Directly attacks the empirically documented failure triad in EP013's 16-LLM strategy pool (validation-Sharpe inversion, persistent ex-ante beta smuggling, cross-LLM crowding).
- Passed two rounds of independent cross-family review (`claude-opus-5-5`, `6.45 → 7.70/10`, `READY`).
- 100% deterministic, CPU-reproducible on Apple M2, zero proprietary runtime API dependency, and verified against official EP013 Freqtrade curves (`median daily r = 0.9969`, `Sharpe rho = 0.9824`).

## Core Claims (Max 2 Primary)
- **C1 (Forensic Audit Claim)**: Standard validation-Sharpe and raw DSR selectors fail on LLM-generated strategy pools due to persistent ex-ante directional beta and validation-bull overfit spikes; RAMA's pool-independent, beta-residualized ex-ante audit score ($a_i = \text{DSR}_{\alpha,i} \cdot S_{\text{reg},i}$) yields substantially improved ex-ante ranking fidelity with held-out OOS risk-adjusted performance.
- **C2 (Meta-Allocation Claim)**: Coupling the ex-ante audit prior $\pi$ with a scale-unified, soft-beta-penalized de-crowding convex QP (RAMA) improves held-out OOS MTM Sharpe (pre-specified primary endpoint on `ep013_20`, $\ge T_0 = \text{2025-07-01}$) and tail risk over single-model selectors and classical portfolio baselines (`Top-1 Val`, `Top-3 Val`, `Top-1 DSR`, `1/N`, `MinVar`, `HRP`, `Online Hedge`), while generalizing across two disjoint unseen 20-coin perpetual futures universes (`unseen_a_20`, `unseen_b_20` strictly $\ge T_0$) and transaction-cost stress (6–30 bps).

## Immutable Integrity Boundaries
- Single chronological cutoff: $T_0 = \text{2025-07-01}$. All audit priors and hyperparameters are frozen strictly on $\mathcal{D} = [\text{2021-01-01}, \text{2025-06-30}]$.
- Primary OOS benchmark (`ep013_20`, 6 bps, $\ge T_0$) is evaluated directly on official published EP013 daily MTM returns (and cross-checked on replayed curves).
- Zero cherry-picking: all negative/null findings, CIs, and sensitivity checks are reported verbatim from saved JSON/CSV logs.
