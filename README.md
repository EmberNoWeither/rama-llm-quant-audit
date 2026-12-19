# Auditing the Backtest Mirage: Ex-Ante Overfitting Forensics and Support-Preserving Meta-Allocation for LLM-Generated Trading Strategies

[![Paper Format](https://img.shields.io/badge/Template-CVPR%202026%20LaTeX-blue)](paper/main.pdf)
[![ARIS Assurance](https://img.shields.io/badge/ARIS%20Submission%20Audit-Accepted%20(Cross--Family)-brightgreen)](aris_artifacts/audit-verifier-report.json)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB)](requirements.txt)

> **Course Assignment Disclaimer / 课程作业声明**  
> **This repository is created strictly to fulfill a course final assignment requirement demonstrating an automated ARIS paper-building workflow. It is NOT a rigorous, peer-reviewed academic research work, nor does it constitute financial or investment advice.**  
> **本仓库为课程期末作业要求提交的代码与论文仓库，用于演示 ARIS 自动化科研构建流程，并非严谨的学术研究工作，亦不构成任何投资建议。**

- **Repository**: https://github.com/EmberNoWeither/rama-llm-quant-audit

Course assignment code, reproducible data/backtest pipeline, saved experimental outputs, and cross-family [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) audit artifacts for the paper:

> **Auditing the Backtest Mirage: Ex-Ante Overfitting Forensics and Support-Preserving Meta-Allocation for LLM-Generated Trading Strategies**  
> Compiled PDF: [`paper/main.pdf`](paper/main.pdf) (8-page CVPR 2026 main body + References + 3-page Supplementary Material with complete proofs)

---

## Overview

Autonomous coding agents powered by frontier LLMs (OpenAI, Anthropic, Google) can synthesize, optimize, and backtest complete quantitative trading strategies under realistic execution guards. Using the open-source **EP013** benchmark (`16` frontier LLM agents + `1` repeatability control from 3 vendors), we conduct a strictly causal forensic audit across **60 Binance USDT-M perpetual futures contracts** over **5.9 years** (`2021-01` to `2026-12`) under an immutable cutoff $T_0 = \text{2025-07-01}$:

1. **Dual-Period Replay & Empirical Failure Triad (`B0`–`B1`)**: Our pure-Python Freqtrade/TA-Lib causal replay engine passes all three pre-registered fidelity gates against official EP013 Freqtrade 2026.6 outputs (OOS median daily return Pearson $r = 0.9969$, Sharpe Spearman $\rho = 0.9824$; independent train-period Spearman $\rho = 0.9206, p = 4.32\times 10^{-7}$) and isolates three coupled failure mechanisms:
   - **Validation-minus-train overfitting spikes** predict OOS collapse ($\rho = -0.644$, vendor-clustered permutation $p_{\text{vperm}} = 0.0040$; purged 8-block CSCV $\text{PBO} = 78.57\%$ raw / $92.86\%$ residual).
   - **Persistent ex-ante market beta** ($\hat{\beta}_{\text{dev}}$ persists into OOS at $\rho = +0.8704, p = 1.16\times 10^{-5}$) drives OOS failure ($\rho = -0.6794, p_{\text{vperm}} = 0.0054$) while escaping raw single-window DSR ($\rho = +0.144$).
   - **Cross-LLM crowding**: 16 independently authored cross-vendor strategies compress to $N_{\text{eff}} = 4.94$ effective bets out-of-sample (top-3 PCs explain $68.33\%$ of variance; cross-vendor correlation $0.2627$ exceeds within-vendor $0.2357$).
2. **RAMA (Regime-Audited Meta-Allocation)**:
   - **Stage 1 (`< T_0`)**: Pool-independent ex-ante audit on OLS market-neutralized residuals combining trial-adjusted $\text{DSR}_\alpha$ ($\rho = +0.571$) and purged 9-block cross-regime stability $S_{\text{reg}}$ ($\rho = +0.765$) into $a_i = \text{DSR}_\alpha \cdot S_{\text{reg}}$ ($\rho = +0.618$) and prior $\pi_i \propto (a_i + 10^{-6})^\tau$.
   - **Stage 2 (`>= T_0`)**: Strictly causal, scale-unified Ledoit–Wolf covariance and soft-beta-averse convex program with **Hessian-matched KL anchoring** under an institutional weight cap ($w_{\max} = 0.25$). Propositions 1–2 prove why Euclidean $L_2$ anchoring leaks concentrated cap overflow additively into failed strategies (`41.51%` initial / `43.69%` OOS mean leakage into 12 low-audit losers) whereas KL anchoring preserves vanishing support (`17.45%` / `25.34%` leakage; `0.01%` / `0.12%` on the 5 worst overfit agents), lifting primary OOS Sharpe from `+0.578` to `+0.792`.

---

## Key Empirical Results (Verbatim from `results/*.json`)

### 1. Primary Held-Out OOS (Official EP013 Daily MTM, `2025-07-01..2026-12-01`)

| Method | Return (%) | Sharpe | Sortino | MDD (%) | Calmar | Beta | LW-2008 $p_{2\mathrm{s}}$ (vs. RAMA) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Market_EW` (20 Coins) | `-43.99` | `-0.377` | `-0.521` | `64.12` | `-0.523` | `+1.000` | `0.2140` |
| `Median_Single_LLM` | `-11.38` | `-0.257` | `-0.342` | `29.18` | `-0.280` | `+0.138` | — |
| `Oracle_Best_Single` (`GPT-6.2A`) | `+14.99` | `+1.302` | `+2.053` | `4.52` | `+2.291` | `-0.051` | — |
| `Top1_Val` (`Sonnet 5.5`) | `-31.58` | `-1.213` | `-1.608` | `42.61` | `-0.551` | `+0.244` | **`0.0214`** |
| `Top3_Val` | `-20.61` | `-0.913` | `-1.227` | `28.14` | `-0.533` | `+0.229` | **`0.0368`** |
| `Top1_DSR` (`GPT-6 Luna`) | `-2.10` | `-0.009` | `-0.012` | `14.91` | `-0.100` | `+0.204` | `0.2288` |
| `EqualWeight_1N` | `-8.09` | `-0.539` | `-0.748` | `12.83` | `-0.450` | `+0.104` | **`0.0156`** |
| `Online_Hedge` | `-10.08` | `-0.647` | `-0.902` | `15.75` | `-0.458` | `+0.112` | **`0.0058`** |
| `HRP` | `+0.58` | `+0.094` | `+0.143` | `5.86` | `+0.069` | `+0.043` | `0.0972` ($p_{1\mathrm{s}}=0.0538$) |
| `LedoitWolf_MinVar` | `+5.92` | `+0.757` | `+1.270` | **`4.98`** | `+0.830` | **`+0.015`** | `0.9372` |
| **`RAMA_Full` (KL, Ours)** | **`+9.07`** | **`+0.792`** | **`+1.389`** | `5.76` | **`+1.096`** | `+0.030` | — |

### 2. Cross-Universe Generalization (40 Disjoint Unseen Perpetual Contracts) & Honest Ablations
- **`unseen_a_20` (20 mid-caps, post-$T_0$ Mkt `-54.56%`)**: `RAMA_Full` achieves **`+54.21%` (Sharpe `+1.940`, MDD `10.67%`)**, ranking #1 among all 7 standard baselines (`MinVar +1.812`, `HRP +1.694`, `1/N +1.022`, LW $p_{1\mathrm{s}}=0.0144$) and `+65.28%` (Sharpe **`+1.323`**, $p_{1\mathrm{s}}=0.0028$) in 3-year expanding walk-forward (`2024–2026`).
- **`unseen_b_20` (20 smaller-caps, post-$T_0$ Mkt `-68.91%`, 15/16 agents negative)**: `RAMA_Full` (`-13.26%`, Sharpe `-1.136`, MDD `17.69%`) ranks #1 among all capped standard multi-strategy baselines (`MinVar -1.905`, `HRP -2.006`, `1/N -2.068`).
- **Transaction-cost stress (`6–30 bps`)**: `RAMA_Full` ranks #1 among all 7 standard baselines at `12 bps` (`+0.339`) and `20 bps` (`-0.200`), and #1 among multi-strategy baselines at `30 bps` (`-0.839`), breaking even at **`17.03 bps`** per side.
- **Candid boundary findings**: Our internal beta-penalized minimum-variance variant (`Abl_NoAudit`, $\eta=0$) beats `RAMA_Full` on raw Sharpe in benign/mixed regimes (`+0.880` on EP013, `+2.028` on `unseen_a_20`) via volatility compression (`5.73%` vs `8.13%`), while `RAMA_Full` wins on total return, EP013 Calmar, leakage suppression, and `unseen_b_20` crash Sharpe (`-1.136` vs `-1.715`). Uncapped `Audit_Prior_Only` dominates raw Sharpe (`+1.121`, `+2.061`, `-0.592`) at the cost of `67.92%` single-agent concentration. All `48/48` grid configurations stay positive (`SR in [0.5525, 0.9304]`, median `0.8019`).

---

## ARIS Cross-Family Audit Verification

This paper was built end-to-end with the **ARIS** workflow using **true cross-family independence** (`google` Gemini executor × `anthropic` `claude-opus-5-5` independent read-only reviewer). All four mandatory submission audits passed ARIS's external deterministic verifier (`verify_paper_audits.sh paper --assurance submission`):

| Audit Skill | Verdict | Independence | Stale | Report Artifact |
|---|---|---|:---:|---|
| `experiment-audit` | `WARN` → resolved | `cross-family` | No | [`aris_artifacts/EXPERIMENT_AUDIT.md`](aris_artifacts/EXPERIMENT_AUDIT.md) |
| `proof-checker` | **`PASS`** (`PROOFS_VERIFIED`) | `cross-family` | No | [`aris_artifacts/PROOF_AUDIT.md`](aris_artifacts/PROOF_AUDIT.md) |
| `paper-claim-audit` | **`PASS`** (`ALL_CLAIMS_VERIFIED`) | `cross-family` | No | [`aris_artifacts/PAPER_CLAIM_AUDIT.md`](aris_artifacts/PAPER_CLAIM_AUDIT.md) |
| `citation-audit` | **`WARN`** (`26/26 verified live`) | `cross-family` | No | [`aris_artifacts/CITATION_AUDIT.md`](aris_artifacts/CITATION_AUDIT.md) |
| `kill-argument` | **`WARN`** (`ABLATION_INVERSION_CONTAINED`) | `cross-family` | No | [`aris_artifacts/KILL_ARGUMENT.md`](aris_artifacts/KILL_ARGUMENT.md) |
| **Verifier Summary** | **`overall_assurance: accepted`** | **4/4 cross-family** | **0** | [`aris_artifacts/audit-verifier-report.json`](aris_artifacts/audit-verifier-report.json) |

---

## Repository Structure

```text
.
├── src/
│   ├── ft_shim.py          # Pure-Python Freqtrade & TA-Lib interface shim
│   ├── backtester.py       # Strictly causal perpetual-futures replay engine (1x, funding, taker fee)
│   ├── metrics.py          # DSR, purged CSCV/PBO, Ledoit-Wolf (2008), Hansen SPA (2005), crowding N_eff
│   └── rama.py             # Stage 1 ex-ante residual audit & Stage 2 KL-RAMA convex allocator + baselines
├── scripts/
│   ├── fetch_data.py       # Downloads 60 Binance USDT-M contracts (1h/4h/1d OHLCV + 8h funding)
│   ├── replay_all.py       # Replays all 17 unmodified EP013 strategy files across 3 universes & 4 fee tiers
│   ├── run_experiments.py  # Runs Blocks B0-B5, nested CV, statistical tests, and saves results/*.json|csv
│   └── generate_figures.py # Generates Figures 1-4 directly from results/*.json into paper/figures/
├── results/                # Saved verbatim B0-B5 JSON/CSV tables & replay return matrices
├── paper/
│   ├── main.tex            # CVPR 2026 LaTeX entry point (8-page main body + Refs + 3-page Suppl)
│   ├── main.pdf            # Compiled publication PDF
│   ├── main.bib            # 26 live-verified BibTeX references
│   ├── sec/                # Modular LaTeX sections (0_abstract .. 6_conclusion + X_suppl)
│   ├── figures/            # Vector PDF + PNG publication figures
│   └── *_AUDIT.json        # Formal submission-level ARIS cross-family audit artifacts
├── aris_artifacts/         # Curated ARIS provenance (idea report, reviews, code review, all 5 audits)
└── requirements.txt        # Pinned Python 3.12 dependencies
```

---

## Reproducing All Results from Scratch

Runs entirely on CPU (tested on Apple M2, 16 GB RAM; ~10 minutes end-to-end including data download and replay):

```bash
# 1. Create Python 3.12 environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Fetch the frozen EP013 strategy pool (sparse checkout)
mkdir -p .external/ep013_repo
git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/frank-quant/ai-trading-videos.git .external/ep013_repo
(cd .external/ep013_repo && git sparse-checkout set EP013_sixteen-llm-quant-benchmark)

# 3. Download official Binance USDT-M archive OHLCV + funding for 60 contracts
python scripts/fetch_data.py

# 4. Replay all 17 unmodified frozen EP013 strategies across 3 universes & 4 fee levels
python scripts/replay_all.py

# 5. Run full B0-B5 experiments, statistical tests, ablations, and sensitivity sweeps
python scripts/run_experiments.py

# 6. Regenerate all 4 publication figures
python scripts/generate_figures.py

# 7. Compile the CVPR 2026 LaTeX manuscript (requires tectonic or pdflatex + bibtex)
cd paper && tectonic -X compile main.tex
```

*(Note: All `results/*.json`, `results/*.csv`, and `results/replays/*.csv` outputs are already committed, so steps 5–7 can also be re-run directly without re-downloading 271 MB of raw Binance archive files.)*

---

## Acknowledgments & Disclaimer

- Strategy pool and official held-out Freqtrade audit curves are drawn from the open-source [`EP013_sixteen-llm-quant-benchmark`](https://github.com/frank-quant/ai-trading-videos/tree/main/EP013_sixteen-llm-quant-benchmark) by `frank-quant`.
- Research workflow, cross-family auditing protocol, and audit verification harness follow [`Auto-claude-code-research-in-sleep` (ARIS)](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep).
- Manuscript formatting uses the official [CVPR 2026 LaTeX Author Kit](https://github.com/cvpr-org/author-kit).
- **Disclaimer**: This repository is strictly for academic research and empirical reproducibility. Nothing herein constitutes investment or financial advice.
