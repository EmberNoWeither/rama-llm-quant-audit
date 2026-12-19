# Research Project Configuration (ARIS / Antigravity)

## Project Overview
- **Title (working)**: Overfitting Audit and Regime-Robust Meta-Selection for LLM-Generated Quantitative Trading Strategies
- **Target Venue / Format**: CVPR 2026 LaTeX Template (`paper/main.tex`, 8-page main body limit excluding references, two-column, English)
- **Reference Benchmark / Base Repo**: `EP013_sixteen-llm-quant-benchmark` (16 frontier LLM agents + 1 repeatability control from OpenAI, Anthropic, Google; frozen strategies, hyperopt logs, and OOS audit metrics in `.external/ep013_repo/EP013_sixteen-llm-quant-benchmark/`)
- **Assurance Level**: `submission` (all mandatory ARIS audits must emit valid cross-family verdicts and pass `verify_paper_audits.sh`)

## Compute Environment
- **Hardware**: Apple M2 (ARM64), 16 GB unified RAM, CPU-only quantitative backtesting & optimization
- **Python Environment**: `.venv/bin/python` (Python 3.12 via `uv`)
- **LaTeX Compiler**: `tectonic` (`/opt/homebrew/bin/tectonic`)
- **Key Libraries**: `numpy`, `pandas`, `scipy`, `scikit-learn`, `cvxpy`, `statsmodels`, `matplotlib`, `seaborn`, `yfinance`, `requests`

## Cross-Model Adversarial Review Protocol (ARIS)
- **Executor**: Gemini (Antigravity, `google` family)
- **Independent Reviewer**: Claude Code CLI (`claude -p`, `anthropic` family) via `.aris/tools/claude_reviewer.py`
  - Read-only tools (`Read,Grep,Glob`), `--permission-mode plan`, `--strict-mcp-config` (empty MCP config)
  - Fresh sessions for all audit skills; traces logged to `.aris/traces/<skill>/<date>_run<NN>/`
  - Executor NEVER judges its own experiment integrity or paper claim truthfulness

## Strict Integrity Rules
1. Zero look-ahead bias / zero data leakage: all signals, factor scores, regime detectors, and meta-weights at time $t$ depend strictly on information available at or before $t-1$.
2. Every number, table entry, and figure in `paper/` must trace verbatim to saved JSON/CSV outputs in `results/`.
3. All citations in `paper/main.bib` must be verified against CrossRef / arXiv / DBLP via `verify_papers.py` and audited by `/citation-audit`.
4. Maintain clean, reproducible code in `src/` and `scripts/` with no hardcoded personal paths or secrets.
<!-- ARIS:BEGIN -->
## ARIS Skill Scope
ARIS skills installed in this project: 89 entries.
Manifest: `.aris/installed-skills.txt` (lists every skill ARIS installed and its upstream target).
For ARIS workflows, prefer the project-local skills under `.claude/skills/` over global skills.
Do not modify or delete files inside any skill that is a symlink (symlinks point into `.external/aris`).
Update with: `bash .external/aris/tools/install_aris.sh`  (re-runnable; reconciles new/removed skills).
<!-- ARIS:END -->
