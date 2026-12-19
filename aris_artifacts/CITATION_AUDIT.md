## Citation Audit — Sections 1–5 vs. `paper/main.bib` / live verification payload

**Scope.** 26/26 bib entries compared one-to-one against the 26 records in `paper/.aris/bib_live_verification.json` (16 CrossRef, 9 arXiv, 1 GitHub; payload reports `verified_count=26`, `unverified_keys=[]`). All `\cite{...}` calls in Sections 1–5 were scanned.

### A. Existence & metadata (all 26 entries)

| # | Key | Status | Year bib/API | Metadata check |
|---|---|---|---|---|
| 1 | bailey2014dsr | CrossRef | 2014/2014 | ✓ DOI/title |
| 2 | bailey2017pbo | CrossRef | 2017/**2016** | ⚠ print 2017 vs online 2016 |
| 3 | bailey2014pseudo | CrossRef | 2014/2014 | ✓ |
| 4 | lopezdeprado2016hrp | CrossRef | 2016/2016 | ✓ |
| 5 | demiguel2009naive | CrossRef | 2009/2009 | ✓ (`$1/N$` vs HTML `<i>N</i>` benign) |
| 6 | hansen2005spa | CrossRef | 2005/2005 | ✓ |
| 7 | white2000reality | CrossRef | 2000/2000 | ✓ |
| 8 | harvey2016cross | CrossRef | 2016/2016 | ✓ (`\ldots` correct; title genuinely starts with ellipsis) |
| 9 | ledoit2004honey | CrossRef | 2004/2004 | ✓ |
| 10 | ledoit2008robust | CrossRef | 2008/2008 | ✓ |
| 11 | politis1994stationary | CrossRef | 1994/1994 | ✓ |
| 12 | freund1997decision | CrossRef | 1997/1997 | ✓ (cosmetic: `Robert E` lacks period) |
| 13 | cover1991universal | CrossRef | 1991/1991 | ✓ |
| 14 | li2014olps | CrossRef | 2014/2014 | ⚠ API title truncated to “Online portfolio selection”; bib’s fuller title is correct |
| 15 | markowitz1952portfolio | CrossRef | 1952/1952 | ✓ |
| 16 | hamilton1989regime | CrossRef | 1989/1989 | ✓ |
| 17 | li2025rdagent | arXiv 2505.15155 | 2025/2025 | ✓ (`R&amp;D` normalizes to `R\&D`) |
| 18 | li2025finsaber | arXiv 2505.07078 | 2025/2025 | ✓ |
| 19 | yu2023finmem | arXiv 2311.13743 | 2023/2023 | ✓ |
| 20 | backtestbench2026 | arXiv 2605.17937 | 2026/2026 | ✓ |
| 21 | chen2025stockbench | arXiv 2510.02209 | 2025/2025 | ✓ |
| 22 | xiao2024tradingagents | arXiv 2412.20138 | 2024/2024 | ✓ |
| 23 | yu2024fincon | arXiv 2407.06567 | 2024/2024 | ✓ |
| 24 | wang2023alphagpt | arXiv 2308.00016 | 2023/2023 | ✓ |
| 25 | xiong2025quantagent | arXiv 2509.09995 | 2025/2025 | ⚠ title says **“QuantHarness”**, but key, authors (Xiong, Zhang, Feng, Sun, You), and arXiv ID correspond to **“QuantAgent: Price-Driven Multi-Agent LLMs for High-Frequency Trading”** |
| 26 | ep013benchmark2026 | GitHub repo | 2026/2026 | ✓ URL matches; triple-brace title is redundant but valid |

**Author/venue caveat:** the payload contains only key/type/title/year/DOI/eprint/status/API title/year/URL — **no author, journal, volume, or page fields**. Author and venue data could therefore not be independently confirmed; they were only checked for internal consistency and known-paper plausibility.

**No corrupted LaTeX/HTML in the bib.** All HTML artifacts (`<i>`, `&amp;`, whitespace/newlines) are confined to the API titles and normalize correctly to the bib.

### B. Completeness & hygiene
- **26/26 entries cited**; **0 undefined cite keys**; **0 orphan entries**.
- Every key appearing in Sections 1–5 resolves to a bib entry; no typo’d or missing keys.
- Cited-key coverage: theoretical/econometric keys in §2–§5; all nine LLM-agent/benchmark keys in §1–§2; `ep013benchmark2026` in §1–§3.
- Minor style (not errors): arXiv preprints are typed `@article` with both `journal = {arXiv preprint ...}` and `eprint` (duplicative); `li2014olps` pages `1--36` could be `35:1--35:36` for ACM CSUR.

### C. Contextual appropriateness
Accurate use confirmed for: DSR/trial-adjusted Sharpe (`bailey2014dsr`), PBO/CSCV (`bailey2017pbo`, jointly with `bailey2014pseudo`), Reality Check/SPA (`white2000reality`, `hansen2005spa`), multiple-testing hurdles (`harvey2016cross`), LW covariance shrinkage (`ledoit2004honey`), LW Sharpe difference test (`ledoit2008robust`), stationary bootstrap (`politis1994stationary`), regime switching (`hamilton1989regime`), Markowitz/HRP/1‑N (`markowitz1952portfolio`, `lopezdeprado2016hrp`, `demiguel2009naive`), universal portfolios/OLPS survey/Hedge (`cover1991universal`, `li2014olps`, `freund1997decision`), FinMem/FinCon/TradingAgents/QuantAgent-harness (`yu2023finmem`, `yu2024fincon`, `xiao2024tradingagents`, `xiong2025quantagent`), Alpha-GPT/R&D-Agent-Quant (`wang2023alphagpt`, `li2025rdagent`), FINSABER/StockBench/BacktestBench/EP013 (`li2025finsaber`, `chen2025stockbench`, `backtestbench2026`, `ep013benchmark2026`).

Two minor overreaches:
1. §1: `demiguel2009naive` is cited for “equal-weight 1/N ensembling **assumes vendor diversity**.” The paper addresses asset-level 1/N diversification, not LLM-vendor diversity. The citation correctly supports the 1/N baseline, but the “vendor diversity” premise is the authors’ extrapolation — rephrase or drop that clause.
2. §1: Alpha-GPT, R&D-Agent-Quant, and BacktestBench are jointly cited as operating “under strict causal guards.” None of these papers establishes strict causal-guard enforcement as a contribution; scope the phrase to the EP013 protocol.

### D. Verdict rationale
All 26 entries exist and are payload-verified, and citation coverage is complete. The only substantive bibliographic concern is entry 25, whose title does not match its key/author list/arXiv ID and appears to have been corrupted in both the bib and the verification payload; entry 2 is a benign print-vs-online year discrepancy, and entry 14 is API-side truncation. These are non-blocking but should be corrected before submission.

```json
{"audit_skill": "citation-audit", "verdict": "WARN", "reason_code": "MINOR_METADATA_MISMATCH", "summary": "All 26 entries resolve and are payload-verified (16 CrossRef, 9 arXiv, 1 GitHub); all 26 keys are cited with zero orphans or undefined references, and contextual use is accurate across Sections 1-5. Non-blocking defects remain: xiong2025quantagent has a likely corrupted title ('QuantHarness' vs. key/authors/arXiv ID pointing to 'QuantAgent'), bailey2017pbo shows a benign online-2016 vs. print-2017 year discrepancy, and the 1/N citation carries one overreaching 'vendor diversity' claim. Authors and venues could not be independently verified because the live payload contains only title/year/DOI/eprint fields."}
```