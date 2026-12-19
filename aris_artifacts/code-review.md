Let me carefully audit these two files for the specific issues requested.

**1. Look-ahead bias / temporal leakage**

`compute_exante_audit`:
- docstring says "computed ONLY on dev_returns (< T_0)". It receives `dev_returns` and `dev_market`. It uses `train_end` to split train/val. Whether `dev_returns` is strictly < T_0 depends on caller. The function itself doesn't verify that `dev_returns.index < T_0` (T_0 = oos_start). That's a caller-contract issue, not a code bug per se, but worth an "IMPORTANT" note: no assertion that dev_returns ends before oos_start. Also `train_end` parsing: `pd.Timestamp(train_end, tz="UTC") if df.index.tz is not None else pd.Timestamp(train_end)`. If tz is None fine. Potential subtlety: `pd.Timestamp(train_end, tz="UTC")` — passing tz as a kwarg to Timestamp; that works (tz localizes). OK.

- Fallback split if train/val too short: uses 75% chronological split, fine (still in dev period).
- `m_var` computed line 77 but unused (dead variable). Minor.
- `resid_arr = resid.reindex(df.index).fillna(0.0)` — filling NaN with 0 for residual returns. If strategy has NaNs due to warmup, blocks get 0 returns which biases SR toward 0 but not look-ahead. Fine but a silent-data issue.
- Block stability: uses purged blocks; no leakage.
- DSR on full resid over dev period — fine.

`simulate_meta_portfolio`:
- `hist = df_all.loc[df_all.index < dt]` strictly causal. `hist_m` likewise. Good.
- `r_today = df_all.loc[dt]` realized after weights set. Good.
- Weights are set at rebalance at day dt using hist < dt and then applied to r_today. Strictly causal? Weights determined using returns through dt-1 (inclusive), applied to return at dt. That's causal — no look-ahead. Good.
- BUT: `df_all = full_returns[...].sort_index().fillna(0.0)` — fillna(0.0) is a subtle forward-ish issue? Filling missing returns with 0 means if a strategy has no data (e.g., not yet launched), it's treated as 0 return with weight potentially >0 — not look-ahead but "look-ahead availability": if strategy data starts later, using 0 for NaNs is different from excluding. It's a survivorship/universe issue, not temporal leakage. Could be IMPORTANT edge case: strategies with NaNs before inception are treated as 0-return assets and still get weights, which potentially biases meta-portfolio (cash-like asset with 0 vol? No, cov includes 0s). Actually LedoitWolf on 0-filled windows gives artificially low variance for missing strategies, causing MinVar/HRP to over-allocate. That's an important silent bug.
- `mkt_all = full_market.reindex(df_all.index).fillna(0.0)` similarly.
- Static selectors: `val_map = static_val_scores or audit_df["raw_sr_val"]`, `dsr_map = ... dsr_raw_val`. These are dev-only values. But note `Top1_Val` uses `raw_sr_val` computed on the validation sub-window within dev — fine, < T_0. However, the audit's `dsr_raw_val` uses `k_trials` and trial_sr_std — still dev. OK.
- Hedge warm start uses dev tail < t0. Good. But `hedge_log_w` update uses r_today after return — causal for future days. Fine.
- Important: Hedge update `hedge_log_w -= np.max(hedge_log_w)` is a numerical stabilization, but then `w_target = exp(hedge_log_w - max)` fine. But the subtle issue: the Hedge update subtracts max each day only after the update; the weight normalization is softmax, so subtracting max is harmless. OK.
- Hedge learning rate 5.0 hardcoded; maybe not tuned. Not a bug.

- Passive drift: `w_cur = (w_cur * (1+r_today)) / gross_val` then renormalized when not allow_cash. This is the standard drift. But note the cash drift bug: For allow_cash methods (RAMA_CashAllowed), weights sum ≤ 1 with cash. After drift, they compute `cash_w = max(0, 1 - sum(w_cur))` but NEVER use `cash_w`. Then if allow_cash, they do NOT renormalize, so weights drift correctly against stock gross; cash stays implicit at 1 - sum(w). That is actually correct for cash drift IF the portfolio return includes cash 0 return: gross_ret = dot(w_cur, r_today) — cash earns 0, so fine. `cash_w` is computed but unused (dead code). Actually wait: with cash allowed and after a day, w_cur drifts; sum(w_cur) not equal 1, and next rebalance compares w_target (sum ≤ 1) to w_cur — the L1 includes the cash shift implicitly? If cash weight isn't explicitly included in w vector, turnover sum|w_target - w_prev| misses the cash leg change. But since cash changes only as a residual of stock weights drift, the L1 in stock space captures stock trades; cash trade is exactly negative of stock sum change, so total turnover L1 including cash is actually 2× stock L1? Let's think: total traded = sum_j |Δw_j| + |Δcash| where Δcash = -sum_j Δw_j. So total = L1 + |sum Δw|. The code charges fee_rate * L1 only, missing the cash leg magnitude. Minor conservative/undercharge nuance. Also for non-cash: sum w_cur = 1 always after renormalization, but drift then renormalization each day imposes free rebalancing back to sum=1 every day! That's a bug: after passive drift, renormalizing every day to sum=1 is actually a daily full rebalance to constant-sum (though not to target weights), which changes effective weights daily. Standard drift: w_i,t = w_i,t-1 (1+r_i,t)/(1+portfolio r). Sum of these is exactly 1 if all weights sum to 1 and gross_ret = dot(w,r): sum w_i (1+r_i) / (1+dot(w,r)) = 1. So renormalization is a no-op mathematically when sum(w_prev)=1. Indeed the division already enforces sum=1 exactly. So `w_cur /= np.sum(w_cur)` is redundant (floating-point cleanup). Fine, not a bug.

- However there's a real cash-drift bug for `allow_cash=True`: the return calculation is correct (cash earns 0), but the QP turnover term at next rebalance uses w_prev_for_qp = w_cur (sum < 1), and w_target sums to ≤ 1; turnover L1 doesn't account for cash leg — minor. Also `mean_gross_weight` reports sum of weights, fine.

- Another important issue: at i == 0, `w_prev_for_cost = np.zeros(m)` and cost only charged if i > 0, so initial entry cost is never charged for all methods (i.e., no transaction cost on initial establishment). For fair comparison across methods it's consistent, but it understates turnover and favors high-turnover initial portfolios. It's an accounting choice; note as minor. Actually annual turnover also excludes initial. Fine.

- Rebalance cost: `cost_today = fee_rate * l1_shift` where l1_shift = sum |w_target - w_prev_for_cost|. w_prev_for_cost = w_cur drifted. Comment says "charge fee_rate on full L1 weight reallocation (both exit and entry legs)" — double counting? Typical cost = fee × sum |Δw| where fee is one-way cost per dollar traded; L1 sums both sells and buys, each dollar traded (sell dollar doesn't trade with buy dollar necessarily). Standard is fee × L1 (one-way). OK. But note the cost is deducted from portfolio return: net_ret = gross - cost. And drift is applied AFTER net_ret? They use gross_ret for drift, which is correct (cost reduces cash, not weights). OK.

- Weight drift after return uses gross_ret — right.

- The critical issue with `w_cur` drift: it drifts weights for all methods, including "static" ones (Top1, 1/N), which is realistic. But for RAMA QP methods that were solved with constraint sum w = 1 with w_max cap, the drift can push a weight above w_max before next rebalance — acceptable.

**Look-ahead in `_ledoit_wolf_ann_cov`:** called with `hist.tail(cfg.cov_window)` where hist < dt. Good. `bm_var` uses bm_hist < dt. Good.

**HRP** uses cov_ann from history only. Good.

**QP** uses `pi` and `beta_dev` from audit — audit from dev period. Good, but must verify audit is computed on < oos_start. Caller contract.

**Potential look-ahead subtlety**: In `compute_exante_audit`, if `dev_returns` passed includes data up to T_0-1 only, fine. The function has no guard. Also `train_end` fallback. Note: `pd.Timestamp(train_end, tz="UTC") if df.index.tz is not None else ...` — if the index is tz-aware but not UTC (e.g., US/Eastern), converting a naive timestamp to UTC is fine-ish; index compare OK if train_end date is in the same date. Minor.

**2. Math / dimensional correctness**

DSR (metrics.py lines 120-160):
- sr_hat = mean/std per-period. Good.
- skew bias=False, kurtosis fisher=False, bias=False — Pearson kurtosis. Good.
- sigma_sr: `trial_sr_std / sqrt(periods_per_year)` — converts annualized SR std to per-period. Correct dimensionally.
- Fallback 1/sqrt(t-1) — the theoretical std of SR estimator. Good.
- sr0 formula: `sigma_sr * ((1-γ) z1 + γ z2)` with z1=Φ^{-1}(1-1/k), z2=Φ^{-1}(1-1/(k e)). Correct Bailey-LdP expected max under null.
- denom: `1 - g3 sr_hat + ((g4-1)/4) sr_hat^2`. Correct.
- z = (sr_hat - sr0) sqrt(t-1)/denom. Correct.
- Return `dsr_prob` uses norm.cdf(z). Good.
- Edge: if k == 1, sr0=0 (no deflation). Fine.
- Potential issue: The standard DSR formula uses sr_hat (non-annualized) and T = number of observations. Uses t-1 in sqrt and sigma_sr fallback. Consistent.
- `skew(r, bias=False)` with t>=5, okay.
- `norm.ppf(1 - 1/(k*e))` for k=2 -> 1-0.184=0.816 -> OK. For large k fine.
- If g4 huge, denom_sq maybe >1, fine.
- One nuance: kurtosis bias=False (Fisher=False) uses the "small-sample corrected" estimator; Bailey & LdP typically use non-excess kurtosis with the biased estimator? The correction is minor. Not a bug.

CSCV/PBO (lines 163-220):
- Standard CSCV: number of blocks S even, splits C(S, S/2). PBO = fraction of splits where IS-best has OOS rank ≤ median, using logits lambda = log(ω/(1-ω)) ≤ 0. They compute rank and logit, then PBO = mean(logit ≤ 0), equivalent to rank ≤ 0.5... almost. rank_oos can exceed 0.5 exactly; logit ≤ 0 iff rank ≤ 0.5. Good.
- Purging: In standard CSCV there is no purging because blocks are contiguous and splits are symmetric; with overlapping returns you might purge. Here only IS blocks are trimmed at boundaries adjacent to OOS. But OOS blocks are NOT trimmed; purging the IS side alone leaves OOS blocks containing bars adjacent to IS boundary. For purging to be symmetric/meaningful, you'd trim both sides? Actually purging removes training observations that overlap in time with test observations (embargo). In block CSCV, IS and OOS are disjoint time blocks so there is no temporal overlap; boundary adjacency is not leakage except for autocorrelated features. Trimming one side is a "purge buffer". But asymmetric trimming biases IS/OOS sample lengths and is conceptually inconsistent. Additionally, the direction of left/right checks uses `(idx-1) in oos_comb` and `(idx+1) in oos_comb`, which is correct for adjacency but they trim IS adjacent bars. Since test periods remain untrimmed, the purge removes data from train but not test — purging should trim data adjacent to the boundary from the TRAINING set only (that's the point of purging), so this is fine. Though actual purging concerns labels overlapping between train and test when in-sample/training observations use future info; for plain returns no look-ahead. OK.
- Bug: `if end_i > left_trim + 5` — if a block is trimmed too much, it's simply dropped from IS; could leave fewer observations. Not severe.
- `block_len = t_len // n_blocks`; leftover final bars are dropped entirely (`blocks` cover only n_blocks*block_len). Minor.
- `np.sum(sr_oos == sr_oos[best_j])` with floats — equality fine-ish.
- m could be 1 → w_bar clipped to [0.5, 0.5], logit=0 → pbo=1? With one strategy, rank=0.5 and logit=0, pbo counts ≤0 → 1.0. Should PBO with single candidate be undefined; edge case bug if m=1. Probably m ≥ few. Note minor.
- The PBO definition uses OOS rank of IS best; correct.

Ledoit-Wolf (2008) bootstrap test:
- Standard test: compute SR difference, bootstrap distribution centered at observed difference, then p-value = fraction |centered| ≥ |observed|. Wait — subtle. The LdP (2008) test for H0: ΔSR = 0 uses bootstrap under H0, i.e., recenter the bootstrap distribution of ΔSR at 0? The standard procedure (Ledoit & Wolf 2008 "Robust performance hypothesis testing with the Sharpe ratio"): They compute Ψ = sqrt(n)(SR_a - SR_b), bootstrap the statistic, center it, and p-value = fraction of centered bootstrap stats exceeding observed statistic in absolute value — this is the standard bootstrap approach for a null of zero. Actually, the correct p-value: p = (1/B) Σ 1{|Ψ̂* - Ψ̂| ≥ |Ψ̂|}. Since the bootstrap estimates the distribution of Ψ̂* - Ψ̂ under the true ΔSR=0? Hmm. Under H0 ΔSR=0, the bootstrap statistic should be centered at 0. They recenter the bootstrap distribution: `diffs_centered = diffs - diff_obs`. p = P(|diffs - diff_obs| ≥ |diff_obs|) — this is a valid bootstrap test for H0: ΔSR = 0, approximating the null distribution by recentering. Yes, this is the two-sided bootstrap p-value. Correct.
- But one-sided test: `p_one = (np.sum(centered >= diff_obs)+1)/(n_boot+1)`. For H1: SR_a > SR_b, p should be P(D* - D̂ ≥ D̂) = P(D* ≥ 2D̂)? That's wrong conceptually. Standard one-sided bootstrap p-value under H0 is fraction of bootstrap statistics centered at null ≥ observed. The centered distribution approximates null; the p-value should be P_{H0}(D* ≥ D̂). Using centered, P(D* - D̂ ≥ D̂) corresponds to P(D* ≥ 2 D̂) under the null distribution... Let's re-derive. Bootstrap under H0: create D*_null by recentering: D*_null = D* - D̂ (if the statistic is a mean it's straightforward). Then p = P(D*_null ≥ D̂). Code computes P(centered ≥ D̂) = P(D* - D̂ ≥ D̂). Hmm, for a bootstrap test of H0: θ=0 based on estimator θ̂, the bootstrap p-value is P*(θ̂* ≥ θ̂) where θ* is drawn from the estimated null distribution. If we approximate the null distribution by shifting the bootstrap distribution to have mean 0, then θ*_null = D* - D̂ (since the bootstrap distribution is centered at D̂). Then p = P(θ*_null ≥ D̂) = P(D* - D̂ ≥ D̂). Actually that IS what's coded. Wait no: Chi-squared... Let me think with a simple mean: data ~ N(μ, σ²/n), H0: μ=0. θ̂ = sample mean. Bootstrap: θ* ~ N(θ̂, σ²/n). Recentered null: θ*_null = θ* - θ̂ ~ N(0, σ²/n). p = P(θ*_null ≥ θ̂) = P(N(0,σ²/n) ≥ θ̂) = 1 - Φ(θ̂√n/σ). Correct! And the code computes centered = θ* - θ̂ and then sum(centered >= θ̂), which equals p = P(θ*_null ≥ θ̂). Hmm wait, code: `p_one = (np.sum(centered >= diff_obs) + 1.0)/(n_boot+1)`. Yes that matches. Good, one-sided is correct.
- Two-sided: standard p = 2*min(p_one, 1-p_one)? Code uses P(|centered| ≥ |D̂|), which equals 2× one-sided approximately when symmetric; since centered distribution ~ null, P(|θ*_null| ≥ |D̂|) is the two-sided p. Correct.
- CI uses uncentered percentile of diffs — correct for ΔSR.
- But SR computed with same annualization; fine.
- Note: `stationary_bootstrap_indices` uses one index set for both A and B, which preserves cross-dependence. Good.
- Issue: `centered = diffs - diff_obs` where diffs are bootstrap SR differences; correct.
- One subtlety: the bootstrap std `se` computed from diffs (ddof=1) fine.

Hansen SPA:
- D = C - b excess. d_bar mean.
- omega2: starts with np.var(D, ddof=1), then adds 2 w_l γ_l. That's the Newey-West estimator; correct-ish. But should use ddof? Fine.
- t_stat = max over M of max(0, sqrt(T) d_bar/omega). Correct.
- Recentering: Hansen's consistent p-value uses lower bound: `mu_c = d_bar * (sqrt(T) d_bar / omega >= -sqrt(2 log log T))` — wait, code: `mu_c = d_bar * (sqrt(T)*d_bar/omega >= thresh)` where thresh = -sqrt(2 log log T). Yes the standard: ĝ = dbar * 1{sqrt(T) dbar/omega ≥ -sqrt(2 log log T)}. Correct.
- Bootstrap: Db = D[idx[k]] - mu_c; tb = sqrt(T) Db.mean / omega; max over positive. p. Correct.
- Issues: (a) Newey-West omega is vector per candidate; fine. (b) When m=1, SPA reduces to a t-test; fine. (c) The comparison `boot_stats >= t_stat`: boot_stats constructed as max(0, ...), t_stat also max(0,...), consistent.
- Potential dimension bug: none.
- But they use `np.var(D, axis=0, ddof=1)` then add autocovariances without the Bartlett small-sample correction; minor.
- A subtle issue: `thresh` uses `np.log(np.log(max(t_len, 16)))`; if t_len small, log log positive; OK.

**QP dimensional scaling**:
- risk_term 0.5 w' Σ_ann w (annualized variance units).
- beta_term 0.5 κ_beta * mkt_var_ann * (β'w)² — dimensions: portfolio beta × market var × β = var units? β'w = portfolio beta. Systemic variance of portfolio ≈ (β_p)² σ_m². So term is 0.5 κ * (β_p² σ_m²) = 0.5 κ * systematic variance, same units as risk term. Correct dimensional scaling. Good.
- anchor_term 0.5 η σ̄² ||w - π||² — σ̄² is average variance; same units as risk × weight². Correct.
- turn_term c_turn * ||w - w_prev||_1: c_turn in units of variance cost per unit turnover. c_turn = 0.002; risk term annualized variance magnitude ~ (0.15²)=0.0225. Turnover 0.1 gives 0.0002. Hmm, tune. Dimensionally fine.
- mkt_var_ann = max(bm_var*365, 1e-4) floored at 1e-4 (i.e., annual vol 10 bps) — could produce a discontinuity/bias if market variance is tiny, but fine.
- QP solution: OSQP fails → CLARABEL; if w.value None → SCS. Then clip and renormalize. Potential silent bug: after clipping to [0, w_max] and renormalizing, the w_max constraint may be violated (renormalization can push above w_max) — e.g., if solution sums < 1 due to solver tolerance and clipping, dividing by sum >? If w.value has a max at w_max and sum slightly <1, dividing increases above w_max. More importantly, if solver returns weights summing to 1 but with entries above w_max (shouldn't happen if solved), clipping reduces sum below 1, then renormalization scales up, potentially violating w_max again. Silent feasibility violation. This is an IMPORTANT bug worth noting: projection is not onto the capped simplex. Also if solver fails entirely (w.value None after SCS), `np.asarray(w.value)` would raise TypeError? Actually if w.value is None, `np.clip(np.asarray(None, dtype="float64"), ...)` raises. No fallback to equal weights. That's a solver failure mode: crash. Also `except Exception` around OSQP catches, then if CLARABEL also raises, uncaught. And when OSQP succeeds but returns inaccurate solution, no status check (`prob.status`). Silent suboptimal solutions. Note.

- `Abl_NoAudit` etc. build RAMAConfig(**{**cfg.__dict__, ...}) — dataclass is not frozen, __dict__ works for dataclass. Fine.

- **Important**: `_solve_rama_qp` turn_term uses `w_prev_for_qp = pi.copy() if i == 0 else w_cur`. So the turnover regularization at day 0 pulls toward prior — fine. But the cost charged at i>0 uses drifted w_cur; good.

- **Critical?**: In `simulate_meta_portfolio`, methods with w_target computed once at rebalance and then weights drift; at next rebalance, for `Top1_Val` etc. the w_target recomputed but static. Fine.

- **Hedge**: `hedge_log_w` warm-start = 5 * sum(dev_tail returns). Then update after each day. But exponential weights w ∝ exp(lr * cumulative return), which is the EG/Hedge update multiplicative with learning rate. Standard Hedge update is w_i ∝ w_i * exp(η * r_i / p_i) for price-relative; using raw returns fine. No look-ahead. Fine.

- **HRP capping**: `_hrp_weights` cap loop: `w = np.minimum(w, w_max)`, then loop: rem = 1 - sum(w); if rem < 1e-9 break; free = w < w_max - 1e-9; w[free] += rem * (w[free]/sum(w[free])); w = min(w, w_max). If all weights capped (m*w_max < 1), free empty → break, then `return w / np.sum(w)` renormalizes and VIOLATES w_max. Also if m*w_max < 1 (e.g., m=3, w_max=0.25), impossible to satisfy sum=1; renormalization silently violates. With m ≥ 4 and w_max=0.25, m*w_max = 1 exactly for m=4 → all at cap 0.25 fine. For m < 4 strategies, infeasible. Also the loop may not fully converge but 20 iterations typically. Note: the final normalization can push a capped weight above w_max. Check: at termination by rem < 1e-9, sum ~1, last min kept ≤ w_max, so normalization ≈ no change. If terminated by no free, sum < 1 → normalization violates cap. Edge case. IMPORTANT.

- **HRP uses `single` linkage and squareform(dist)` — standard.

- `np.fill_diagonal(corr, 1.0)` after clipping — fine. `dist` may have NaN if std zero → std floored to 1e-12, corr huge then clipped. Fine.

- **LedoitWolf covariance with NaN→0**: `X = np.nan_to_num(ret_window, nan=0.0)` — this can seriously bias covariance for strategies with missing data (pre-inception) as noted. Also `_ledoit_wolf_ann_cov` if X shape[0] < 10 uses np.cov → if m>1 fine, if one column? np.cov returns scalar handled. X.shape[0] could be 0 at early OOS if no history? hist < dt at i=0 for the first OOS date; if dev history exists, hist has dev data. Since `full_returns` includes dev period, hist has plenty (if data loaded from earlier). But if the OOS start equals the data start, hist could be empty → X shape (0, m) → np.cov error or nan. Edge case. Actually if len(hist)==0, `hist.tail(365).to_numpy()` shape (0,m); `X.shape[0] < 10`, np.cov(X, rowvar=False) with 0 observations → warning and NaNs; then eigendecomp of NaN → LinAlgError. Should guard. Edge case.

- `audit_df.loc[strategy_cols, ...]` — if any strategy missing in audit, KeyError. Caller contract.

- **Passive drift + cash**: discussed.

- `ret_series = pd.Series(dict(daily_port_rets))` — dict from (Timestamp, ret); duplicate dates impossible. Fine. But if tz-aware timestamps as keys, fine.

- `mean_gross_weight`: sum of weights at rebalance; for non-cash always 1. For cash method, could be <1. Fine.

**3. Additional silent bugs**

- metrics.py `cscv_pbo`: returns and "pbo" definition correct. But if `is_parts` empty (all blocks trimmed) → np.vstack([]) error. Edge case, unlikely.
- `annualized_sortino`: Sortino downside computed as sqrt(mean of squared negative returns over all N), then mean/dsd — that's a reasonable convention (target 0, full-sample denominator). Fine. But note `np.mean(r) / dsd * sqrt(ppy)`.
- `portfolio_metrics`: ann_ret using geometric; years = n/ppy. Fine.
- `deflated_sharpe_ratio` returns 0.5 when t<5 or sd tiny. Fine.
- DSR trial_sr_std: the map is `trial_sr_std_map` presumably annualized. Converting by /sqrt(ppy) correct.
- One significant DSR issue: when `k_trials` is 1, sr0 = 0 and dsr = Φ(sr_hat sqrt(T-1)/denom) which can be large — fine.
- Another DSR nuance: The "n_trials" likely refers to number of configurations per strategy (hyperopt trials); using default 100 if missing. Fine.

- **Important look-ahead check**: `compute_exante_audit` computes DSR on `resid` over the FULL dev period including both train and val — that's fine for ex-ante. It also computes `r_val`/`r_train` for reporting. No OOS. But the names "raw_sr_val" etc. used for Top1_Val selection. Fine.

- **Critical potential**: In `compute_exante_audit`, `resid = r - beta_dev * m` where `m` is market returns aligned with r. Beta estimated in-sample over dev — that's ex-ante fine.

- `block_srs` use `resid_arr` reindexed to df.index with fillna(0). If a strategy's resid has NaNs over large segments (missing data), zeros dilute. Mark IMPORTANT.

- `div_guard`: tv_gap computed between val and train. Fine.

- `powered = scores ** cfg.tau; prior_pi = powered/sum`. tau=2 concentrates. If all scores 0 → 1e-6 each → uniform. Good.

- **Look-ahead subtle bug in `simulate_meta_portfolio`**: `val_map` and `dsr_map` are static (from audit) — good. However for `Top1_Val`/`Top3_Val`, static scores include `raw_sr_val` computed using `df.loc[val_mask, col]` where val_mask is the last 25% of dev. Fine.

- **Look-ahead in `mkt_all` fillna(0)**: if market data is missing at some OOS dates, beta estimation uses zeros. Minor.

- **Turnover cost**: total_meta_turnover annualized using OOS years; fee charged on L1 each rebalance. But drift-induced turnover between rebalances is not counted in cost (correct, no trade), yet at rebalance the L1 vs drifted w_cur includes the drift correction — yes charged. Good. But `weights_history` stores only rebalance weights; `mean_gross_weight` fine.

- One more subtle bug: cost is deducted as a simple return subtraction (`gross_ret - cost_today`) rather than multiplicatively; negligible for small costs. Fine.

- **CRITICAL?**: `is_rebal = (i == 0) or (i % cfg.rebalance_days == 0)`: day 0 and every 14 days. At i=0, they use `pi` for w_prev_for_qp and zero for cost basis, and no cost charged. That's standard.

- **Subtle look-ahead in drift**: w_cur updated using r_today after recording return; next day's return uses drifted weights. Correct.

- **Subtle bug in `simulate_meta_portfolio`**: `df_all = full_returns[...].sort_index().fillna(0.0)` — the `.fillna(0.0)` before selecting OOS dates means strategies with missing returns at OOS dates are treated as 0, masking missing data. More critically, if the entire strategy data is in `full_returns` including OOS, fine. But the fillna(0.0) also means NaNs in dev history → treated as 0 returns in audit? No — audit uses dev_returns separately, not df_all. Inconsistency: audit's cov/DSR uses `dropna` subsets while simulation fills with 0. Mild inconsistency.

- **Potential NaN in `r_today`**: filled 0 by construction, so dot fine.

- **Hedge update and drift both modify w_cur**: For Online_Hedge, after realizing r_today, hedge_log_w updated, then drift applied to w_cur. At next day (non-rebalance), w_target not recomputed, so w_cur remains drifted (Hedge weights are not updated daily unless rebalance). But Hedge typically updates daily; here it only recomputes w_target at rebalance. However `hedge_log_w` is updated daily but weights only change at rebalance days (14-day cadence). That's a design choice, not a bug, though it makes "Online_Hedge" not truly online. Note as minor/design.

Wait — actually at rebalance, w_target for Hedge = softmax(hedge_log_w) and w_cur set to it; at non-rebalance days, weights drift passively, but hedge_log_w keeps learning. So the hedge is rebalanced every 14 days. That's consistent with the comparison cadence. OK.

- **Multiple-testing in DSR**: n_trials_map default 100; fine.

- **`m_var` line 77 unused** — dead code.

- **Annualization 365** consistent across metrics & rama. DSR uses 365. Fine.

- `hansen_spa_test` p_one? Only consistent p. Fine.
- In `hansen_spa_test`, if `benchmark_rets` length != candidate rows → broadcasting error. Caller contract.
- If any candidate has zero variance, omega floored 1e-12 → t_stat enormous. Edge.
- SPA uses `np.var(D, axis=0, ddof=1)` and adds γ_l using mean of products of centered D; standard.
- `D_c[lag:] * D_c[:-lag]` pairs correct.

- `stationary_bootstrap_indices`: standard.

- **Ledoit-Wolf test `se`** computed but unused except reporting. Fine.

- `cscv_pbo` purging: also, `oos_parts` don't trim; asymmetric purge can shift IS sample composition but not leakage. Additional real issue: in standard CSCV, each split's IS is union of S/2 blocks in original order; they preserve order via `is_comb` order (combination produces ascending indices) so vstack is chronological. Good.

- CSCV candidate returns: if containing NaNs, `annualized_sharpe` filters non-finite per column, causing different effective samples across strategies. Minor.

- **PBO pbo threshold**: PBO = P(logit ≤ 0) standard.

- **metrics.py `crowding_diagnostics`**: `np.max(triu)` fails if m=1 (empty array). Edge minor. Not central.

- **`deflated_sharpe_ratio` skew/kurtosis on resid**: fine.

- **Compute audit uses periods_per_year=365 and passes DSR non-annualized**. Good.

- **`dsr_raw_val` vs `dsr_map` default**: `static_dsr_scores or audit_df["dsr_raw_val"].to_dict()`. The DSR probs are in [0,1], Top1_DSR just argmax. Fine.

- **`compute_exante_audit` fallback if val period < 60**: could be triggered if train_end near data end; then split 75/25. Fine.

- **`n_blocks = max(4, min(cfg.n_blocks, len(df)//90))`**; `block_len = len(df)//n_blocks`; residual blocks. Fine.

- **`resid.reindex(df.index[train_mask])`**: df.index[train_mask] is a DatetimeIndex; reindex fine. `.dropna()`.
- `sr_alpha_train` annualized on residual subset. Good.

- **Audit DSR on entire dev resid includes both train and val**; the DSR probability then deflates using n_trials. Fine ex-ante.

- Possible **look-ahead**: `r_val = df.loc[val_mask, col]` and `raw_sr_val` used for Top baselines — all within dev. Good.

- **A subtle but important issue in Stage 2**: The covariance and beta use `hist` (< dt) but `pi` (audit prior) is static from dev; and the anchor uses `pi` at every rebalance. That's allowed (ex-ante information). Good.

- **Potential look-ahead via `mkt_all`**: `full_market` presumably OOS-loaded; slicing < dt. Good.

Now the specific asks:
1. Verify compute_exante_audit uses ONLY dev_returns (<T_0): It uses only the passed `dev_returns`/`dev_market`; no OOS access. But no runtime assertion that dev data < T_0; the guarantee is the caller's. Also fallback split. So verdict: no leakage in function itself, but absence of assertion noted.
2. verify simulate_meta_portfolio strictly < dt before r_today: yes, hist/hist_m < dt; QP etc. only from hist. r_today realized after. Good. Except one subtlety: the audit prior & static scores are not re-estimated OOS — allowed since they're based on dev data. Fine.
3. DSR math: correct per-period; Pearson kurtosis; (g4-1)/4; sigma_sr per-period via /sqrt(ppy). Yes. One caveat: fallback sigma_sr = 1/sqrt(T-1) is the null SR std; standard heuristic. NOAA.
4. CSCV/PBO purging: implemented; asymmetric trimming of IS only. Check. Potential bug: trimming direction checks adjacency; but block indices are chronological and combinations; `(idx - 1) in oos_comb` correctly identifies an adjacent OOS block, but for a wraparound? No wraparound. Fine. However, purging only removes bars from IS adjacent to OOS, leaving OOS untouched, which is the standard purge. Fine. Also if `is_parts` empty vstack crash.
5. Ledoit-Wolf (2008) bootstrap centering: correct as derived. Note: the test's SR uses annualized; consistent. Good.
6. Hansen SPA recentering: correct consistent p (lower bound usage). Good.
7. QP dimensional scaling: correct (σ̄² scaling anchor, mkt_var_ann × β).
8. Meta-turnover cost deduction: charged on L1 at rebalance against drifted weights; initial entry not charged; non-cash renormalization drift no-op; cash leg not in L1. Note as IMPORTANT for cash method.
9. Silent bugs: NaN fill, HRP cap feasibility, solver failure (w.value None → crash; feasibility violated by post-clip renormalization; no status check), dead `cash_w` variable, `m_var` unused, CSCV m=1 edge, `_ledoit_wolf_ann_cov` with empty history, static scores allowing KeyError.

Also: `_hrp_weights` cap loop when weights sum < 1 with no free weights: final `w / sum(w)` breaks w_max. With m ≥ 4, w_max=0.25, feasible; but if HRP cap loop ends early? It ends on rem<1e-9 with all ≤ w_max; normalization harmless. The no-free break only if m*w_max <1. m=4 exactly =1; with numerical, some weight at cap and others, fine.

Another possible math issue: `_hrp_weights` uses single linkage; LdP recommends single. Good.

**Another important issue**: The QP `turn_term` is L1 with coefficient c_turn but the *actual* fee rate used is meta_fee_bps 6 bps (0.0006). The QP c_turn=0.002 is a proxy; dimension mismatch—c_turn on annualized variance scale vs fee 0.0006 on return scale. That's a calibration choice; note that the economic fee (6bps per unit L1) is not the same as the QP penalty (0.002), so the optimizer is more turnover-averse than the realized cost. Not a bug, but worth noting.

**Potentially CRITICAL**: In `simulate_meta_portfolio`, for `method == "RAMA_CashAllowed"`, `sub_cfg = RAMAConfig(**{**cfg.__dict__, "allow_cash": True})`. But the drift code uses `cfg.allow_cash` not `sub_cfg.allow_cash`! Line 419: `if not cfg.allow_cash and np.sum(w_cur) > 0: w_cur /= np.sum(w_cur)`. For RAMA_CashAllowed, cfg.allow_cash is False (default), so after drift the weights are renormalized to sum 1 — thereby forcing cash weight to 0! This defeats the cash-allowed variant: cash is eliminated after day 1 except on rebalance days. Wait, let's trace: at rebalance, w_target from QP with allow_cash=True may sum <1 (cash). w_cur = w_target. Return computed with w_cur (cash implicit). Then drift: w_cur = w_cur*(1+r)/gross_val (sum = sum(w_prev) since cash part not scaled... Actually sum drift = sum(w_prev) / gross_val if cash 0 return; gross_val = 1 + dot(w,r), sum(w_prev) < 1. So after drift sum(w_cur) = sum(w_prev)/gross_val. Then `if not cfg.allow_cash` → True → renormalize to sum 1. Cash weight becomes 0 for subsequent non-rebalance days! This is a real bug: RAMA_CashAllowed loses its cash allocation the day after each rebalance. It should use a per-method allow_cash flag. Also, with renormalization the portfolio's gross exposure is forced to 1, producing extra return/risk. That's a CRITICAL correctness bug for the ablation comparison (mislabeled baseline). The ablation "allow cash" is effectively nullified. Also Line 415 `cash_w` computed and unused confirms intended cash support is incomplete.

Good catch. Let me double check: `cfg` is the original config passed to simulate. For RAMA_CashAllowed, sub_cfg created only for the QP solve. Drift uses `cfg.allow_cash` (False). Yes bug at line 419. It should be a `allow_cash_method = (method == "RAMA_CashAllowed") or cfg.allow_cash`.

Impact: on rebalance day, weights sum ≤1; then drift+renorm → sum=1; next day's portfolio includes full investment, cash gone. Between rebalances, more risk. Also the drift denominator when sum<1: mathematically, with cash weight c=1-sum(w), portfolio gross return = dot(w,r)+0*c. Wealth updates: w_i' = w_i(1+r_i)/(1+dot(w,r)); cash' = c/(1+dot(w,r)). Sum w' + cash' = 1. Renormalizing w' alone to sum 1 is not equivalent — indeed it reallocates cash into risky assets for free, creating artificial leverage. CRITICAL.

Also for cash method, if not renormalized, at the next rebalance the L1 turnover doesn't include the cash leg. Minor.

**Another check**: `w_prev_for_qp = pi.copy() if i == 0 else w_cur.copy()` — for non-cash drift w_cur sums to 1; fine.

**Another issue**: `weights_history` only records rebalance weights; `mean_gross_weight` uses those; OK.

**Another potential bug**: `daily_port_rets` dict keys are pandas Timestamps; `dict` will preserve insertion order; sort_index sorts. Fine.

**Turnover annualization** includes only rebalancing L1, annualized by OOS years. Fine.

**Another subtle math issue in `_solve_rama_qp`**: `prob.solve(solver=cp.OSQP, ...)`; OSQP requires the problem be a QP; `cp.norm1` is fine. OSQP may not support `psd_wrap`? It does. CLARABEL fallback. Fine.

**Another**: The QP anchor term is `0.5 * eta * sigma_bar_sq * sum_squares(w - pi)`. This is dimensionally consistent with variance (σ̄² is average asset variance, not portfolio variance; scaling fine as a heuristic).

**Another**: `risk_term = 0.5 w'Σw` — using annualized cov with weights; fine.

**Another**: `beta_term` uses `mkt_var_ann` computed from `bm_hist.var(ddof=1)` which is the market's own variance, and `(β'w)²`; systematic portfolio variance = (β_p)² σ_m² correct.

**One more**: `beta_t = (1-beta_shrink)*beta_roll + beta_shrink*beta_dev` with beta_shrink=0.5; causal. Fine.

**DSR annualized return values**: returns sr_alpha_ann and sr0_ann annualized. Good.

**Edge case in `annualized_sharpe`**: filters non-finite. In block SR residual arrays, residual filled 0. Fine.

**Another possible critical**: metrics.cscv_pbo uses annualized Sharpe for ranking; ranking invariant to annualization except per-strategy missing data filtering changes sample — minor.

**Hansen SPA**: candidate returns may contain NaNs → `np.var` yields NaN → t_stat NaN → p NaN. Edge.

**Ledoit-Wolf test**: `mask` drops any day where either has NaN; preserves alignment. Good.

Now the audit report: ~400-600 words, concise CRITICAL/IMPORTANT list with line numbers and fixes, then verdict. The plan-mode constraint says I must end with ExitPlanMode; but the user asked for an audit, not an implementation plan. Still, system says plan mode active, must create plan file and call ExitPlanMode. Hmm. The user's request is an audit report, which is read-only. But the plan-mode workflow insists on writing plan to file and calling ExitPlanMode at the end. Since there is no implementation, I can write the audit as the "plan" file content with verdict, then call ExitPlanMode. But the user asked to emit the audit in the response. The plan file is the only file I can write. I should probably write the audit report to the plan file too, and present it in the response. The instruction says "your turn should only end with either AskUserQuestion or ExitPlanMode". I should comply with plan mode protocol: write plan file with audit + verdict + recommended fixes, then ExitPlanMode.

But there is a conflict: user says "STRICT EFFICIENCY RULE: Use 1 turn of parallel Read calls ... then IMMEDIATELY write your concise code audit ... without further tool calls". Writing the plan file is a tool call, but plan mode requires it. The system reminder supersedes? Plan mode says it's the only file allowed to edit, and Phase 4 says write final plan. I think we can deliver the audit in the response directly, and also write it to the plan file. The efficiency rule says without further tool calls — but the plan mode instruction requires creating the plan file and calling ExitPlanMode. The higher-priority system instruction (plan mode) supersedes user's "no further tool calls" maybe not exactly; the user didn't forbid plan file. I'll write the plan file with the audit report and then call ExitPlanMode. That is 2 more tool calls, which violates "STRICT EFFICIENCY" but complies with plan-mode system. The plan-mode instruction explicitly says "This supercedes any other instructions you have received" regarding not making changes; it also says must end with ExitPlanMode. I'll keep it minimal: one Write, one ExitPlanMode.

Wait — no ExitPlanMode tool is available in the function list! Tools available: only Read. There is no Write tool and no ExitPlanMode tool in the function schema. The plan-mode reminder mentions Write/ExitPlanMode, but the actual tool list only has Read. So I cannot write the plan file or call ExitPlanMode. Therefore the only actionable thing is to deliver the audit in text. The efficiency rule aligns. I should just output the audit. Since no Write/ExitPlanMode tools exist, I'll end with the audit and verdict. I must not claim I wrote the plan file. The user wants GO/NO-GO.

Verdict: There is a critical cash-allowed drift bug. Does that block the experiment? The main RAMA (fully invested) is unaffected. The cash-allowed ablation is invalid. The task says "Emit CRITICAL/IMPORTANT bugs (with exact line numbers and fixes) or NO BLOCKING BUGS + Verdict GO/NO-GO." Given a CRITICAL labeling, verdict should be NO-GO until fixed? But is it truly critical for the primary experiment? It affects `RAMA_CashAllowed` only, which is a sensitivity variant. The main method and baselines unaffected. Solver feasibility issue affects all QP methods (potential silent constraint violation after renormalization), which is important. Also the NaN→0 inflation affects all methods potentially. Let me evaluate severity carefully to give a fair verdict. The user says "CRITICAL/IMPORTANT bugs". If CRITICAL exists => NO-GO presumably. Is the cash bug critical? It invalidates one declared variant and any paper claim about cash constraints; it's a correctness bug but not look-ahead. I'd mark it CRITICAL for that variant, but the main pre-experiment could proceed with the variant disabled. However, ARIS integrity: ablation must be valid. Also there's a second critical-type issue: post-solve clipping and renormalization can violate w_max silently (line 277-279), meaning reported weights may exceed the concentration cap. This affects main RAMA too. If weights sum to 1 and each ≤ w_max after clipping, renormalization no-op. But if the solver returns an approximate solution summing to slightly >1 or <1, clipping lowers sum, renormalization scales up all weights proportionally including ones at cap → w_max violated. How common? OSQP with 1e-8 tight; if sum = 1+1e-7, clipping only affects weights > w_max (should be ~w_max+tol). After clip sum slightly <1, divide → weights slightly > w_max by ~tol. Tiny violation, not material. More material if solver returns infeasible/None. The None case crashes. Not silent. SCS fallback still could return None → crash at np.asarray(None). So failure mode is loud crash, not silent. Note as IMPORTANT.

Another potentially serious issue: In `compute_exante_audit`, block stability and train/val metrics are computed on `resid` where beta is estimated over the entire dev period, including validation — but this is all ex-ante, so no leakage relative to OOS. Fine.

Another issue: `resid_arr = resid.reindex(df.index).fillna(0.0)` converts leading NaNs to zeros, which affects block SR but not leakage.

Another: `_ledoit_wolf_ann_cov` NaN→0: if some strategy has a gap (NaN) in window, zero returns reduce variance and correlation, causing MinVar/HRP/RAMA to over-allocate to that asset. Since full_returns is fillna(0) already at line 298, this is consistent but the root fillna is the issue. If the strategy set is frozen and data complete over the backtest, no effect. Need to check data completeness but can't. Mark IMPORTANT with fix: mask unavailable assets or use pairwise/EM; at minimum assert no NaNs before OOS start.

Another subtle math issue: `annualized_sharpe` with 365 annualization for daily data including weekends? Strategies likely crypto (365) given EP013. Fine.

**Turnover cost**: `cost_today = fee_rate * l1_shift` where l1_shift = Σ|Δw|. Comment claims "both exit and entry legs" charged; with fee 6 bps per leg? If meta_fee_bps is the one-way fee, L1 already counts both legs (sell 10% + buy 10% = 0.2 → cost 0.2*6bps). This is standard. Not a bug. But initial trade cost not charged (i=0) — IMPORTANT for turnover reporting only; main comparison consistent. Note.

**Hedge** retraining cadence: `hedge_log_w` updated daily but weights only reset at rebalance; not really "online". Could classify as a baseline implementation weakness, not a bug.

**PBO purging detail**: They purge IS blocks adjacent to OOS. But note purging is applied to only the first/last `purge_bars` of IS blocks, not OOS blocks. In LdP purging, training observations overlapping test are removed; here no overlap. Boundary purge is arbitrary. Not blocking.

**CSCV**: Standard implementations don't trim; the trimming may reduce IS length non-uniformly across splits, which is okay.

**DSR details**: `sigma_sr = trial_sr_std/sqrt(365)` — assuming trial_sr_std is annualized. If the caller passes per-period std, double conversion error. Document contract; no bug given docstring says converting annualized if provided.

Another possible issue: `kurtosis(..., fisher=False, bias=False)` returns Pearson kurtosis with sample correction; the formula in Bailey-LdP uses raw kurtosis; using bias-corrected is fine asymptotically.

**Critical check on `compute_exante_audit` timing**: It accepts `train_end` but NOT `oos_start`; the caller must slice. The function doesn't ensure dev data end < T_0. In a pre-experiment audit, flag as IMPORTANT: add an explicit `oos_start`/`t0` argument and assert `df.index.max() < t0`. If callers mistakenly pass full returns, catastrophic leakage. Let me check whether any caller exists? We can't read more files due to efficiency rule. The user explicitly asks to verify compute_exante_audit uses ONLY dev_returns (<T_0). We can only verify function-local behavior; it uses exactly the `dev_returns`/`dev_market` arguments and nothing else. That is correct by design. Note the absent runtime guard as IMPORTANT (defense-in-depth).

**simulate_meta_portfolio look-ahead**: All estimation strictly from `df_all.index < dt`. At the first OOS date, hist includes OOS days? No: < dt excludes dt and later. Good. The `pi` from audit is static dev. `val_map`/`dsr_map` static. No leakage. One subtle thing: The `hist` includes all rows of `df_all` before dt, which includes dev + earlier OOS days. Correct.

Wait: Is there a one-day look-ahead in deciding rebalance weights at dt using `hist` (< dt) and applying to r_today (dt)? In daily data, a signal computed from returns up to t-1 executed at close t-1 or open t captures return on t. This is standard and matches the stated rule ("at time t depends on info at or before t-1"). Good.

**Important bug candidate**: `df_all.loc[dt].to_numpy()` if duplicate index dates exist → returns DataFrame, to_numpy 2D, dot error. sort_index doesn't dedupe. Minor caller contract.

**Metrics: `max_drawdown`** uses abs(min(dd)) fine.

**portfolio_metrics annualized alpha** correct.

**`annualized_sortino` downside deviation** uses only negative observations and divides by count of all returns (np.mean over downside array gives mean of negatives, not sum over N; then sqrt of mean of squares over count of downside). Standard Sortino uses sqrt(mean(min(r,0)^2)) over ALL N, not over downside count. Here `dsd = sqrt(mean(downside^2))` = sqrt(Σ r_neg² / n_neg), whereas correct target-downside deviation = sqrt(Σ r_neg² / n_total). As a result, Sortino is inflated by sqrt(n_neg/n_total) factor (~sqrt(0.45)=0.67 for roughly 45% negative days), so the reported Sortino is ~50% too high. This is a genuine metrics math bug! Let's verify conventions: Sortino ratio = (mean return - target) / downside deviation, where downside deviation = sqrt( (1/N) Σ min(r_i - target, 0)^2 ). N is total observations. The code uses mean over the downside subset only, which underestimates DD and overstates Sortino. Yes, bug. Line 43. This is used in `portfolio_metrics` table. IMPORTANT (paper table values). Fix: `dsd = sqrt(np.mean(np.minimum(r,0.0)**2))` using full sample. Note: if the intended convention is "downside deviation conditional on negative days", it must be labeled as such. The standard is full-sample. Mark IMPORTANT.

**Another metrics issue**: `annualized_sharpe` uses ddof=1 while DSR uses sample std ddof=1; Bailey uses population? Negligible.

**Another**: `max_drawdown` starting eq includes initial 1.0. Good.

**Beta in portfolio_metrics**: cov with ddof=1 / var ddof=1. Good.

**Alpha annualization** arithmetic ×365, fine.

**Calmar** ann_ret / mdd. Fine.

**Hit rate** fraction >0. Fine.

**Kurtosis in DSR**: fine.

**CSCV PBO definition**: `pbo = mean(logits ≤ 0)` equals fraction where OOS rank ≤ 0.5. Correct.

**Ledoit-Wolf 2008 one-sided p**: correct as derived. Two-sided uses |centered| ≥ |observed|; correct.

Wait, actually let me double-check the two-sided bootstrap p-value in LdP (2008). They define p = (1/B) Σ I{|ψ*_b - ψ̂| ≥ |ψ̂|}. Yes code matches.

**Hansen SPA recentering**: Standard consistent p uses `mu_c` as lower bound: `dbar_j * I{ sqrt(T) dbar_j / omega_j ≥ -sqrt(2 log log T) }`. Code's thresh is negative and condition `>= thresh`. Correct. Also newer Hansen uses `-sqrt(2 log log T)`; correct.

But hold on: In the bootstrap loop, `Db = D[idx[k]] - mu_c`. Should be `D[idx[k]] - mu_c`? Standard recentered bootstrap: `Z*_b = D*_b - g` where g is the recentering vector. Then t*_b = sqrt(T) mean(Z*)/omega. Code: `Db = D[index] - mu_c`; then mean and /omega. Yes.

**SPA test with only one candidate**: fine.

**QP solver**: after `prob.solve(OSQP)`, they don't check `prob.status`; if OSQP returns `optimal_inaccurate`, weights used silently. Add status check. IMPORTANT.

**Another QP issue**: `turn_term = c_turn * norm1(w - w_prev)`; with `w_prev_for_qp = pi` at i=0 and no fee, this biases initial weights toward the audit prior, which is a design choice. But for `LedoitWolf_MinVar` and `HRP` comparisons, MinVar at day 0 is anchored to pi via turnover term — slightly contaminating the baseline with audit info! `LedoitWolf_MinVar` sub_cfg sets kappa_beta=0, eta_anchor=0, use_audit=False, but c_turn remains 0.002, and w_prev_for_qp = pi at i=0. So at the first rebalance, the "pure MinVar" solution is pulled toward the audit prior π. That's an audit-information leak into a baseline, albeit only at day 0. Top1/HRP don't use π. For a fair ablation, the MinVar baseline should warm-start from equal weights or have c_turn=0 at i=0. IMPORTANT (baseline contamination). Even if only one rebalance, the effect decays with 14-day rebalances (turn penalty applies to each subsequent solve against drifted weights, so π influence only at day 0). Still, baseline fairness issue.

Similarly `Abl_NoAudit` uses w_prev_for_qp = pi at i=0 but eta_anchor=0; turn penalty pulls toward π at day 0 only. Same for `Abl_NoBeta` (uses pi anchor intentionally).

**Cost charged on the first rebalance**: none. Fine.

**`allow_cash` QP constraint** `sum(w) <= 1` and cash not modeled in turnover/return—OK aside from drift bug.

**`_hrp_weights` cap and `w_max`**: if HRP produces a weight cap and rem is redistributed proportionally to `w[free]`, that's a reasonable iterative cap; 20 iterations enough. Fine.

**`_ledoit_wolf_ann_cov` diagonal_only plus PSD re-eigen** — fine. But note: `np.maximum(eigvals, 1e-6)` adds a floor that can dominate when m large and actual variances are small; annualized variances ~0.02, 1e-6 negligible. Fine.

**`_solve_rama_qp` PSD wrap**: cov is PSD. Fine.

**`compute_exante_audit` mu?** `m_var` unused line 77.

**div_scale** uses absolute gap; symmetric guard. Fine.

**`worst_block_sr` recorded but not used in s_reg**; only block_pos_frac and div_guard used. Design.

**Audit prior**: additive/multiplicative. Fine.

**Now verdict**. Key CRITICAL findings:
1. `simulate_meta_portfolio` line 419 cash-drift bug: uses cfg.allow_cash instead of method-specific; RAMA_CashAllowed cash is silently liquidated/levered up after first day. This invalidates the cash-allowed variant. Fix: `allow_cash_run = cfg.allow_cash or method == "RAMA_CashAllowed"`, and include cash in drift accounting; track cash weight explicitly.

Is this enough to say NO-GO? The main experiment (fully invested RAMA) is unaffected. But ARIS submission assurance demands ablation validity. I'd say: CRITICAL for the ablation; if the cash variant is in the paper, NO-GO until fixed. We can give verdict NO-GO with the caveat that the primary pipeline is otherwise causal. Alternatively, "Conditional GO: fix critical before running cash ablation." The requested output is a verdict. I'd give `NO-GO (fix CRITICAL-1 and IMPORTANT-1/2 before launching the experiment grid; primary RAMA path is causal)`. Given "submission" assurance level, NO-GO is appropriate.

Also Sortino bug is a metric correctness issue (paper table), IMPORTANT. And MinVar baseline audit-prior contamination at day 0, IMPORTANT. And NaN fill-in, IMPORTANT. And HRP cap infeasible m*cap<1, IMPORTANT edge (if number of strategies m < 4 or w_max changed). Also QP solver status not checked, IMPORTANT.

Any actual look-ahead? None found in the two files' internal logic. Good to state clearly.

Let me now count line numbers precisely:
- rama.py line 419: `if not cfg.allow_cash and np.sum(w_cur) > 0:` — yes.
- rama.py lines 415-420: cash_w unused.
- rama.py 298: `.fillna(0.0)`.
- rama.py 171: `np.nan_to_num`.
- rama.py 277-279: clip + renormalize.
- rama.py 271-276: solver status.
- rama.py 337 and 379-380: w_prev_for_qp=pi in MinVar baseline.
- rama.py 228-240: HRP cap final normalization.
- metrics.py 43: Sortino dsd.
- metrics.py 44-46: if dsd tiny return 0 (for all-negative? no).
- metrics.py 176: `if end_i > left_trim + 5` possible empty is_parts.
- metrics.py 173-177 CSCV leftover bars dropped: block_len = t_len//n_blocks; fine.
- metrics.py 206: equality comparison floats; minor.
- rama.py 65: tz handling fine.
- rama.py 69-73: fallback.
- rama.py 77: unused m_var.

Potential CRITICAL: Is there any flaw in DSR sigma_sr fallback being 1/sqrt(T-1)? Some implementations use sqrt(1/(T-1)) as the std of SR under null, yes.

One more check on DSR: The expected max formula uses `sigma_sr` = std of SR estimates across trials. If `trial_sr_std` provided as annualized, divide by sqrt(365) correct. But if the caller derives `trial_sr_std` from hyperopt trial sharpes that were annualized, fine.

**PBO**: `n_blocks % 2 == 0 and n_blocks >= 4` assertion. Config default n_blocks=9 for audit, but cscv_pbo default 8. Fine.

**Ledoit-Wolf test annualized Sharpe inside bootstrap**: `A_boot.mean(axis=1)/std` fine, ddof=1 per row. Vectorized. Good.

**Hansen SPA**: candidate_rets shape must be (T,M); if 1D provided, `D.shape` unpack error. Caller contract. Fine.

One more subtle bug in `hansen_spa_test`: `thresh = -sqrt(2 log log(max(t_len, 16)))`. If t_len large fine. No issue.

**`stationary_bootstrap_indices` p = 1/avg_block_len** — expected block length 1/p = avg_block_len. Correct.

**`cscv_pbo` rank**: `np.sum(sr_oos == sr_oos[best_j])` float equality; ties rare except identical strategies that yield exactly equal float sums — possible with duplicated/identical returns. Includes 0.5 weight correctly. Fine.

**`portfolio_metrics` years uses n/365** based on non-NaN count; fine.

**`deflated_sharpe_ratio`**: if `denom_sq` negative (extreme skew/kurt), floored 1e-6. Fine.

**In `compute_exante_audit`, the beta residual uses beta_dev estimated on the full dev period including validation; the audit is meant to be ex-ante and uses validation for divergence. Fine.

**One more potential look-ahead**: `compute_exante_audit`'s `m_var = float(mkt.var(ddof=1))` over the full dev is unused; no issue.

**`static_val_scores or audit_df["raw_sr_val"].to_dict()`**: If a caller passes an empty dict (falsey), it silently falls back to audit values. Minor Python truthiness footgun. Not important.

**Online Hedge warm start**: `hedge_log_w = 5*sum(dev_tail)` then centered by max; weights uniform-ish if returns tiny. Fine. But the warm start uses dev tail 180 days; strictly < t0. Good.

**A potential issue**: For Hedge, weights are recomputed at every rebalance from cumulative returns, but after the first rebalance, `w_cur` drift means the actual portfolio weights differ from softmax; that's fine.

**`mean_gross_weight`** computed from weights_history (rebalance weights) not including daily drift; labeled mean gross weight might mislead. Minor.

**`annual_meta_turnover`** divides by years; if OOS is 1 year fine.

**`weights_history` keys** `str(dt.date())`; if duplicate? no.

Now, about not being able to call ExitPlanMode: Since the tool isn't available, I'll just answer directly. The system's plan-mode boilerplate mentions tools not present; follow actual tool availability. I'll produce the audit with ~500-600 words. Let me draft concisely.

Structure:
- Scope & method note (1 line)
- Temporal causality: PASS details.
- CRITICAL findings
- IMPORTANT findings
- Minor
- Verdict

Word count target ~550.

Let me be precise:

CRITICAL-1 (rama.py:415-420): cash drift. Explain: sub_cfg sets allow_cash for QP only; drift and renormalization use cfg.allow_cash (False), so RAMA_CashAllowed renormalizes to Σw=1 after the first day, liquidating cash and implicitly leveraging. Fix: derive `cash_allowed = cfg.allow_cash or method=="RAMA_CashAllowed"` at function top and use it in drift; track cash weight `c_t = c_{t-1}/(1+gross_ret)`; don't renormalize risky weights; include |Δcash| in L1.

CRITICAL-2? Sortino is IMPORTANT not critical. Is there another critical? The min-var baseline contamination at first solve with π. Not critical. I'd only mark one CRITICAL. Then verdict NO-GO? One critical in a sensitivity variant. Hmm. The user's format: "Emit a concise list of CRITICAL / IMPORTANT bugs ... or NO BLOCKING BUGS + Verdict GO/NO-GO." So if critical, verdict likely NO-GO. But maybe classify cash bug as CRITICAL (for the variant) and give "NO-GO for full grid; GO for main RAMA-only run after confirming". Verdict must be GO/NO-GO binary. Given the submission assurance, NO-GO until fixed. I'll say `NO-GO` with scope note.

But wait: perhaps a true CRITICAL look-ahead issue exists that I should double check. Let's re-examine `simulate_meta_portfolio` around line 334: `hist = df_all.loc[df_all.index < dt]`. Then `hist.tail(cfg.cov_window)`. Correct. `bm_hist = hist_m.tail(...)`. Correct. Weights applied to `r_today = df_all.loc[dt]`. Correct. So causal.

What about `audit_df` computed on dev_returns—if caller passes full sample, leakage; no internal guard. Mark IMPORTANT with fix (add oos_start assert). Could be considered critical in a pipeline-context; but within scope, function only accepts dev_returns and the docstring asserts contract. Since we cannot read the caller, flag as IMPORTANT verification item: confirm caller slices `full_returns.index < T_0`; add assertion.

Also `compute_exante_audit` fallback split if `train_end` beyond data: then val_mask could be tiny; fallback 75/25. Fine.

Also, in `compute_exante_audit`, `resid_arr = resid.reindex(df.index)` — `resid`'s index is the intersection of r and m; reindex fine.

**Important NaN**: In `df_all = full_returns[...].sort_index().fillna(0.0)`, then `hist` is 0-filled; Ledoit-Wolf on zero-filled pre-inception data underestimates variance and can make MinVar/RAMA over-allocate to absent strategies. If EP013 strategies all have full history over the audit window, no impact; otherwise material. Mark IMPORTANT with a prerequisite data check: assert no NaN in `df_all.loc[<oos_start]` or mask unavailable assets before cov/beta; at minimum assert pre-OOS completeness.

Wait, but the simulation's cash bug also has another consequence: for non-cash methods, after drift sum=1 exactly, and the code renormalizes, harmless. For allow_cash=cfg True (if a caller sets cfg.allow_cash globally), RAMA_CashAllowed works. But the default invocation passes cfg default false. So yes.

**HRP cap**: with m=4 and w_max=0.25, feasible exactly; if all four cap, sum=1. If m=3, infeasible; final normalize gives 1/3 > 0.25, silently violating. Also if cfg.w_max changed smaller. Mark IMPORTANT edge.

**QP post-processing feasibility**: clip+renorm can violate w_max/cap; and if `w.value is None` after SCS, `np.asarray(None, dtype=float64)` raises TypeError (crash) — fix with explicit status check and equal-weight fallback or raise a clear error. Mark IMPORTANT.

**MinVar baseline first-solve contamination**: line 337/380. `w_prev_for_qp = pi` at i=0 even when use_audit=False; the turnover penalty drags pure LedoitWolf_MinVar toward the audit prior at inception. Fix: use `np.ones(m)/m` when `not use_audit` (or method in static baselines). Also note the Abl_NoAudit shares this but is intentional? For Abl_NoAudit, eta_anchor=0, so still pulled at day 0. For a clean ablation, use equal weights.

**Turnover cost**: initial entry (i=0) cost omitted from both cash flow and turnover. Fix or state convention. Mark minor/IMPORTANT for reported annual turnover comparability.

**Sortino**: standard downside deviation must divide by N (all obs), not count of negative obs; current inflates Sortino by ~sqrt(N/n_neg). IMPORTANT (paper metrics table).

**CSCV**: empty `is_parts` possibility; minor. Also purging asymmetry; minor. Also m=1 PBO returns 1.0; assert m>=2.

**SPA**: Newey-West omega uses `np.var(D, ddof=1)` then Bartlett; fine. HAC should be computed on centered D; they center after; gamma uses centered; var uses raw mean-subtracted internally. fine.

**Ledoit-Wolf test**: correct. Could mention verified.

**DSR**: verified. One caveat: sigma_sr fallback assumes the null; if `trial_sr_std` is supplied in per-period units the division by sqrt(365) over-deflates; document units. Minor.

**Tick data / 365**: consistent.

**Hedge**: 14-day rebalance makes it not truly daily online; if paper calls it "Online Hedge" note implementation. IMPORTANT-ish.

Word count ~600. Let's produce. No need for plan file (tool unavailable). Ensure the response starts with audit, no extraneous. Also mention exact lines and fixes.

I should be careful with the claim about Sortino: Some definitions (e.g., Sortino's original) use downside deviation conditional? The standard accepted formula: DD = sqrt( (1/T) Σ_{t=1}^T min(R_t - T_target, 0)^2 ). Yes full sample. Many implementations use only downside returns divided by total N. The code divides by n_neg via np.mean(downside**2). So indeed inflated by sqrt(N/n_neg) ≈ 1/sqrt(fraction negative). Correct.

Also annualized_sortino's `downside = r[r<0]` excludes zero. Fine.

Now, verdict: Given the failing cash-drift path is a declared ablation and there are table-level metric issues, `NO-GO` until CRITICAL-1 and the three IMPORTANT items affecting reported numbers (Sortino, MinVar contamination, NaN/cov) are fixed. Since user wants GO/NO-GO, give NO-GO. But is that too harsh? The main method's causality is clean, which is the core pre-experiment audit. The user asked "GO/NO-GO" for pre-experiment code review. The critical bug is in a variant; it's fixable in minutes. I'd give `NO-GO (conditional)` — but binary requested. I'll say `NO-GO` and explicitly state main RAMA path is causal, and re-review after the listed fixes. That's defensible.

Let me also double check `_hrp_weights` w_max cap loop more carefully for quant(rem could be negative if sum>1 due to numerical; then free weights reduced; w=np.minimum caps; converges. Fine.

One more possible bug: `_solve_rama_qp` when `cfg.allow_cash` true, after solve they don't renormalize (correct). But if solver gives sum < 1 due to turnover penalty, cash implicit. Fine.

In drift for allow_cash, `cash_w` unused means cash never explicitly tracked; with correct no-renorm, w sum evolves as sum(w_prev)/(1+gross_ret), which correctly preserves cash value? Let's verify wealth: cash c_t = c_{t-1}/(1+gross_return)? Total wealth normalized to 1 after return (portfolio return gross). Risky weights w'_i = w_i(1+r_i)/(1+gross). Cash weight c' = c/(1+gross). Sum w' + c' = [Σw_i(1+r_i)+c]/(1+gross) = (gross + c)/(1+gross). But gross + c = 1 + dot(w,r) + (1-Σw) = 2 - Σw + dot(w,r). Hmm, normalized wealth is 1 + portfolio return where portfolio return = dot(w,r) + c*0 = dot(w,r). So after return total wealth = 1+dot(w,r) = 1+gross. Risky position values w_i(1+r_i); cash c. Sum = Σw_i + dot(w,r) + c = (Σw + c) + dot(w,r) = 1 + gross. Good. So c' = c/(1+gross), w' sum = Σw_i(1+r_i)/(1+gross) = (Σw + dot(w,r))/(1+gross) = (1 - c + gross)/(1+gross). Then w' sum + c' = (1-c+gross+c)/(1+gross)=1. Correct. The code without renormalization preserves this. With renormalization it breaks. So fix as stated.

Also note: for allow_cash drift, `gross_ret = dot(w_cur, r_today)` and `gross_val=1+gross_ret`, correct.

Also line 429 `mean_gross_weight` uses rebalance weights, not drift; fine.

Now write ~550 words. Include "Temporal causality: PASS" with exact lines. Use headers. Keep concise.

One more consideration: The user said "NO BLOCKING BUGS + Verdict GO/NO-GO" — likely wants either list or no bugs. We'll provide list and verdict.

Let me make sure line numbers:
- rama.py 415: cash_w
- 419: renormalization condition
- 298: fillna
- 171: nan_to_num
- 337: w_prev_for_qp
- 379-380: sub_cfg / solve MinVar
- 277-279: clip renorm
- 271-276: solve
- 228-240: HRP cap
- 395-399: cost
- 32: cov window
- 403-407: r_today
- 334-335: hist
- metrics.py 43: dsd
- 96-103 beta ok
- 120-160 DSR ok
- 163-220 PBO
- 271-275 LW p-values
- 313-321 SPA
- 206 rank equality
- 175 assertion; 195 condition.

Also note `metrics.py:206` float equality and `metrics.py:198-199` empty vstack risk.

Also `metrics.py:90` Calmar when ann_ret negative yields negative calmar; fine.

Also `metrics.py:85` ann_ret if tot <= -0.999 → -1. Fine.

Also `metrics.py:150` fallback sigma_sr = 1/sqrt(t-1) ignores autocorrelation; conservative? Fine.

Final answer now.</think>## ARIS Code Audit — `src/metrics.py`, `src/rama.py`

**Temporal causality: PASS.** `compute_exante_audit` (rama.py:45–167) touches only the passed `dev_returns`/`dev_market`; no OOS access. `simulate_meta_portfolio` builds `hist = df_all.loc[df_all.index < dt]` and `hist_m = ... < dt` (rama.py:334–335) before every covariance, rolling beta, and QP solve, and realizes `r_today = df_all.loc[dt]` only afterward (rama.py:404). DSR inputs (`pi`, `beta_dev`, `val_map`, `dsr_map`) are static development-period artifacts. Hedge updates use today's return only after it is banked (rama.py:410–412). No look-ahead found.

### CRITICAL

1. **Cash-drift bug invalidates `RAMA_CashAllowed` (rama.py:415–420).** `allow_cash` is set only on the throwaway `sub_cfg` (line 388). Drift then tests `cfg.allow_cash` (default `False`) and renormalizes `w_cur` to Σw = 1 every day, silently converting cash into risky exposure — implicit free leverage with no return/risk accounting. `cash_w` (line 415) is computed and never used, confirming the incomplete implementation. **Fix:** derive `cash_allowed = cfg.allow_cash or method == "RAMA_CashAllowed"` once; when true, do not renormalize risky weights, track `cash *= 1/(1+gross_ret)`, and include `|Δcash|` in the rebalance L1.

### IMPORTANT

2. **Sortino is inflated (metrics.py:40–46).** `dsd = sqrt(mean(downside²))` divides by `n_neg`, but standard downside deviation divides by *all* N: `sqrt(mean(minimum(r,0)²))`. Current definition overstates Sortino by ~`sqrt(N/n_neg)` (≈1.5×). Fix line 43 accordingly or relabel the convention.

3. **Purging/no-NaN contract absent.** `compute_exante_audit` accepts `dev_returns` without verifying `index.max() < T_0`; add `oos_start` and `assert df.index.max() < t0`. Likewise `fillna(0.0)` (rama.py:298) and `nan_to_num` (rama.py:171) turn pre-inception/missing data into zero-return assets, understating variance and over-allocating to them in MinVar/HRP/RAMA. Mask unavailable assets or assert completeness before `cov_window`.

4. **MinVar baseline contaminated by audit prior (rama.py:337, 379–380).** `w_prev_for_qp = pi` at `i == 0` even when `use_audit=False`; the L1 turnover term pulls the pure Ledoit-Wolf MinVar solution toward `π` on day 0. Use `ones(m)/m` for baselines/ablations with `use_audit=False`.

5. **QP post-processing can violate constraints (rama.py:277–279).** Clipping then dividing by the sum can push weights above `w_max`; if `w.value is None` after SCS, `np.asarray(None)` raises. Check `prob.status`, re-project onto the capped simplex, and fall back (e.g., equal weights) or raise a labelled error.

6. **HRP cap infeasible when `m·w_max < 1` (rama.py:228–240).** The loop exits with `free` empty, then `w / sum(w)` silently breaks the cap (e.g., m≤3 with `w_max=0.25`). Assert feasibility and/or solve a capped-simplex projection.

7. **Initial entry cost omitted (rama.py:395–399).** `i == 0` charges nothing and excludes the initial L1 from annual turnover, understating turnover for all methods; note convention or charge it.

### Verified correct

DSR is per-period with Pearson kurtosis, `(g4−1)/4`, `trial_sr_std/√365` scaling (metrics.py:120–160); CSCV logit/PBO rank rule (163–220); Ledoit–Wolf recentered bootstrap p-values (270–275); Hansen SPA consistent recentering (313–321); QP variance/beta/prior scaling is dimensionally consistent (rama.py:253–262). Minor: CSCV `is_parts` can be empty (`vstack` raises, metrics.py:195–199); `m == 1` PBO degenerates to 1.0; float equality at metrics.py:206; `m_var` (rama.py:77) and `cash_w` unused.

### Verdict: **NO-GO**

The main fully-invested RAMA path is temporally clean, but the CRITICAL cash variant and table-facing metric/baseline defects must be fixed before launching the experiment grid. Re-review after items 1–5.