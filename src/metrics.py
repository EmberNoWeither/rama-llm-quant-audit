"""Statistical auditing, portfolio performance, and hypothesis-testing utilities.

Implements:
- Standard risk-adjusted metrics (Sharpe, Sortino, Calmar, MaxDD, Alpha, Beta, Turnover)
- Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR)
- Bailey et al. (2017) Combinatorially Symmetric Cross-Validation (CSCV) / PBO
- Politis & Romano (1994) Stationary Block Bootstrap
- Ledoit & Wolf (2008) Studentized Circular Block Bootstrap Sharpe-difference test
- Hansen (2005) Superior Predictive Ability (SPA) test
- Participation Ratio & Eigenvalue Entropy effective number of bets (N_eff)
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

EULER_GAMMA = 0.5772156649015329


def annualized_sharpe(rets: np.ndarray, periods_per_year: float = 365.0) -> float:
    r = np.asarray(rets, dtype="float64")
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd < 1e-12:
        return 0.0
    return float(np.mean(r) / sd * np.sqrt(periods_per_year))


def annualized_sortino(rets: np.ndarray, periods_per_year: float = 365.0) -> float:
    """Standard Sortino ratio with full-sample downside semi-deviation below 0."""
    r = np.asarray(rets, dtype="float64")
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return 0.0
    neg_part = np.minimum(r, 0.0)
    dsd = float(np.sqrt(np.mean(neg_part ** 2)))
    if dsd < 1e-12:
        return annualized_sharpe(r, periods_per_year)
    return float(np.mean(r) / dsd * np.sqrt(periods_per_year))


def max_drawdown(rets: np.ndarray) -> float:
    r = np.asarray(rets, dtype="float64")
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return 0.0
    eq = np.cumprod(1.0 + r)
    eq = np.concatenate([[1.0], eq])
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / np.maximum(peak, 1e-12)
    return float(abs(np.min(dd)))


def portfolio_metrics(
    rets: pd.Series,
    market_rets: Optional[pd.Series] = None,
    periods_per_year: float = 365.0,
) -> Dict[str, float]:
    r = pd.Series(rets, dtype="float64").dropna()
    n = len(r)
    if n < 2:
        return {
            "total_return_pct": 0.0,
            "ann_return_pct": 0.0,
            "ann_vol_pct": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_dd_pct": 0.0,
            "calmar": 0.0,
            "alpha_ann_pct": 0.0,
            "beta": 0.0,
            "r2": 0.0,
            "hit_rate_pct": 0.0,
        }
    vals = r.to_numpy(dtype="float64")
    tot = float(np.prod(1.0 + vals) - 1.0)
    years = n / periods_per_year
    ann_ret = float((1.0 + tot) ** (1.0 / max(years, 1e-6)) - 1.0) if tot > -0.999 else -1.0
    ann_vol = float(np.std(vals, ddof=1) * np.sqrt(periods_per_year))
    sr = annualized_sharpe(vals, periods_per_year)
    so = annualized_sortino(vals, periods_per_year)
    mdd = max_drawdown(vals)
    calmar = float(ann_ret / mdd) if mdd > 1e-9 else 0.0
    hit = float(np.mean(vals > 0.0))

    alpha_ann, beta, r2 = 0.0, 0.0, 0.0
    if market_rets is not None:
        df = pd.concat([r.rename("s"), pd.Series(market_rets, dtype="float64").rename("m")], axis=1).dropna()
        if len(df) >= 5 and df["m"].var(ddof=1) > 1e-14:
            cov = float(np.cov(df["s"], df["m"], ddof=1)[0, 1])
            mvar = float(df["m"].var(ddof=1))
            beta = cov / mvar
            alpha_daily = float(df["s"].mean() - beta * df["m"].mean())
            alpha_ann = alpha_daily * periods_per_year
            corr = float(df["s"].corr(df["m"]))
            r2 = corr ** 2 if np.isfinite(corr) else 0.0

    return {
        "total_return_pct": round(tot * 100.0, 4),
        "ann_return_pct": round(ann_ret * 100.0, 4),
        "ann_vol_pct": round(ann_vol * 100.0, 4),
        "sharpe": round(sr, 4),
        "sortino": round(so, 4),
        "max_dd_pct": round(mdd * 100.0, 4),
        "calmar": round(calmar, 4),
        "alpha_ann_pct": round(alpha_ann * 100.0, 4),
        "beta": round(beta, 4),
        "r2": round(r2, 4),
        "hit_rate_pct": round(hit * 100.0, 2),
    }


def deflated_sharpe_ratio(
    rets: np.ndarray,
    n_trials: int,
    trial_sr_std: Optional[float] = None,
    periods_per_year: float = 365.0,
) -> Tuple[float, float, float]:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio.

    Returns (dsr_prob, sr_non_ann, sr0_non_ann).
    Uses non-annualized per-period Sharpe internally (exact textbook convention),
    converting annualized trial_sr_std to per-period if provided.
    """
    r = np.asarray(rets, dtype="float64")
    r = r[np.isfinite(r)]
    t = len(r)
    if t < 5:
        return 0.5, 0.0, 0.0
    sd = float(np.std(r, ddof=1))
    if sd < 1e-12:
        return 0.5, 0.0, 0.0
    sr_hat = float(np.mean(r) / sd)
    g3 = float(skew(r, bias=False))
    g4 = float(kurtosis(r, fisher=False, bias=False))  # non-excess Pearson kurtosis

    k = max(int(n_trials), 1)
    if k <= 1:
        sr0 = 0.0
    else:
        # Cross-trial std of per-period Sharpe; fallback to 1/sqrt(T) theoretical null std if unknown
        if trial_sr_std is None or not np.isfinite(trial_sr_std) or trial_sr_std <= 0:
            sigma_sr = 1.0 / np.sqrt(max(t - 1, 1))
        else:
            sigma_sr = float(trial_sr_std) / np.sqrt(periods_per_year)
        z1 = norm.ppf(1.0 - 1.0 / k)
        z2 = norm.ppf(1.0 - 1.0 / (k * np.e))
        sr0 = sigma_sr * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)

    denom_sq = 1.0 - g3 * sr_hat + ((g4 - 1.0) / 4.0) * (sr_hat ** 2)
    denom = float(np.sqrt(max(denom_sq, 1e-6)))
    z = (sr_hat - sr0) * np.sqrt(t - 1.0) / denom
    return float(norm.cdf(z)), sr_hat * np.sqrt(periods_per_year), sr0 * np.sqrt(periods_per_year)


def cscv_pbo(
    return_matrix: np.ndarray,
    n_blocks: int = 8,
    purge_bars: int = 3,
) -> Dict[str, float]:
    """Combinatorially Symmetric Cross-Validation (Bailey et al., 2017) with purging.

    return_matrix: shape (T, M) of candidate strategy daily returns.
    Computes PBO = P(OOS rank of IS-best strategy <= median).
    """
    R = np.asarray(return_matrix, dtype="float64")
    t_len, m = R.shape
    assert m >= 2, "CSCV/PBO requires at least 2 candidate strategies"
    assert n_blocks % 2 == 0 and n_blocks >= 4
    block_len = t_len // n_blocks
    blocks = [R[i * block_len : (i + 1) * block_len] for i in range(n_blocks)]

    half = n_blocks // 2
    all_idx = list(range(n_blocks))
    logits = []
    is_best_oos_sr = []
    oos_med_sr = []

    for is_comb in combinations(all_idx, half):
        is_set = set(is_comb)
        oos_comb = [i for i in all_idx if i not in is_set]
        # Purge boundary bars adjacent to a train/test split transition
        is_parts = []
        for idx in is_comb:
            blk = blocks[idx]
            left_trim = purge_bars if (idx - 1) in oos_comb else 0
            right_trim = purge_bars if (idx + 1) in oos_comb else 0
            end_i = len(blk) - right_trim if right_trim > 0 else len(blk)
            if end_i > left_trim + 5:
                is_parts.append(blk[left_trim:end_i])
        oos_parts = [blocks[idx] for idx in oos_comb]
        if not is_parts:
            continue
        R_is = np.vstack(is_parts)
        R_oos = np.vstack(oos_parts)

        sr_is = np.array([annualized_sharpe(R_is[:, j]) for j in range(m)])
        sr_oos = np.array([annualized_sharpe(R_oos[:, j]) for j in range(m)])

        best_j = int(np.argmax(sr_is))
        # Relative rank in (0, 1) of IS-winner inside OOS Sharpe distribution
        rank_oos = (np.sum(sr_oos < sr_oos[best_j] - 1e-12) + 0.5 * np.sum(np.abs(sr_oos - sr_oos[best_j]) <= 1e-12)) / m
        w_bar = float(np.clip(rank_oos, 1.0 / (2.0 * m), 1.0 - 1.0 / (2.0 * m)))
        logits.append(float(np.log(w_bar / (1.0 - w_bar))))
        is_best_oos_sr.append(float(sr_oos[best_j]))
        oos_med_sr.append(float(np.median(sr_oos)))

    logits_arr = np.asarray(logits)
    pbo = float(np.mean(logits_arr <= 0.0))
    return {
        "pbo": round(pbo, 4),
        "n_splits": len(logits),
        "mean_logit": round(float(np.mean(logits_arr)), 4),
        "mean_is_winner_oos_sharpe": round(float(np.mean(is_best_oos_sr)), 4),
        "mean_oos_median_sharpe": round(float(np.mean(oos_med_sr)), 4),
    }


def stationary_bootstrap_indices(
    n: int,
    n_boot: int = 5000,
    avg_block_len: float = 10.0,
    seed: int = 42,
) -> np.ndarray:
    """Politis & Romano (1994) Stationary Bootstrap index matrix of shape (n_boot, n)."""
    rng = np.random.default_rng(seed)
    p = 1.0 / max(avg_block_len, 1.0)
    idx = np.empty((n_boot, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, size=n_boot)
    for t in range(1, n):
        jump = rng.random(n_boot) < p
        next_pos = (idx[:, t - 1] + 1) % n
        rand_pos = rng.integers(0, n, size=n_boot)
        idx[:, t] = np.where(jump, rand_pos, next_pos)
    return idx


def ledoit_wolf_sharpe_test(
    rets_a: np.ndarray,
    rets_b: np.ndarray,
    n_boot: int = 5000,
    avg_block_len: float = 10.0,
    periods_per_year: float = 365.0,
    seed: int = 42,
) -> Dict[str, float]:
    """Ledoit & Wolf (2008) stationary block-bootstrap test for H0: SR(A) == SR(B)."""
    a = np.asarray(rets_a, dtype="float64")
    b = np.asarray(rets_b, dtype="float64")
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    n = len(a)
    if n < 10:
        return {"diff_sharpe": 0.0, "p_value_two_sided": 1.0, "p_value_one_sided": 0.5, "ci95_low": 0.0, "ci95_high": 0.0}

    sr_a = annualized_sharpe(a, periods_per_year)
    sr_b = annualized_sharpe(b, periods_per_year)
    diff_obs = sr_a - sr_b

    idx = stationary_bootstrap_indices(n, n_boot=n_boot, avg_block_len=avg_block_len, seed=seed)
    A_boot = a[idx]
    B_boot = b[idx]

    sr_a_b = (A_boot.mean(axis=1) / np.maximum(A_boot.std(axis=1, ddof=1), 1e-12)) * np.sqrt(periods_per_year)
    sr_b_b = (B_boot.mean(axis=1) / np.maximum(B_boot.std(axis=1, ddof=1), 1e-12)) * np.sqrt(periods_per_year)
    diffs = sr_a_b - sr_b_b
    centered = diffs - diff_obs
    se = float(np.std(diffs, ddof=1))

    p_two = float((np.sum(np.abs(centered) >= abs(diff_obs)) + 1.0) / (n_boot + 1.0))
    p_one = float((np.sum(centered >= diff_obs) + 1.0) / (n_boot + 1.0))
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "sr_a": round(sr_a, 4),
        "sr_b": round(sr_b, 4),
        "diff_sharpe": round(diff_obs, 4),
        "boot_se": round(se, 4),
        "p_value_two_sided": round(p_two, 4),
        "p_value_one_sided": round(p_one, 4),
        "ci95_low": round(float(ci_lo), 4),
        "ci95_high": round(float(ci_hi), 4),
    }


def hansen_spa_test(
    candidate_rets: np.ndarray,
    benchmark_rets: np.ndarray,
    n_boot: int = 5000,
    avg_block_len: float = 10.0,
    seed: int = 42,
) -> Dict[str, float]:
    """Hansen (2005) Superior Predictive Ability (SPA) test over M candidates vs benchmark."""
    C = np.asarray(candidate_rets, dtype="float64")
    b = np.asarray(benchmark_rets, dtype="float64").reshape(-1, 1)
    D = C - b  # T x M excess daily return matrix
    t_len, m = D.shape
    d_bar = D.mean(axis=0)
    # HAC / simple variance estimator with Newey-West lag
    omega2 = np.var(D, axis=0, ddof=1)
    max_lag = int(np.floor(avg_block_len))
    D_c = D - d_bar
    for lag in range(1, max_lag + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        gamma_l = np.mean(D_c[lag:] * D_c[:-lag], axis=0)
        omega2 += 2.0 * w * gamma_l
    omega = np.sqrt(np.maximum(omega2, 1e-12))
    t_stat = float(np.max(np.maximum(0.0, np.sqrt(t_len) * d_bar / omega)))

    # Studentized recentering (Hansen consistent p-value)
    thresh = -np.sqrt(2.0 * np.log(np.log(max(t_len, 16))))
    mu_c = d_bar * (np.sqrt(t_len) * d_bar / omega >= thresh)

    idx = stationary_bootstrap_indices(t_len, n_boot=n_boot, avg_block_len=avg_block_len, seed=seed)
    boot_stats = np.empty(n_boot, dtype="float64")
    for k in range(n_boot):
        Db = D[idx[k]] - mu_c
        tb = np.sqrt(t_len) * Db.mean(axis=0) / omega
        boot_stats[k] = float(np.max(np.maximum(0.0, tb)))

    p_spa = float((np.sum(boot_stats >= t_stat) + 1.0) / (n_boot + 1.0))
    return {
        "spa_stat": round(t_stat, 4),
        "p_value_consistent": round(p_spa, 4),
    }


def crowding_diagnostics(return_df: pd.DataFrame) -> Dict[str, float]:
    """Compute cross-strategy correlation & effective number of independent bets."""
    corr = return_df.corr().fillna(0.0).to_numpy(dtype="float64")
    m = corr.shape[0]
    triu = corr[np.triu_indices(m, k=1)]
    eigvals = np.maximum(np.linalg.eigvalsh(corr), 0.0)
    eigvals_sorted = np.sort(eigvals)[::-1]
    s = float(np.sum(eigvals_sorted))
    p = eigvals_sorted / max(s, 1e-12)
    neff_pr = float((s ** 2) / max(np.sum(eigvals_sorted ** 2), 1e-12))
    neff_ent = float(np.exp(-np.sum(p[p > 1e-12] * np.log(p[p > 1e-12]))))
    return {
        "n_strategies": m,
        "mean_pairwise_corr": round(float(np.mean(triu)), 4),
        "median_pairwise_corr": round(float(np.median(triu)), 4),
        "max_pairwise_corr": round(float(np.max(triu)), 4),
        "min_pairwise_corr": round(float(np.min(triu)), 4),
        "n_eff_participation_ratio": round(neff_pr, 4),
        "n_eff_entropy": round(neff_ent, 4),
        "pc1_var_pct": round(float(p[0] * 100.0), 2),
        "pc1_3_var_pct": round(float(np.sum(p[:3]) * 100.0), 2),
    }
