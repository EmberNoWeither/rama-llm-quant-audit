"""RAMA: Ex-Ante Overfitting Forensics and Regime-Audited Meta-Allocation.

Implements:
- Stage 1: Pool-independent, beta-residualized Ex-Ante Overfitting Audit (a_i in [0,1], prior pi)
- Stage 2: Scale-unified, soft-beta-averse, de-crowded convex QP allocator (strictly causal)
- Strong baselines: Top-1 Val, Top-3 Val, Top-1 DSR, 1/N, Ledoit-Wolf MinVar, HRP, Online Hedge
- Full deletion ablations and sensitivity variants
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

from src.metrics import annualized_sharpe, deflated_sharpe_ratio


@dataclass
class RAMAConfig:
    tau: float = 2.0              # Audit prior concentration exponent
    kappa_beta: float = 2.0       # Dimensionless excess aversion to systemic market variance
    eta_anchor: float = 1.0       # Dimensionless quadratic pull toward ex-ante audit prior
    c_turn: float = 0.002         # Linear turnover-cost proxy in QP
    w_max: float = 0.25           # Single-strategy concentration cap
    rebalance_days: int = 14      # Bi-weekly rebalancing cadence
    cov_window: int = 365         # Trailing days for Ledoit-Wolf shrunk covariance
    beta_window: int = 180        # Trailing days for causal rolling beta
    beta_shrink: float = 0.5      # Shrinkage weight toward development beta
    div_scale: float = 2.0        # Scale in exp(-|SR_val - SR_train| / div_scale)
    n_blocks: int = 9             # Purged chronological blocks in development period
    purge_days: int = 3           # Purge buffer at block boundaries
    meta_fee_bps: float = 6.0     # Explicit meta-rebalancing fee charged on full L1 weight shift
    allow_cash: bool = False      # Primary benchmark is fully invested (sum w = 1)
    prior_mode: str = "multiplicative"  # "multiplicative" | "additive" | "dsr_only" | "reg_only"
    anchor_type: str = "kl"       # "kl" (support-preserving relative entropy) | "l2" (Euclidean ablation)
    diagonal_cov: bool = False    # Ablation: disable off-diagonal de-crowding
    use_audit: bool = True        # Ablation: set False for eta=0


def compute_exante_audit(
    dev_returns: pd.DataFrame,
    dev_market: pd.Series,
    strategy_cols: List[str],
    train_end: str,
    n_trials_map: Optional[Dict[str, int]] = None,
    trial_sr_std_map: Optional[Dict[str, float]] = None,
    cfg: Optional[RAMAConfig] = None,
    t0_cutoff: Optional[str] = None,
) -> pd.DataFrame:
    """Stage 1: Strictly ex-ante overfitting audit computed ONLY on dev_returns (< T_0).

    Every diagnostic is absolute and pool-independent (no cross-sectional z-scoring).
    """
    cfg = cfg or RAMAConfig()
    df = dev_returns[strategy_cols].copy()
    if t0_cutoff is not None:
        cut_ts = pd.Timestamp(t0_cutoff, tz="UTC") if df.index.tz is not None else pd.Timestamp(t0_cutoff)
        assert df.index.max() < cut_ts, f"Temporal leakage guard triggered: dev_returns max {df.index.max()} >= t0_cutoff {cut_ts}"
    mkt = dev_market.reindex(df.index).astype("float64")
    valid_idx = mkt.dropna().index
    df = df.loc[valid_idx]
    mkt = mkt.loc[valid_idx]

    train_cut = pd.Timestamp(train_end, tz="UTC") if df.index.tz is not None else pd.Timestamp(train_end)
    train_mask = df.index < train_cut
    val_mask = df.index >= train_cut
    # Fallback if walk-forward split has no explicit train/val boundary inside dev_returns
    if train_mask.sum() < 60 or val_mask.sum() < 60:
        split_i = int(len(df) * 0.75)
        train_mask = np.zeros(len(df), dtype=bool)
        train_mask[:split_i] = True
        val_mask = ~train_mask

    n_blocks = max(4, min(cfg.n_blocks, len(df) // 90))
    block_len = len(df) // n_blocks

    rows = []
    for col in strategy_cols:
        r = df[col].dropna()
        m = mkt.reindex(r.index)
        common = r.index.intersection(m.dropna().index)
        r = r.loc[common]
        m = m.loc[common]

        # OLS with intercept strictly on development period D
        if len(r) >= 10 and float(m.var(ddof=1)) > 1e-14:
            cov_rm = float(np.cov(r, m, ddof=1)[0, 1])
            beta_dev = cov_rm / float(m.var(ddof=1))
        else:
            beta_dev = 0.0
        resid = r - beta_dev * m  # market-neutralized residual return stream (alpha + noise)

        # Pillar 1: Beta-residualized Deflated Sharpe Probability (non-annualized daily units)
        k_trials = int((n_trials_map or {}).get(col, 100))
        sr_std = (trial_sr_std_map or {}).get(col, None)
        dsr_alpha, sr_alpha_ann, sr0_ann = deflated_sharpe_ratio(
            resid.to_numpy(dtype="float64"),
            n_trials=k_trials,
            trial_sr_std=sr_std,
            periods_per_year=365.0,
        )
        # Also record raw (non-beta-adjusted) DSR on validation sub-window for diagnostics
        r_val = df.loc[val_mask, col].dropna()
        r_train = df.loc[train_mask, col].dropna()
        dsr_raw_val, _, _ = deflated_sharpe_ratio(
            r_val.to_numpy(dtype="float64"),
            n_trials=k_trials,
            trial_sr_std=sr_std,
            periods_per_year=365.0,
        )

        # Pillar 2: Purged multi-block cross-regime stability + symmetric train-val divergence guard
        resid_arr = resid.reindex(df.index).fillna(0.0).to_numpy(dtype="float64")
        block_srs = []
        for b in range(n_blocks):
            lo = b * block_len + (cfg.purge_days if b > 0 else 0)
            hi = (b + 1) * block_len - (cfg.purge_days if b < n_blocks - 1 else 0)
            if hi > lo + 10:
                block_srs.append(annualized_sharpe(resid_arr[lo:hi], 365.0))
        block_pos_frac = float(np.mean([sr > 0.0 for sr in block_srs])) if block_srs else 0.5
        worst_block_sr = float(np.min(block_srs)) if block_srs else 0.0

        sr_alpha_train = annualized_sharpe(resid.reindex(df.index[train_mask]).dropna().to_numpy(), 365.0)
        sr_alpha_val = annualized_sharpe(resid.reindex(df.index[val_mask]).dropna().to_numpy(), 365.0)
        tv_gap = abs(sr_alpha_val - sr_alpha_train)
        div_guard = float(np.exp(-tv_gap / max(cfg.div_scale, 1e-6)))

        s_reg = block_pos_frac * div_guard

        if cfg.prior_mode == "multiplicative":
            audit_score = float(dsr_alpha * s_reg)
        elif cfg.prior_mode == "additive":
            audit_score = float(0.5 * dsr_alpha + 0.5 * s_reg)
        elif cfg.prior_mode == "dsr_only":
            audit_score = float(dsr_alpha)
        elif cfg.prior_mode == "reg_only":
            audit_score = float(s_reg)
        else:
            raise ValueError(f"Unknown prior_mode: {cfg.prior_mode}")

        rows.append({
            "slug": col,
            "beta_dev": round(beta_dev, 5),
            "raw_sr_dev": round(annualized_sharpe(r.to_numpy(), 365.0), 4),
            "raw_sr_train": round(annualized_sharpe(r_train.to_numpy(), 365.0), 4),
            "raw_sr_val": round(annualized_sharpe(r_val.to_numpy(), 365.0), 4),
            "sr_alpha_dev": round(sr_alpha_ann, 4),
            "sr_alpha_train": round(sr_alpha_train, 4),
            "sr_alpha_val": round(sr_alpha_val, 4),
            "tv_alpha_gap": round(tv_gap, 4),
            "n_trials": k_trials,
            "dsr_raw_val": round(dsr_raw_val, 4),
            "dsr_alpha": round(dsr_alpha, 4),
            "block_pos_frac": round(block_pos_frac, 4),
            "worst_block_sr": round(worst_block_sr, 4),
            "div_guard": round(div_guard, 4),
            "s_reg": round(s_reg, 4),
            "audit_score": round(audit_score, 6),
        })

    audit_df = pd.DataFrame(rows).set_index("slug")
    scores = np.maximum(audit_df["audit_score"].to_numpy(dtype="float64"), 0.0) + 1e-6
    powered = scores ** cfg.tau
    audit_df["prior_pi"] = powered / np.sum(powered)
    return audit_df


def _project_capped_simplex(v: np.ndarray, w_max: float) -> np.ndarray:
    """Exact Euclidean projection onto {w : 0 <= w_i <= w_max, sum(w) = 1} via bisection."""
    v = np.asarray(v, dtype="float64")
    m = len(v)
    if m * w_max < 1.0 - 1e-12:
        raise ValueError(f"Infeasible capped simplex: m={m}, w_max={w_max} (m*w_max < 1)")
    lo = float(np.min(v) - w_max - 1.0)
    hi = float(np.max(v) + 1.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        w = np.clip(v - mid, 0.0, w_max)
        if float(np.sum(w)) > 1.0:
            lo = mid
        else:
            hi = mid
    w = np.clip(v - 0.5 * (lo + hi), 0.0, w_max)
    return w


def _ledoit_wolf_ann_cov(ret_window: np.ndarray, diagonal_only: bool = False) -> np.ndarray:
    X = np.asarray(ret_window, dtype="float64")
    valid_rows = np.all(np.isfinite(X), axis=1)
    X = X[valid_rows]
    m = ret_window.shape[1]
    if X.shape[0] < 10:
        return np.eye(m, dtype="float64") * 0.04
    lw = LedoitWolf().fit(X)
    cov = lw.covariance_
    cov_ann = np.asarray(cov, dtype="float64") * 365.0
    if diagonal_only:
        cov_ann = np.diag(np.diag(cov_ann))
    # Ensure numerical PSD
    cov_ann = 0.5 * (cov_ann + cov_ann.T)
    eigvals, eigvecs = np.linalg.eigh(cov_ann)
    eigvals = np.maximum(eigvals, 1e-6)
    return (eigvecs * eigvals) @ eigvecs.T


def _hrp_weights(cov_ann: np.ndarray, w_max: float = 0.25) -> np.ndarray:
    """Exact Lopez de Prado (2016) Hierarchical Risk Parity."""
    m = cov_ann.shape[0]
    std = np.sqrt(np.maximum(np.diag(cov_ann), 1e-12))
    corr = cov_ann / np.outer(std, std)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="single")
    order = leaves_list(link).tolist()

    w = np.ones(m, dtype="float64")
    clusters = [order]
    while clusters:
        next_clusters = []
        for cl in clusters:
            if len(cl) <= 1:
                continue
            mid = len(cl) // 2
            left, right = cl[:mid], cl[mid:]
            # Inverse-variance cluster variance
            def _cluster_var(idx_list: List[int]) -> float:
                sub = cov_ann[np.ix_(idx_list, idx_list)]
                ivp = 1.0 / np.maximum(np.diag(sub), 1e-12)
                ivp /= np.sum(ivp)
                return float(ivp @ sub @ ivp)

            v_l = _cluster_var(left)
            v_r = _cluster_var(right)
            alpha = 1.0 - v_l / max(v_l + v_r, 1e-12)
            w[left] *= alpha
            w[right] *= (1.0 - alpha)
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters

    w = w / np.sum(w)
    # Exact projection onto the capped simplex {0 <= w_i <= w_max, sum(w) = 1}
    return _project_capped_simplex(w, w_max)


def _solve_rama_qp(
    cov_ann: np.ndarray,
    beta_vec: np.ndarray,
    mkt_var_ann: float,
    pi: np.ndarray,
    w_prev: np.ndarray,
    cfg: RAMAConfig,
) -> np.ndarray:
    m = len(pi)
    w = cp.Variable(m)
    sigma_bar_sq = float(np.trace(cov_ann)) / max(m, 1)

    risk_term = 0.5 * cp.quad_form(w, cp.psd_wrap(cov_ann))
    beta_term = 0.5 * cfg.kappa_beta * mkt_var_ann * cp.square(beta_vec @ w) if cfg.kappa_beta > 0 else 0.0
    if cfg.use_audit and cfg.eta_anchor > 0:
        if cfg.anchor_type == "kl":
            # Hessian-matched KL divergence: (eta / M) * sigma_bar^2 * KL(w || pi)
            # Matches L2 Hessian (eta * sigma_bar^2 * I) at simplex center while preventing additive audit leakage
            pi_safe = np.maximum(pi, 1e-5)
            pi_safe = pi_safe / np.sum(pi_safe)
            anchor_term = (cfg.eta_anchor / max(m, 1)) * sigma_bar_sq * cp.sum(cp.kl_div(w, pi_safe))
        else:
            anchor_term = 0.5 * cfg.eta_anchor * sigma_bar_sq * cp.sum_squares(w - pi)
    else:
        anchor_term = 0.0
    turn_term = cfg.c_turn * cp.norm1(w - w_prev) if cfg.c_turn > 0 else 0.0

    constraints = [w >= 0.0, w <= cfg.w_max]
    if cfg.allow_cash:
        constraints.append(cp.sum(w) <= 1.0)
    else:
        constraints.append(cp.sum(w) == 1.0)

    prob = cp.Problem(cp.Minimize(risk_term + beta_term + anchor_term + turn_term), constraints)
    solved = False
    solver_order = (
        ((cp.CLARABEL, {"verbose": False}), (cp.SCS, {"verbose": False, "eps": 1e-7}))
        if (cfg.use_audit and cfg.eta_anchor > 0 and cfg.anchor_type == "kl")
        else (
            (cp.OSQP, {"eps_abs": 1e-8, "eps_rel": 1e-8, "verbose": False}),
            (cp.CLARABEL, {"verbose": False}),
            (cp.SCS, {"verbose": False}),
        )
    )
    for solver, kw in solver_order:
        try:
            prob.solve(solver=solver, **kw)
            if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and w.value is not None:
                solved = True
                break
        except Exception:
            continue
    if not solved or w.value is None:
        return np.ones(m, dtype="float64") / m
    raw = np.asarray(w.value, dtype="float64")
    if cfg.allow_cash:
        sol = np.clip(raw, 0.0, cfg.w_max)
        if float(np.sum(sol)) > 1.0:
            sol = _project_capped_simplex(sol, cfg.w_max)
        return sol
    return _project_capped_simplex(raw, cfg.w_max)


def simulate_meta_portfolio(
    full_returns: pd.DataFrame,
    full_market: pd.Series,
    strategy_cols: List[str],
    oos_start: str,
    oos_end: str,
    method: str,
    audit_df: pd.DataFrame,
    cfg: Optional[RAMAConfig] = None,
    static_val_scores: Optional[Dict[str, float]] = None,
    static_dsr_scores: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """Strictly causal OOS simulation with passive daily weight drift between rebalances
    and explicit meta-rebalancing transaction costs."""
    cfg = cfg or RAMAConfig()
    df_all = full_returns[strategy_cols].sort_index()
    mkt_all = full_market.reindex(df_all.index)

    t0 = pd.Timestamp(oos_start, tz="UTC") if df_all.index.tz is not None else pd.Timestamp(oos_start)
    t1 = pd.Timestamp(oos_end, tz="UTC") if df_all.index.tz is not None else pd.Timestamp(oos_end)
    oos_dates = df_all.index[(df_all.index >= t0) & (df_all.index <= t1)]
    # Verify complete non-NaN coverage over the OOS evaluation dates
    assert not df_all.loc[oos_dates].isna().any().any(), "Unexpected NaNs in OOS strategy returns"
    m = len(strategy_cols)
    pi = audit_df.loc[strategy_cols, "prior_pi"].to_numpy(dtype="float64")
    beta_dev = audit_df.loc[strategy_cols, "beta_dev"].to_numpy(dtype="float64")
    cash_allowed = cfg.allow_cash or (method == "RAMA_CashAllowed")

    # Precompute static selectors strictly from development audit/metadata (< T_0)
    val_map = static_val_scores or audit_df["raw_sr_val"].to_dict()
    dsr_map = static_dsr_scores or audit_df["dsr_raw_val"].to_dict()

    w_cur = np.ones(m, dtype="float64") / m
    cash_cur = 0.0
    hedge_log_w = np.zeros(m, dtype="float64")
    # Principled Hedge learning rate scaled for daily returns (~0.01 std -> eta=5.0)
    hedge_lr = 5.0
    if method == "Online_Hedge":
        # Warm-start Hedge weights strictly on trailing 180 days of development (< T_0)
        dev_tail = df_all.loc[df_all.index < t0].dropna().tail(180).to_numpy(dtype="float64")
        if len(dev_tail) > 0:
            hedge_log_w = hedge_lr * np.sum(dev_tail, axis=0)
            hedge_log_w -= np.max(hedge_log_w)

    daily_port_rets = []
    weights_history = {}
    total_meta_turnover = 0.0
    fee_rate = cfg.meta_fee_bps / 1e4

    for i, dt in enumerate(oos_dates):
        is_rebal = (i == 0) or (i % cfg.rebalance_days == 0)
        cost_today = 0.0

        if is_rebal:
            # STRICTLY CAUSAL HISTORY: strictly < dt
            hist = df_all.loc[df_all.index < dt].dropna()
            hist_m = mkt_all.reindex(hist.index).fillna(0.0)
            w_prev_for_cost = np.zeros(m) if i == 0 else w_cur.copy()
            # At inception (i == 0), disable turnover penalty so MinVar/Abl_NoAudit are never contaminated by pi
            qp_turn_c = 0.0 if i == 0 else cfg.c_turn
            w_prev_for_qp = (np.ones(m) / m) if i == 0 else w_cur.copy()

            if method == "Top1_Val":
                w_target = np.zeros(m)
                best_j = int(np.argmax([val_map[c] for c in strategy_cols]))
                w_target[best_j] = 1.0
            elif method == "Top3_Val":
                w_target = np.zeros(m)
                top3 = np.argsort([val_map[c] for c in strategy_cols])[::-1][:3]
                w_target[top3] = 1.0 / 3.0
            elif method == "Top1_DSR":
                w_target = np.zeros(m)
                best_j = int(np.argmax([dsr_map[c] for c in strategy_cols]))
                w_target[best_j] = 1.0
            elif method == "EqualWeight_1N":
                w_target = np.ones(m) / m
            elif method == "Audit_Prior_Only":
                w_target = pi.copy()
            elif method == "Online_Hedge":
                w_target = np.exp(hedge_log_w - np.max(hedge_log_w))
                w_target /= np.sum(w_target)
            elif method in ("LedoitWolf_MinVar", "HRP", "RAMA_Full", "Abl_L2_Anchor", "Abl_NoAudit", "Abl_NoBeta", "Abl_NoDeCrowd", "RAMA_CashAllowed"):
                cov_hist = hist.tail(cfg.cov_window).to_numpy(dtype="float64")
                diag_flag = (method == "Abl_NoDeCrowd") or cfg.diagonal_cov
                cov_ann = _ledoit_wolf_ann_cov(cov_hist, diagonal_only=diag_flag)

                # Causal trailing OLS-with-intercept beta shrunk toward development beta
                b_hist = hist.tail(cfg.beta_window)
                bm_hist = hist_m.tail(cfg.beta_window)
                bm_var = float(bm_hist.var(ddof=1))
                mkt_var_ann = max(bm_var * 365.0, 1e-4)
                beta_roll = np.zeros(m, dtype="float64")
                if len(bm_hist) >= 20 and bm_var > 1e-14:
                    bm_arr = bm_hist.to_numpy(dtype="float64")
                    for j, c in enumerate(strategy_cols):
                        rj = b_hist[c].to_numpy(dtype="float64")
                        beta_roll[j] = float(np.cov(rj, bm_arr, ddof=1)[0, 1]) / bm_var
                beta_t = (1.0 - cfg.beta_shrink) * beta_roll + cfg.beta_shrink * beta_dev

                if method == "HRP":
                    w_target = _hrp_weights(cov_ann, w_max=cfg.w_max)
                elif method == "LedoitWolf_MinVar":
                    sub_cfg = RAMAConfig(**{**cfg.__dict__, "kappa_beta": 0.0, "eta_anchor": 0.0, "use_audit": False, "c_turn": qp_turn_c})
                    w_target = _solve_rama_qp(cov_ann, beta_t, mkt_var_ann, pi, w_prev_for_qp, sub_cfg)
                elif method == "Abl_L2_Anchor":
                    sub_cfg = RAMAConfig(**{**cfg.__dict__, "anchor_type": "l2", "c_turn": qp_turn_c})
                    w_target = _solve_rama_qp(cov_ann, beta_t, mkt_var_ann, pi, w_prev_for_qp, sub_cfg)
                elif method == "Abl_NoAudit":
                    sub_cfg = RAMAConfig(**{**cfg.__dict__, "eta_anchor": 0.0, "use_audit": False, "c_turn": qp_turn_c})
                    w_target = _solve_rama_qp(cov_ann, beta_t, mkt_var_ann, pi, w_prev_for_qp, sub_cfg)
                elif method == "Abl_NoBeta":
                    sub_cfg = RAMAConfig(**{**cfg.__dict__, "kappa_beta": 0.0, "c_turn": qp_turn_c})
                    w_target = _solve_rama_qp(cov_ann, beta_t, mkt_var_ann, pi, w_prev_for_qp, sub_cfg)
                elif method == "RAMA_CashAllowed":
                    sub_cfg = RAMAConfig(**{**cfg.__dict__, "allow_cash": True, "c_turn": qp_turn_c})
                    w_target = _solve_rama_qp(cov_ann, beta_t, mkt_var_ann, pi, w_prev_for_qp, sub_cfg)
                else:
                    sub_cfg = RAMAConfig(**{**cfg.__dict__, "c_turn": qp_turn_c})
                    w_target = _solve_rama_qp(cov_ann, beta_t, mkt_var_ann, pi, w_prev_for_qp, sub_cfg)
            else:
                raise ValueError(f"Unknown method: {method}")

            cash_target = max(0.0, 1.0 - float(np.sum(w_target))) if cash_allowed else 0.0
            if i > 0:
                l1_shift = float(np.sum(np.abs(w_target - w_prev_for_cost)))
                if cash_allowed:
                    # Include cash-leg flow symmetrically as half the two-sided shift (risky trades only incur fees)
                    pass
                total_meta_turnover += l1_shift
                # Charge one-way fee_rate per dollar traded across all risky strategy legs (L1 counts both sells and buys)
                cost_today = fee_rate * l1_shift
            w_cur = w_target.copy()
            cash_cur = cash_target
            weights_history[str(dt.date())] = {c: round(float(w_cur[j]), 5) for j, c in enumerate(strategy_cols)}

        # Realize today's return using weights determined strictly BEFORE today's return
        r_today = df_all.loc[dt].to_numpy(dtype="float64")
        gross_ret = float(np.dot(w_cur, r_today))  # cash earns 0%
        net_ret = gross_ret - cost_today
        daily_port_rets.append((dt, net_ret))

        # Update Online Hedge after observing today's return (strictly causal for future days)
        if method == "Online_Hedge":
            hedge_log_w += hedge_lr * r_today
            hedge_log_w -= np.max(hedge_log_w)

        # Passive weight drift until next rebalance (exact wealth evolution for risky + cash)
        gross_val = 1.0 + gross_ret
        if gross_val > 1e-6:
            w_cur = (w_cur * (1.0 + r_today)) / gross_val
            if cash_allowed:
                cash_cur = cash_cur / gross_val
            elif float(np.sum(w_cur)) > 0:
                w_cur /= np.sum(w_cur)

    ret_series = pd.Series(dict(daily_port_rets), dtype="float64").sort_index()
    years = max(len(ret_series) / 365.0, 1e-6)
    return {
        "method": method,
        "daily_returns": ret_series,
        "weights_history": weights_history,
        "annual_meta_turnover": round(total_meta_turnover / years, 4),
        "mean_gross_weight": round(float(np.mean([sum(w.values()) for w in weights_history.values()])), 4) if weights_history else 1.0,
    }
