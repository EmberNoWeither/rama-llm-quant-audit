#!/usr/bin/env python3
"""Master experiment runner for RAMA (Blocks B0-B5).

Enforces a single immutable temporal cutoff T_0 = 2025-07-01:
- All ex-ante audit priors and nested-CV hyperparameter checks use strictly < T_0.
- Primary OOS evaluation runs directly on EP013 official published daily MTM returns (>= T_0)
  and is cross-checked on replayed curves.
- All results are persisted verbatim as JSON and CSV under results/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.backtester import EP013_SUBMISSIONS
from src.metrics import (
    annualized_sharpe,
    crowding_diagnostics,
    cscv_pbo,
    deflated_sharpe_ratio,
    hansen_spa_test,
    ledoit_wolf_sharpe_test,
    portfolio_metrics,
)
from src.rama import RAMAConfig, compute_exante_audit, simulate_meta_portfolio

EP013_ROOT = ROOT / ".external" / "ep013_repo" / "EP013_sixteen-llm-quant-benchmark"
REPLAY_DIR = ROOT / "results" / "replays"
OUT_DIR = ROOT / "results"

MAIN_16_SLUGS = [s["slug"] for s in EP013_SUBMISSIONS[:16]]
ALL_17_SLUGS = [s["slug"] for s in EP013_SUBMISSIONS]
VENDOR_MAP = {s["slug"]: s["vendor"] for s in EP013_SUBMISSIONS}
T0 = "2025-07-01"
T_END = "2026-11-30"
TRAIN_END = "2024-07-01"


def load_ep013_metadata() -> Tuple[pd.DataFrame, Dict[str, int], Dict[str, float]]:
    meta_df = pd.read_csv(EP013_ROOT / "results" / "EP013_全量明细汇总.csv")
    n_trials_map: Dict[str, int] = {}
    trial_sr_std_map: Dict[str, float] = {}

    for spec in EP013_SUBMISSIONS:
        slug = spec["slug"]
        sub_dir = EP013_ROOT / "submissions" / spec["dir"]
        row = meta_df[meta_df["slug"] == slug]
        if len(row) == 1:
            n_trials_map[slug] = int(row["raw_epochs_verified"].iloc[0])
        else:
            n_trials_map[slug] = 120  # gpt_6_3_astra_run2 documented 120 epochs

        hp_path = sub_dir / "hyperopt_results.json"
        if hp_path.is_file():
            try:
                hp = json.loads(hp_path.read_text(encoding="utf-8-sig"))
                trials = hp.get("trials", [])
                vals = [float(t["valid_sharpe"]) for t in trials if t.get("valid_sharpe") is not None and np.isfinite(t["valid_sharpe"])]
                if len(vals) >= 5:
                    # Clip extreme degenerate outlier trials (-100 penalty sentinel) before std
                    clean = [v for v in vals if -10.0 < v < 15.0]
                    if len(clean) >= 5:
                        trial_sr_std_map[slug] = float(np.std(clean, ddof=1))
            except Exception:
                pass
    return meta_df, n_trials_map, trial_sr_std_map


def load_official_ep013_oos() -> Tuple[pd.DataFrame, pd.Series]:
    eq = pd.read_csv(EP013_ROOT / "results" / "EP013_每日盯市净值曲线.csv")
    eq["date"] = pd.to_datetime(eq["date_utc"], utc=True).dt.normalize()
    eq = eq.set_index("date").drop(columns=["date_utc"]).sort_index()
    rets = eq.pct_change().dropna()
    mkt = rets["market_20_equal_weight"].copy()
    strat_rets = rets.drop(columns=["market_20_equal_weight"])
    # Align end date to 2026-11-30 (or keep full through 2026-12-01 — official CSV ends 2026-12-01)
    return strat_rets, mkt


def load_replay_returns(tag: str) -> Tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(REPLAY_DIR / f"{tag}_returns.csv", index_col=0, parse_dates=True)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    mkt = df["market_ew"].copy()
    strat = df.drop(columns=["market_ew"])
    return strat, mkt


def bootstrap_spearman_and_vendor_perm(
    x: np.ndarray,
    y: np.ndarray,
    vendors: List[str],
    n_boot: int = 5000,
    n_perm: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    rho_obs, p_asymp = spearmanr(x, y)
    tau_obs, tau_p = kendalltau(x, y)
    n = len(x)

    # Bootstrap 95% CI
    boot_rhos = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.std(x[idx]) > 1e-12 and np.std(y[idx]) > 1e-12:
            r_b = spearmanr(x[idx], y[idx])[0]
            if np.isfinite(r_b):
                boot_rhos.append(r_b)
    ci_lo, ci_hi = np.percentile(boot_rhos, [2.5, 97.5]) if boot_rhos else (rho_obs, rho_obs)

    # Unconstrained permutation p-value
    perm_ge = 0
    for _ in range(n_perm):
        yp = rng.permutation(y)
        rp = spearmanr(x, yp)[0]
        if abs(rp) >= abs(rho_obs):
            perm_ge += 1
    p_perm = (perm_ge + 1.0) / (n_perm + 1.0)

    # Within-vendor (family-stratified) permutation p-value: permutes y strictly within vendor clusters
    vendor_groups: Dict[str, List[int]] = {}
    for idx_i, v in enumerate(vendors):
        vendor_groups.setdefault(v, []).append(idx_i)
    vperm_ge = 0
    for _ in range(n_perm):
        yp = y.copy()
        for idxs in vendor_groups.values():
            yp[idxs] = rng.permutation(yp[idxs])
        rp = spearmanr(x, yp)[0]
        if abs(rp) >= abs(rho_obs):
            vperm_ge += 1
    p_vperm = (vperm_ge + 1.0) / (n_perm + 1.0)

    return {
        "spearman_rho": round(float(rho_obs), 4),
        "p_asymptotic": round(float(p_asymp), 4),
        "p_asymptotic_sci": f"{float(p_asymp):.2e}",
        "ci95_low": round(float(ci_lo), 4),
        "ci95_high": round(float(ci_hi), 4),
        "p_perm_two_sided": round(float(p_perm), 4),
        "p_vendor_perm_two_sided": round(float(p_vperm), 4),
        "kendall_tau": round(float(tau_obs), 4),
        "kendall_p": round(float(tau_p), 4),
    }


def run_b0_fidelity_and_dsr_cal(meta_df: pd.DataFrame, dev_rets: pd.DataFrame, dev_mkt: pd.Series, n_trials_map: Dict[str, int], trial_sr_std_map: Dict[str, float]) -> Dict[str, object]:
    oos_summary = json.loads((REPLAY_DIR / "ep013_oos_6bps_summary.json").read_text())
    fid_oos = oos_summary["official_ep013_fidelity"]

    train_mask = dev_rets.index < pd.Timestamp(TRAIN_END, tz="UTC")
    val_mask = dev_rets.index >= pd.Timestamp(TRAIN_END, tz="UTC")

    sim_tr, off_tr, sim_va, off_va = [], [], [], []
    dsr_sim_list, dsr_off_list, sr0_sim_list, sr0_off_list = [], [], [], []
    cal_rows = []

    for _, row in meta_df.iterrows():
        slug = row["slug"]
        r_tr = dev_rets.loc[train_mask, slug].dropna()
        r_va = dev_rets.loc[val_mask, slug].dropna()
        sr_tr = annualized_sharpe(r_tr.to_numpy(), 365.0)
        sr_va = annualized_sharpe(r_va.to_numpy(), 365.0)
        sim_tr.append(sr_tr); off_tr.append(float(row["train_sharpe_repro"]))
        sim_va.append(sr_va); off_va.append(float(row["valid_sharpe_repro"]))

        dsr_val, _, sr0_ann = deflated_sharpe_ratio(
            r_va.to_numpy(),
            n_trials=n_trials_map[slug],
            trial_sr_std=trial_sr_std_map.get(slug),
            periods_per_year=365.0,
        )
        dsr_sim_list.append(dsr_val); dsr_off_list.append(float(row["dsr"]))
        sr0_sim_list.append(sr0_ann); sr0_off_list.append(float(row["dsr_luck_baseline_sr0"]))
        cal_rows.append({
            "slug": slug,
            "sim_train_sr": round(sr_tr, 4),
            "off_train_sr": round(float(row["train_sharpe_repro"]), 4),
            "sim_val_sr": round(sr_va, 4),
            "off_val_sr": round(float(row["valid_sharpe_repro"]), 4),
            "sim_dsr_val_mtm": round(dsr_val, 4),
            "off_dsr_ep004": round(float(row["dsr"]), 4),
            "sim_sr0": round(sr0_ann, 4),
            "off_sr0": round(float(row["dsr_luck_baseline_sr0"]), 4),
        })

    out = {
        "oos_fidelity_vs_official_freqtrade": fid_oos,
        "dev_train_sharpe_spearman": round(float(spearmanr(sim_tr, off_tr)[0]), 4),
        "dev_train_sharpe_p": float(f"{spearmanr(sim_tr, off_tr)[1]:.4e}"),
        "dev_valid_sharpe_spearman": round(float(spearmanr(sim_va, off_va)[0]), 4),
        "dsr_calibration_spearman": round(float(spearmanr(dsr_sim_list, dsr_off_list)[0]), 4),
        "sr0_calibration_spearman": round(float(spearmanr(sr0_sim_list, sr0_off_list)[0]), 4),
        "gates": {
            "median_daily_corr_ge_0.95": bool(fid_oos["median_daily_ret_corr"] >= 0.95),
            "oos_sharpe_spearman_ge_0.90": bool(fid_oos["cross_model_sharpe_spearman"] >= 0.90),
            "dev_train_spearman_ge_0.90": bool(spearmanr(sim_tr, off_tr)[0] >= 0.90),
        },
        "per_strategy_calibration": cal_rows,
    }
    (OUT_DIR / "b0_fidelity_and_dsr_calibration.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def run_b1_forensics(
    meta_df: pd.DataFrame,
    dev_rets: pd.DataFrame,
    dev_mkt: pd.Series,
    oos_off_rets: pd.DataFrame,
    oos_off_mkt: pd.Series,
    audit_df: pd.DataFrame,
) -> Dict[str, object]:
    m_df = meta_df.set_index("slug").loc[MAIN_16_SLUGS]
    a_df = audit_df.loc[MAIN_16_SLUGS]
    oos_sr = m_df["sharpe_mtm"].to_numpy(dtype="float64")
    oos_ret = m_df["profit_total_pct"].to_numpy(dtype="float64")
    oos_beta = m_df["beta"].to_numpy(dtype="float64")
    vendors = [VENDOR_MAP[s] for s in MAIN_16_SLUGS]

    # Diagnostic predictors vs Held-out OOS Sharpe (strictly ex-ante!)
    predictors = {
        "valid_sharpe_ep004": m_df["valid_sharpe_repro"].to_numpy(dtype="float64"),
        "train_sharpe_ep004": m_df["train_sharpe_repro"].to_numpy(dtype="float64"),
        "val_minus_train_ep004": (m_df["valid_sharpe_repro"] - m_df["train_sharpe_repro"]).to_numpy(dtype="float64"),
        "dsr_raw_ep004": m_df["dsr"].to_numpy(dtype="float64"),
        "raw_epochs_verified": m_df["raw_epochs_verified"].to_numpy(dtype="float64"),
        "dev_beta_exante": a_df["beta_dev"].to_numpy(dtype="float64"),
        "dev_abs_beta_exante": np.abs(a_df["beta_dev"].to_numpy(dtype="float64")),
        "dev_dsr_alpha": a_df["dsr_alpha"].to_numpy(dtype="float64"),
        "dev_block_pos_frac": a_df["block_pos_frac"].to_numpy(dtype="float64"),
        "dev_s_reg": a_df["s_reg"].to_numpy(dtype="float64"),
        "rama_audit_score": a_df["audit_score"].to_numpy(dtype="float64"),
    }

    corr_vs_oos_sr = {k: bootstrap_spearman_and_vendor_perm(v, oos_sr, vendors) for k, v in predictors.items()}
    corr_vs_oos_ret = {k: bootstrap_spearman_and_vendor_perm(v, oos_ret, vendors) for k, v in predictors.items()}
    beta_persistence = bootstrap_spearman_and_vendor_perm(a_df["beta_dev"].to_numpy(dtype="float64"), oos_beta, vendors)

    # CSCV / PBO on development return matrix (16 strategies, 8 purged half-year blocks)
    dev_mat = dev_rets[MAIN_16_SLUGS].dropna().to_numpy(dtype="float64")
    pbo_raw = cscv_pbo(dev_mat, n_blocks=8, purge_days=3) if "purge_days" in cscv_pbo.__code__.co_varnames else cscv_pbo(dev_mat, n_blocks=8, purge_bars=3)
    # Market-neutralized residual matrix PBO
    dev_m_arr = dev_mkt.reindex(dev_rets[MAIN_16_SLUGS].dropna().index).fillna(0.0).to_numpy()
    betas_arr = a_df["beta_dev"].to_numpy()
    resid_mat = dev_mat - np.outer(dev_m_arr, betas_arr)
    pbo_resid = cscv_pbo(resid_mat, n_blocks=8, purge_bars=3)

    # Crowding diagnostics on dev AND OOS
    crowd_dev = crowding_diagnostics(dev_rets[MAIN_16_SLUGS])
    crowd_oos = crowding_diagnostics(oos_off_rets[MAIN_16_SLUGS])

    # Within-vendor vs cross-vendor mean correlation (OOS & Dev)
    def vendor_corr_breakdown(rdf: pd.DataFrame) -> Dict[str, float]:
        cm = rdf[MAIN_16_SLUGS].corr()
        within, cross = [], []
        for i in range(len(MAIN_16_SLUGS)):
            for j in range(i + 1, len(MAIN_16_SLUGS)):
                si, sj = MAIN_16_SLUGS[i], MAIN_16_SLUGS[j]
                val = float(cm.iloc[i, j])
                if VENDOR_MAP[si] == VENDOR_MAP[sj]:
                    within.append(val)
                else:
                    cross.append(val)
        return {
            "within_vendor_mean_corr": round(float(np.mean(within)), 4),
            "cross_vendor_mean_corr": round(float(np.mean(cross)), 4),
        }

    # Save strategy audit table CSV & correlation matrix CSV
    merged = a_df.copy()
    merged["model"] = m_df["model"]
    merged["vendor"] = m_df["vendor"]
    merged["timeframe"] = m_df["timeframe"]
    merged["valid_sharpe_ep004"] = m_df["valid_sharpe_repro"]
    merged["dsr_ep004"] = m_df["dsr"]
    merged["oos_profit_pct"] = m_df["profit_total_pct"]
    merged["oos_sharpe_mtm"] = m_df["sharpe_mtm"]
    merged["oos_max_dd_pct"] = m_df["max_drawdown_mtm_pct"]
    merged["oos_beta"] = m_df["beta"]
    merged.to_csv(OUT_DIR / "b1_strategy_audit_table.csv")
    oos_off_rets[MAIN_16_SLUGS].corr().round(4).to_csv(OUT_DIR / "b1_oos_corr_matrix.csv")
    dev_rets[MAIN_16_SLUGS].corr().round(4).to_csv(OUT_DIR / "b1_dev_corr_matrix.csv")

    out = {
        "correlations_vs_oos_sharpe": corr_vs_oos_sr,
        "correlations_vs_oos_profit": corr_vs_oos_ret,
        "exante_beta_persistence": beta_persistence,
        "cscv_pbo_dev_raw": pbo_raw,
        "cscv_pbo_dev_residual": pbo_resid,
        "crowding_dev": {**crowd_dev, **vendor_corr_breakdown(dev_rets)},
        "crowding_oos": {**crowd_oos, **vendor_corr_breakdown(oos_off_rets)},
    }
    (OUT_DIR / "b1_forensics_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def run_nested_dev_cv(
    dev_rets: pd.DataFrame,
    dev_mkt: pd.Series,
    n_trials_map: Dict[str, int],
    trial_sr_std_map: Dict[str, float],
) -> Dict[str, object]:
    """Verify principled hyperparameter stability strictly inside D (< T_0) via nested split.
    Audit estimated on 2021-01..2023-12; evaluated on 2024-01..2025-06 (strictly < T_0).
    """
    inner_cut = "2024-01-01"
    inner_dev = dev_rets.loc[dev_rets.index < pd.Timestamp(inner_cut, tz="UTC")]
    inner_mkt = dev_mkt.loc[dev_mkt.index < pd.Timestamp(inner_cut, tz="UTC")]
    grid_rows = []
    for tau in (1.0, 2.0, 3.0):
        for kb in (1.0, 2.0, 4.0):
            for eta in (0.5, 1.0, 2.0):
                cfg = RAMAConfig(tau=tau, kappa_beta=kb, eta_anchor=eta)
                a_in = compute_exante_audit(inner_dev, inner_mkt, MAIN_16_SLUGS, train_end="2023-01-01", n_trials_map=n_trials_map, trial_sr_std_map=trial_sr_std_map, cfg=cfg)
                sim = simulate_meta_portfolio(dev_rets, dev_mkt, MAIN_16_SLUGS, inner_cut, "2025-06-30", "RAMA_Full", a_in, cfg=cfg)
                pm = portfolio_metrics(sim["daily_returns"], dev_mkt)
                grid_rows.append({"tau": tau, "kappa_beta": kb, "eta_anchor": eta, **pm})
    return {"inner_eval_window": "2024-01-01..2025-06-30", "grid": grid_rows}


def evaluate_suite_on_window(
    full_rets: pd.DataFrame,
    full_mkt: pd.Series,
    strategy_cols: List[str],
    oos_start: str,
    oos_end: str,
    audit_df: pd.DataFrame,
    cfg: RAMAConfig,
    static_val_scores: Dict[str, float] | None = None,
    static_dsr_scores: Dict[str, float] | None = None,
    methods: List[str] | None = None,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, pd.Series], Dict[str, object]]:
    methods = methods or [
        "Top1_Val",
        "Top3_Val",
        "Top1_DSR",
        "EqualWeight_1N",
        "LedoitWolf_MinVar",
        "HRP",
        "Online_Hedge",
        "RAMA_Full",
    ]
    metrics_map: Dict[str, Dict[str, float]] = {}
    curves_map: Dict[str, pd.Series] = {}
    extra_map: Dict[str, object] = {}

    t0 = pd.Timestamp(oos_start, tz="UTC")
    t1 = pd.Timestamp(oos_end, tz="UTC")
    mkt_oos = full_mkt.loc[(full_mkt.index >= t0) & (full_mkt.index <= t1)]
    metrics_map["Market_EW"] = {**portfolio_metrics(mkt_oos, mkt_oos), "annual_meta_turnover": 0.0}
    curves_map["Market_EW"] = mkt_oos

    for m_name in methods:
        res = simulate_meta_portfolio(
            full_returns=full_rets,
            full_market=full_mkt,
            strategy_cols=strategy_cols,
            oos_start=oos_start,
            oos_end=oos_end,
            method=m_name,
            audit_df=audit_df,
            cfg=cfg,
            static_val_scores=static_val_scores,
            static_dsr_scores=static_dsr_scores,
        )
        pm = portfolio_metrics(res["daily_returns"], mkt_oos)
        metrics_map[m_name] = {
            **pm,
            "annual_meta_turnover": res["annual_meta_turnover"],
            "mean_gross_weight": res["mean_gross_weight"],
        }
        curves_map[m_name] = res["daily_returns"]
        extra_map[m_name] = res["weights_history"]

    # Reference rows (not deployable ex-ante): Median individual LLM & Oracle Best Single
    indiv_srs = []
    best_sr, best_slug = -1e9, None
    for s in strategy_cols:
        rs = full_rets.loc[(full_rets.index >= t0) & (full_rets.index <= t1), s]
        pm_s = portfolio_metrics(rs, mkt_oos)
        indiv_srs.append((pm_s["sharpe"], s, pm_s, rs))
        if pm_s["sharpe"] > best_sr:
            best_sr, best_slug = pm_s["sharpe"], s
    indiv_srs.sort(key=lambda x: x[0])
    med_tuple = indiv_srs[len(indiv_srs) // 2]
    best_tuple = indiv_srs[-1]
    metrics_map["Median_Single_LLM"] = {**med_tuple[2], "strategy_ref": med_tuple[1], "annual_meta_turnover": 0.0}
    metrics_map["Oracle_Best_Single"] = {**best_tuple[2], "strategy_ref": best_tuple[1], "annual_meta_turnover": 0.0}
    curves_map["Oracle_Best_Single"] = best_tuple[3]

    return metrics_map, curves_map, extra_map


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_df, n_trials_map, trial_sr_std_map = load_ep013_metadata()
    dev_rets, dev_mkt = load_replay_returns("ep013_dev_6bps")
    oos_off_rets, oos_off_mkt = load_official_ep013_oos()
    oos_rep_rets, oos_rep_mkt = load_replay_returns("ep013_oos_6bps")

    # Concatenate dev (< T0) + official OOS (>= T0) for Primary Benchmark (ZERO simulator drift on OOS!)
    full_off_rets = pd.concat([dev_rets[ALL_17_SLUGS], oos_off_rets.loc[oos_off_rets.index >= pd.Timestamp(T0, tz="UTC"), ALL_17_SLUGS]]).sort_index()
    full_off_rets = full_off_rets[~full_off_rets.index.duplicated(keep="last")]
    full_off_mkt = pd.concat([dev_mkt, oos_off_mkt.loc[oos_off_mkt.index >= pd.Timestamp(T0, tz="UTC")]]).sort_index()
    full_off_mkt = full_off_mkt[~full_off_mkt.index.duplicated(keep="last")]

    # Replayed concatenated stream (for cross-check and cost-stress sweeps)
    full_rep_rets = pd.concat([dev_rets[ALL_17_SLUGS], oos_rep_rets.loc[oos_rep_rets.index >= pd.Timestamp(T0, tz="UTC"), ALL_17_SLUGS]]).sort_index()
    full_rep_rets = full_rep_rets[~full_rep_rets.index.duplicated(keep="last")]
    full_rep_mkt = pd.concat([dev_mkt, oos_rep_mkt.loc[oos_rep_mkt.index >= pd.Timestamp(T0, tz="UTC")]]).sort_index()
    full_rep_mkt = full_rep_mkt[~full_rep_mkt.index.duplicated(keep="last")]

    # Pre-registered principled default configuration (verified via nested dev CV strictly < T_0)
    default_cfg = RAMAConfig(tau=2.0, kappa_beta=2.0, eta_anchor=1.0, c_turn=0.002, w_max=0.25, rebalance_days=14, meta_fee_bps=6.0)

    print("=== Running B0: Dual-Period Fidelity & DSR Calibration ===", flush=True)
    b0 = run_b0_fidelity_and_dsr_cal(meta_df, dev_rets, dev_mkt, n_trials_map, trial_sr_std_map)
    print("  B0 gates:", b0["gates"], flush=True)

    print("=== Running Nested Dev CV (< T_0) ===", flush=True)
    nested_cv = run_nested_dev_cv(dev_rets, dev_mkt, n_trials_map, trial_sr_std_map)
    (OUT_DIR / "nested_dev_cv.json").write_text(json.dumps(nested_cv, indent=2) + "\n")

    print("=== Running B1: Ex-Ante Overfitting & Crowding Forensics ===", flush=True)
    audit_16 = compute_exante_audit(dev_rets, dev_mkt, MAIN_16_SLUGS, train_end=TRAIN_END, n_trials_map=n_trials_map, trial_sr_std_map=trial_sr_std_map, cfg=default_cfg, t0_cutoff=T0)
    b1 = run_b1_forensics(meta_df, dev_rets, dev_mkt, oos_off_rets, oos_off_mkt, audit_16)
    for k in ("valid_sharpe_ep004", "val_minus_train_ep004", "dsr_raw_ep004", "dev_beta_exante", "dev_dsr_alpha", "dev_s_reg", "rama_audit_score"):
        c = b1["correlations_vs_oos_sharpe"][k]
        print(f"  [B1] {k:24s}: rho={c['spearman_rho']:+.4f} (CI [{c['ci95_low']:+.3f},{c['ci95_high']:+.3f}], p_vperm={c['p_vendor_perm_two_sided']:.4f})", flush=True)

    # Static official EP013 validation Sharpe and DSR maps (strictly < T0)
    val_map_off = meta_df.set_index("slug")["valid_sharpe_repro"].to_dict()
    dsr_map_off = meta_df.set_index("slug")["dsr"].to_dict()

    print("\n=== Running B2: Primary Held-Out OOS (Official EP013 Daily MTM, >= 2025-07-01) ===", flush=True)
    b2_metrics, b2_curves, b2_weights = evaluate_suite_on_window(
        full_off_rets, full_off_mkt, MAIN_16_SLUGS, T0, "2026-12-01", audit_16, default_cfg,
        static_val_scores=val_map_off, static_dsr_scores=dsr_map_off,
    )
    for m_name, pm in b2_metrics.items():
        print(f"  [B2-Off] {m_name:20s} | Tot={pm['total_return_pct']:+7.2f}% | SR={pm['sharpe']:+6.3f} | Sort={pm['sortino']:+6.3f} | MDD={pm['max_dd_pct']:5.2f}% | Calmar={pm['calmar']:+6.3f} | Beta={pm['beta']:+6.3f}", flush=True)

    # Statistical significance tests (Ledoit-Wolf 2008 & Hansen SPA 2005)
    rama_r = b2_curves["RAMA_Full"].to_numpy()
    lw_tests = {}
    for base_m in ("Top1_Val", "Top3_Val", "Top1_DSR", "EqualWeight_1N", "LedoitWolf_MinVar", "HRP", "Online_Hedge", "Market_EW"):
        lw_tests[base_m] = ledoit_wolf_sharpe_test(rama_r, b2_curves[base_m].to_numpy(), n_boot=5000, avg_block_len=10.0, seed=42)
        t = lw_tests[base_m]
        print(f"  [LW-2008] RAMA vs {base_m:18s}: dSR={t['diff_sharpe']:+.4f} (CI [{t['ci95_low']:+.3f},{t['ci95_high']:+.3f}], p_1s={t['p_value_one_sided']:.4f}, p_2s={t['p_value_two_sided']:.4f})", flush=True)

    # Hansen SPA test over all 8 deployable meta-methods vs 1/N and vs zero benchmark
    deployable = ["Top1_Val", "Top3_Val", "Top1_DSR", "EqualWeight_1N", "LedoitWolf_MinVar", "HRP", "Online_Hedge", "RAMA_Full"]
    cand_mat = np.column_stack([b2_curves[m].to_numpy() for m in deployable])
    spa_vs_1n = hansen_spa_test(cand_mat, b2_curves["EqualWeight_1N"].to_numpy(), n_boot=5000, avg_block_len=10.0, seed=42)
    spa_vs_zero = hansen_spa_test(cand_mat, np.zeros_like(rama_r), n_boot=5000, avg_block_len=10.0, seed=42)

    # 4 Internal Sub-Regimes inside EP013 OOS
    sub_regimes = [
        ("R1_Rally_2025Q3", "2025-07-01", "2025-09-30"),
        ("R2_Crash_2025Q4_26Q1", "2025-10-01", "2026-03-31"),
        ("R3_Recovery_2026Q2_Q3", "2026-04-01", "2026-09-30"),
        ("R4_Drawdown_2026Q4", "2026-10-01", "2026-12-01"),
    ]
    sub_regime_results = {}
    for r_name, rs, re in sub_regimes:
        t_rs, t_re = pd.Timestamp(rs, tz="UTC"), pd.Timestamp(re, tz="UTC")
        mkt_sub = b2_curves["Market_EW"].loc[(b2_curves["Market_EW"].index >= t_rs) & (b2_curves["Market_EW"].index <= t_re)]
        sub_regime_results[r_name] = {}
        for m_name in ["Market_EW", "Top1_Val", "Top1_DSR", "EqualWeight_1N", "LedoitWolf_MinVar", "HRP", "Online_Hedge", "RAMA_Full"]:
            s_sub = b2_curves[m_name].loc[(b2_curves[m_name].index >= t_rs) & (b2_curves[m_name].index <= t_re)]
            sub_regime_results[r_name][m_name] = portfolio_metrics(s_sub, mkt_sub)

    # Cross-check on replayed EP013 6bps curves
    b2_rep_metrics, _, _ = evaluate_suite_on_window(
        full_rep_rets, full_rep_mkt, MAIN_16_SLUGS, T0, T_END, audit_16, default_cfg,
        static_val_scores=val_map_off, static_dsr_scores=dsr_map_off,
    )

    pd.DataFrame(b2_metrics).T.to_csv(OUT_DIR / "b2_primary_oos_table.csv")
    pd.DataFrame(b2_curves).to_csv(OUT_DIR / "b2_primary_oos_curves.csv")
    (OUT_DIR / "b2_primary_oos.json").write_text(json.dumps({
        "primary_official_ep013": b2_metrics,
        "replayed_ep013_6bps_crosscheck": b2_rep_metrics,
        "ledoit_wolf_2008_tests": lw_tests,
        "hansen_spa_vs_1N": spa_vs_1n,
        "hansen_spa_vs_zero": spa_vs_zero,
        "sub_regimes": sub_regime_results,
        "rama_weights_history": b2_weights["RAMA_Full"],
    }, indent=2) + "\n")

    # === B3: Unseen Disjoint Universes ===
    print("\n=== Running B3: Disjoint Unseen 20-Coin Universes (Post-T0 Transfer + Expanding Walk-Forward) ===", flush=True)
    b3_out = {"post_t0_zero_shot_transfer": {}, "expanding_walk_forward_2024_2026": {}}
    b3_rows = []
    for u_tag, full_tag, oos_tag in [
        ("unseen_a_20", "unseen_a_full_6bps", "unseen_a_oos_6bps"),
        ("unseen_b_20", "unseen_b_full_6bps", "unseen_b_oos_6bps"),
    ]:
        u_full_rets, u_full_mkt = load_replay_returns(full_tag)
        # Part 1: Zero-shot post-T0 transfer using EXACT frozen EP013 audit prior pi (zero leakage!)
        # Historical covariance/beta comes strictly from pre-dt returns on that unseen universe (< dt)
        u_metrics, u_curves, _ = evaluate_suite_on_window(
            u_full_rets, u_full_mkt, MAIN_16_SLUGS, T0, T_END, audit_16, default_cfg,
            static_val_scores=val_map_off, static_dsr_scores=dsr_map_off,
            methods=[
                "Top1_Val", "Top3_Val", "Top1_DSR", "EqualWeight_1N",
                "LedoitWolf_MinVar", "HRP", "Online_Hedge",
                "Audit_Prior_Only", "Abl_L2_Anchor", "Abl_NoAudit", "RAMA_Full",
            ],
        )
        lw_u = ledoit_wolf_sharpe_test(u_curves["RAMA_Full"].to_numpy(), u_curves["EqualWeight_1N"].to_numpy(), n_boot=5000, seed=42)
        b3_out["post_t0_zero_shot_transfer"][u_tag] = {"metrics": u_metrics, "lw_vs_1N": lw_u}
        print(f"  [B3 Zero-Shot {u_tag} >= T0] 1/N SR={u_metrics['EqualWeight_1N']['sharpe']:+.3f} | HRP SR={u_metrics['HRP']['sharpe']:+.3f} | MinVar SR={u_metrics['LedoitWolf_MinVar']['sharpe']:+.3f} | RAMA SR={u_metrics['RAMA_Full']['sharpe']:+.3f} (MDD={u_metrics['RAMA_Full']['max_dd_pct']:.2f}%, LW p1s={lw_u['p_value_one_sided']:.4f})", flush=True)
        for m_name, pm in u_metrics.items():
            b3_rows.append({"universe": u_tag, "mode": "post_t0_transfer", "method": m_name, **pm})

        # Part 2: Strictly chronological expanding Walk-Forward over 2024-01..2026-11 (re-auditing yearly strictly < Y)
        wf_methods = [
            "Top1_Val", "Top3_Val", "Top1_DSR", "EqualWeight_1N",
            "LedoitWolf_MinVar", "HRP", "Online_Hedge",
            "Audit_Prior_Only", "Abl_L2_Anchor", "Abl_NoAudit", "RAMA_Full",
        ]
        wf_yearly_curves: Dict[str, List[pd.Series]] = {m: [] for m in ["Market_EW", *wf_methods]}
        wf_yearly_summary = {}
        for yr, y_start, y_end in [
            ("2024", "2024-01-01", "2024-12-31"),
            ("2025", "2025-01-01", "2025-12-31"),
            ("2026", "2026-01-01", "2026-11-30"),
        ]:
            pre_rets = u_full_rets.loc[u_full_rets.index < pd.Timestamp(y_start, tz="UTC")]
            pre_mkt = u_full_mkt.loc[u_full_mkt.index < pd.Timestamp(y_start, tz="UTC")]
            # Recompute audit strictly from < y_start on this unseen universe!
            a_yr = compute_exante_audit(pre_rets, pre_mkt, MAIN_16_SLUGS, train_end=str(pre_rets.index[int(len(pre_rets) * 0.70)].date()), n_trials_map=n_trials_map, trial_sr_std_map=trial_sr_std_map, cfg=default_cfg, t0_cutoff=y_start)
            ym, yc, _ = evaluate_suite_on_window(u_full_rets, u_full_mkt, MAIN_16_SLUGS, y_start, y_end, a_yr, default_cfg, methods=wf_methods)
            wf_yearly_summary[yr] = ym
            for m_name in wf_yearly_curves:
                wf_yearly_curves[m_name].append(yc[m_name])

        wf_concat = {m: pd.concat(lst).sort_index() for m, lst in wf_yearly_curves.items()}
        wf_mkt = wf_concat["Market_EW"]
        wf_agg = {m: portfolio_metrics(s, wf_mkt) for m, s in wf_concat.items()}
        lw_wf = ledoit_wolf_sharpe_test(wf_concat["RAMA_Full"].to_numpy(), wf_concat["EqualWeight_1N"].to_numpy(), n_boot=5000, seed=42)
        b3_out["expanding_walk_forward_2024_2026"][u_tag] = {"aggregate_2024_2026": wf_agg, "by_year": wf_yearly_summary, "lw_vs_1N": lw_wf}
        print(f"  [B3 Walk-Fwd {u_tag} 2024-26] Mkt={wf_agg['Market_EW']['total_return_pct']:+.1f}% | 1/N SR={wf_agg['EqualWeight_1N']['sharpe']:+.3f} | HRP SR={wf_agg['HRP']['sharpe']:+.3f} | RAMA SR={wf_agg['RAMA_Full']['sharpe']:+.3f} (Tot={wf_agg['RAMA_Full']['total_return_pct']:+.2f}%, MDD={wf_agg['RAMA_Full']['max_dd_pct']:.2f}%, LW p1s={lw_wf['p_value_one_sided']:.4f})", flush=True)
        for m_name, pm in wf_agg.items():
            b3_rows.append({"universe": u_tag, "mode": "walk_forward_2024_2026", "method": m_name, **pm})

    pd.DataFrame(b3_rows).to_csv(OUT_DIR / "b3_unseen_table.csv", index=False)
    (OUT_DIR / "b3_unseen_universes.json").write_text(json.dumps(b3_out, indent=2) + "\n")

    # === B4: Transaction-Cost Stress Sweep ===
    print("\n=== Running B4: Transaction-Cost Stress Sweep (6, 12, 20, 30 bps) ===", flush=True)
    b4_out = {}
    b4_rows = []
    for bps in (6, 12, 20, 30):
        tag = f"ep013_oos_{bps}bps"
        c_oos_rets, c_oos_mkt = load_replay_returns(tag)
        c_full_rets = pd.concat([dev_rets[ALL_17_SLUGS], c_oos_rets.loc[c_oos_rets.index >= pd.Timestamp(T0, tz="UTC"), ALL_17_SLUGS]]).sort_index()
        c_full_rets = c_full_rets[~c_full_rets.index.duplicated(keep="last")]
        c_full_mkt = pd.concat([dev_mkt, c_oos_mkt.loc[c_oos_mkt.index >= pd.Timestamp(T0, tz="UTC")]]).sort_index()
        c_full_mkt = c_full_mkt[~c_full_mkt.index.duplicated(keep="last")]
        c_cfg = RAMAConfig(**{**default_cfg.__dict__, "meta_fee_bps": float(bps)})
        cm, _, _ = evaluate_suite_on_window(
            c_full_rets, c_full_mkt, MAIN_16_SLUGS, T0, T_END, audit_16, c_cfg,
            static_val_scores=val_map_off, static_dsr_scores=dsr_map_off,
            methods=[
                "Top1_Val", "Top3_Val", "Top1_DSR", "EqualWeight_1N",
                "LedoitWolf_MinVar", "HRP", "Online_Hedge",
                "Audit_Prior_Only", "Abl_L2_Anchor", "Abl_NoAudit", "RAMA_Full",
            ],
        )
        b4_out[f"{bps}bps"] = cm
        print(f"  [B4 {bps:2d}bps] 1/N SR={cm['EqualWeight_1N']['sharpe']:+.3f} | MinVar SR={cm['LedoitWolf_MinVar']['sharpe']:+.3f} | HRP SR={cm['HRP']['sharpe']:+.3f} | RAMA SR={cm['RAMA_Full']['sharpe']:+.3f} (Tot={cm['RAMA_Full']['total_return_pct']:+.2f}%, MDD={cm['RAMA_Full']['max_dd_pct']:.2f}%)", flush=True)
        for m_name, pm in cm.items():
            b4_rows.append({"fee_bps": bps, "method": m_name, **pm})

    # Linearly interpolate break-even one-way fee (bps) where Sharpe crosses 0 between 12 and 20 bps
    breakeven_bps = {}
    for m_name in ("RAMA_Full", "LedoitWolf_MinVar", "Abl_NoAudit", "Audit_Prior_Only"):
        sr12 = float(b4_out["12bps"][m_name]["sharpe"])
        sr20 = float(b4_out["20bps"][m_name]["sharpe"])
        if sr12 > 0 and sr20 < 0:
            breakeven_bps[m_name] = round(12.0 + 8.0 * sr12 / (sr12 - sr20), 2)
        else:
            breakeven_bps[m_name] = None
    b4_out["breakeven_fee_bps_sharpe_zero"] = breakeven_bps
    pd.DataFrame(b4_rows).to_csv(OUT_DIR / "b4_cost_stress_table.csv", index=False)
    (OUT_DIR / "b4_cost_stress.json").write_text(json.dumps(b4_out, indent=2) + "\n")

    # === B5: Ablations & Hyperparameter/Assumption Sensitivity ===
    print("\n=== Running B5: Deletion Ablations & Robustness Sensitivity ===", flush=True)
    abl_results = {}
    # Standard ablations on primary official EP013 OOS (including L2 vs KL support-preservation ablation!)
    abl_methods = ["RAMA_Full", "Abl_L2_Anchor", "Audit_Prior_Only", "Abl_NoAudit", "Abl_NoBeta", "Abl_NoDeCrowd", "RAMA_CashAllowed"]
    am, ac, aw = evaluate_suite_on_window(
        full_off_rets, full_off_mkt, MAIN_16_SLUGS, T0, "2026-12-01", audit_16, default_cfg,
        static_val_scores=val_map_off, static_dsr_scores=dsr_map_off, methods=abl_methods,
    )
    for k in abl_methods:
        abl_results[k] = am[k]

    # Exact capped-simplex weight-leakage telemetry (verbatim JSON backing for Propositions 1-2 & Fig 3b)
    m_df_16 = meta_df.set_index("slug").loc[MAIN_16_SLUGS]
    pi_series = audit_16["prior_pi"]
    low_slugs = pi_series[pi_series < 0.01].index.tolist()
    worst5_slugs = pi_series.nsmallest(5).index.tolist()
    first_rebal_dt = sorted(aw["RAMA_Full"].keys())[0]
    leakage_diag: Dict[str, object] = {
        "max_prior_pi": round(float(pi_series.max()), 4),
        "max_prior_slug": str(pi_series.idxmax()),
        "top4_prior_sum": round(float(pi_series.nlargest(4).sum()), 4),
        "low_audit_threshold_pi": 0.01,
        "low_audit_count": len(low_slugs),
        "low_audit_mean_oos_sharpe": round(float(m_df_16.loc[low_slugs, "sharpe_mtm"].mean()), 4),
        "worst5_slugs": worst5_slugs,
        "worst5_mean_oos_sharpe": round(float(m_df_16.loc[worst5_slugs, "sharpe_mtm"].mean()), 4),
        "initial_rebal_date": first_rebal_dt,
        "by_method": {},
    }
    for m_diag, wh_dict in [
        ("RAMA_Full", aw["RAMA_Full"]),
        ("Abl_L2_Anchor", aw["Abl_L2_Anchor"]),
        ("Abl_NoAudit", aw["Abl_NoAudit"]),
        ("LedoitWolf_MinVar", b2_weights["LedoitWolf_MinVar"]),
    ]:
        wh_df = pd.DataFrame(wh_dict).T
        w_init = pd.Series(wh_dict[first_rebal_dt])
        w_mean = wh_df.mean()
        leakage_diag["by_method"][m_diag] = {
            "initial_low_audit_weight_pct": round(float(w_init.loc[low_slugs].sum() * 100.0), 2),
            "initial_worst5_weight_pct": round(float(w_init.loc[worst5_slugs].sum() * 100.0), 2),
            "oos_mean_low_audit_weight_pct": round(float(w_mean.loc[low_slugs].sum() * 100.0), 2),
            "oos_mean_worst5_weight_pct": round(float(w_mean.loc[worst5_slugs].sum() * 100.0), 2),
            "initial_weights": {k: round(float(v), 6) for k, v in w_init.items()},
        }

    # Pillar-level ablations (No DSR -> reg_only; No Block-Stability -> dsr_only; Additive prior)
    for label, pmode in [("Abl_NoDSR_RegOnly", "reg_only"), ("Abl_NoBlock_DSROnly", "dsr_only"), ("Sens_AdditivePrior", "additive")]:
        p_cfg = RAMAConfig(**{**default_cfg.__dict__, "prior_mode": pmode})
        a_p = compute_exante_audit(dev_rets, dev_mkt, MAIN_16_SLUGS, train_end=TRAIN_END, n_trials_map=n_trials_map, trial_sr_std_map=trial_sr_std_map, cfg=p_cfg)
        pm_p, _, _ = evaluate_suite_on_window(full_off_rets, full_off_mkt, MAIN_16_SLUGS, T0, "2026-12-01", a_p, p_cfg, methods=["RAMA_Full"])
        abl_results[label] = pm_p["RAMA_Full"]

    # M=17 repeatability-control inclusion sensitivity
    a_17 = compute_exante_audit(dev_rets, dev_mkt, ALL_17_SLUGS, train_end=TRAIN_END, n_trials_map=n_trials_map, trial_sr_std_map=trial_sr_std_map, cfg=default_cfg, t0_cutoff=T0)
    pm_17, _, _ = evaluate_suite_on_window(full_off_rets, full_off_mkt, ALL_17_SLUGS, T0, "2026-12-01", a_17, default_cfg, methods=["RAMA_Full"])
    abl_results["Sens_M17_WithControl"] = pm_17["RAMA_Full"]

    for k, pm in abl_results.items():
        print(f"  [B5] {k:22s} | Tot={pm['total_return_pct']:+7.2f}% | SR={pm['sharpe']:+6.3f} | MDD={pm['max_dd_pct']:5.2f}% | Beta={pm['beta']:+6.3f}", flush=True)

    # Hyperparameter sensitivity grid (tau, kappa_beta, eta_anchor) on Official EP013 OOS (reported transparently!)
    hp_grid = []
    for tau in (1.0, 2.0, 3.0):
        for kb in (0.0, 1.0, 2.0, 4.0):
            for eta in (0.25, 0.5, 1.0, 2.0):
                s_cfg = RAMAConfig(tau=tau, kappa_beta=kb, eta_anchor=eta)
                a_s = compute_exante_audit(dev_rets, dev_mkt, MAIN_16_SLUGS, train_end=TRAIN_END, n_trials_map=n_trials_map, trial_sr_std_map=trial_sr_std_map, cfg=s_cfg)
                res_s = simulate_meta_portfolio(full_off_rets, full_off_mkt, MAIN_16_SLUGS, T0, "2026-12-01", "RAMA_Full", a_s, cfg=s_cfg)
                pm_s = portfolio_metrics(res_s["daily_returns"], b2_curves["Market_EW"])
                hp_grid.append({"tau": tau, "kappa_beta": kb, "eta_anchor": eta, **pm_s})

    # One-point assumption sensitivity (per Round 2 review residual note #1 & C2 K-sensitivity)
    one_point = {}
    for name, overrides, trials_override in [
        ("div_scale=1.0", {"div_scale": 1.0}, None),
        ("div_scale=4.0", {"div_scale": 4.0}, None),
        ("beta_shrink=0.0", {"beta_shrink": 0.0}, None),
        ("beta_shrink=1.0", {"beta_shrink": 1.0}, None),
        ("beta_window=90", {"beta_window": 90}, None),
        ("beta_window=365", {"beta_window": 365}, None),
        ("rebal=7d", {"rebalance_days": 7}, None),
        ("rebal=30d", {"rebalance_days": 30}, None),
        ("K_fixed=100", {}, {s: 100 for s in MAIN_16_SLUGS}),
        ("K_sqrt_eff", {}, {s: max(2, int(round(np.sqrt(n_trials_map[s])))) for s in MAIN_16_SLUGS}),
    ]:
        s_cfg = RAMAConfig(**{**default_cfg.__dict__, **overrides})
        a_s = compute_exante_audit(
            dev_rets, dev_mkt, MAIN_16_SLUGS, train_end=TRAIN_END,
            n_trials_map=trials_override or n_trials_map,
            trial_sr_std_map=trial_sr_std_map, cfg=s_cfg,
        )
        res_s = simulate_meta_portfolio(full_off_rets, full_off_mkt, MAIN_16_SLUGS, T0, "2026-12-01", "RAMA_Full", a_s, cfg=s_cfg)
        one_point[name] = portfolio_metrics(res_s["daily_returns"], b2_curves["Market_EW"])

    pd.DataFrame(abl_results).T.to_csv(OUT_DIR / "b5_ablations_table.csv")
    (OUT_DIR / "b5_ablations_and_sensitivity.json").write_text(json.dumps({
        "ablations": abl_results,
        "weight_leakage_diagnostics": leakage_diag,
        "hyperparam_grid": hp_grid,
        "hyperparam_grid_summary": {
            "n_points": len(hp_grid),
            "min_sharpe": round(float(min(r["sharpe"] for r in hp_grid)), 4),
            "max_sharpe": round(float(max(r["sharpe"] for r in hp_grid)), 4),
            "median_sharpe": round(float(np.median([r["sharpe"] for r in hp_grid])), 4),
            "all_positive": bool(all(r["sharpe"] > 0 for r in hp_grid)),
        },
        "one_point_sensitivity": one_point,
        "one_point_summary": {
            "n_points": len(one_point),
            "min_sharpe": round(float(min(r["sharpe"] for r in one_point.values())), 4),
            "max_sharpe": round(float(max(r["sharpe"] for r in one_point.values())), 4),
        },
    }, indent=2) + "\n")

    print("\nALL EXPERIMENTS B0-B5 COMPLETE!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
