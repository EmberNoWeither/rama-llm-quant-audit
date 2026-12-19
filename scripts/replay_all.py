#!/usr/bin/env python3
"""Replay all 17 frozen EP013 LLM strategies across multiple perpetual futures universes
and fee regimes, and validate replay fidelity against official EP013 OOS equity curves.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.fetch_data import EP013_20, UNSEEN_A_20, UNSEEN_B_20
from src.backtester import EP013_SUBMISSIONS, load_universe_data, run_strategy_backtest
from src.metrics import portfolio_metrics

UNIVERSE_COINS = {
    "ep013_20": EP013_20,
    "unseen_a_20": UNSEEN_A_20,
    "unseen_b_20": UNSEEN_B_20,
}


def compute_market_equal_weight(
    ohlcv_1d: Dict[str, pd.DataFrame],
    start_date: str,
    end_date: str,
) -> pd.Series:
    start_ts = pd.Timestamp(start_date, tz="UTC")
    end_ts = pd.Timestamp(end_date, tz="UTC")
    closes = {}
    for p, df in ohlcv_1d.items():
        s = df.set_index("date")["close"].sort_index()
        closes[p] = s[(s.index >= start_ts - pd.Timedelta(days=2)) & (s.index <= end_ts)]
    panel = pd.DataFrame(closes).sort_index()
    rets = panel.pct_change(fill_method=None).mean(axis=1)
    rets = rets[(rets.index >= start_ts) & (rets.index <= end_ts)].dropna()
    return rets


def validate_against_ep013_official(
    sim_eq_df: pd.DataFrame,
    ep013_root: Path,
) -> Dict[str, object]:
    off_path = ep013_root / "results" / "EP013_每日盯市净值曲线.csv"
    off = pd.read_csv(off_path)
    off["date"] = pd.to_datetime(off["date_utc"], utc=True).dt.normalize()
    off = off.set_index("date").drop(columns=["date_utc"])

    # Align on overlapping OOS dates (2025-07-01 .. 2026-11-30)
    common_dates = sim_eq_df.index.intersection(off.index)
    per_strat = {}
    sim_sharpes, off_sharpes = [], []
    sim_tots, off_tots = [], []
    daily_corrs = []

    for spec in EP013_SUBMISSIONS[:16]:
        slug = spec["slug"]
        if slug not in sim_eq_df.columns or slug not in off.columns:
            continue
        s_eq = sim_eq_df.loc[common_dates, slug].dropna()
        o_eq = off.loc[common_dates, slug].dropna()
        idx = s_eq.index.intersection(o_eq.index)
        s_ret = s_eq.loc[idx].pct_change().dropna()
        o_ret = o_eq.loc[idx].pct_change().dropna()
        r_corr = float(pearsonr(s_ret, o_ret)[0]) if len(s_ret) > 10 else 0.0
        s_sr = float(s_ret.mean() / max(s_ret.std(ddof=1), 1e-12) * np.sqrt(365.0))
        o_sr = float(o_ret.mean() / max(o_ret.std(ddof=1), 1e-12) * np.sqrt(365.0))
        s_tot = float((s_eq.loc[idx].iloc[-1] / s_eq.loc[idx].iloc[0]) - 1.0) * 100.0
        o_tot = float((o_eq.loc[idx].iloc[-1] / o_eq.loc[idx].iloc[0]) - 1.0) * 100.0
        per_strat[slug] = {
            "daily_ret_corr": round(r_corr, 4),
            "sim_sharpe": round(s_sr, 4),
            "official_sharpe": round(o_sr, 4),
            "sim_tot_pct": round(s_tot, 2),
            "official_tot_pct": round(o_tot, 2),
        }
        daily_corrs.append(r_corr)
        sim_sharpes.append(s_sr)
        off_sharpes.append(o_sr)
        sim_tots.append(s_tot)
        off_tots.append(o_tot)

    sr_rho, sr_p = spearmanr(sim_sharpes, off_sharpes)
    tot_rho, tot_p = spearmanr(sim_tots, off_tots)
    return {
        "n_common_days": int(len(common_dates)),
        "mean_daily_ret_corr": round(float(np.mean(daily_corrs)), 4),
        "median_daily_ret_corr": round(float(np.median(daily_corrs)), 4),
        "cross_model_sharpe_spearman": round(float(sr_rho), 4),
        "cross_model_sharpe_p": round(float(sr_p), 6),
        "cross_model_return_spearman": round(float(tot_rho), 4),
        "cross_model_return_p": round(float(tot_p), 6),
        "per_strategy": per_strat,
    }


def run_universe(
    universe: str,
    start_date: str,
    end_date: str,
    fee: float,
    tag: str,
    ep013_root: Path,
    out_dir: Path,
) -> Dict[str, object]:
    data_root = ROOT / "data" / "processed" / universe
    coins = UNIVERSE_COINS[universe]
    whitelist, ohlcv_by_tf, funding_by_pair = load_universe_data(data_root, coins)
    mkt_rets = compute_market_equal_weight(ohlcv_by_tf["1d"], start_date, end_date)

    eq_cols = {}
    ret_cols = {}
    net_exp_cols = {}
    summaries = {}

    print(f"\n=== Replaying {len(EP013_SUBMISSIONS)} strategies on {universe} [{start_date}..{end_date}] fee={fee*1e4:.1f}bps ===", flush=True)
    for spec in EP013_SUBMISSIONS:
        res = run_strategy_backtest(
            spec=spec,
            ep013_root=ep013_root,
            data_root=data_root,
            whitelist=whitelist,
            ohlcv_by_tf=ohlcv_by_tf,
            funding_by_pair=funding_by_pair,
            start_date=start_date,
            end_date=end_date,
            fee=fee,
        )
        slug = spec["slug"]
        eq_cols[slug] = res["equity"]
        ret_cols[slug] = res["daily_returns"]
        net_exp_cols[slug] = res["net_exposure"]
        pm = portfolio_metrics(res["daily_returns"], market_rets=mkt_rets)
        summaries[slug] = {**res["summary"], **pm, "timeframe": res["timeframe"], "vendor": spec["vendor"], "model": spec["model"], "strategy": spec["cls"]}
        print(
            f"  {slug:22s} ({res['timeframe']}) | Tot={res['summary']['total_return_pct']:+7.2f}% | "
            f"SR={pm['sharpe']:+6.3f} | MDD={pm['max_dd_pct']:5.2f}% | Beta={pm['beta']:+6.3f} | Trades={res['summary']['n_trades']:4d}",
            flush=True,
        )

    eq_df = pd.DataFrame(eq_cols).sort_index()
    ret_df = pd.DataFrame(ret_cols).sort_index()
    ret_df["market_ew"] = mkt_rets.reindex(ret_df.index)
    net_exp_df = pd.DataFrame(net_exp_cols).sort_index()

    out_dir.mkdir(parents=True, exist_ok=True)
    eq_df.to_csv(out_dir / f"{tag}_equity.csv")
    ret_df.to_csv(out_dir / f"{tag}_returns.csv")
    net_exp_df.to_csv(out_dir / f"{tag}_net_exposure.csv")

    meta = {
        "universe": universe,
        "tag": tag,
        "start_date": start_date,
        "end_date": end_date,
        "fee_bps": round(fee * 1e4, 2),
        "market_metrics": portfolio_metrics(mkt_rets),
        "strategies": summaries,
    }
    if universe == "ep013_20" and start_date.startswith("2025-07") and abs(fee - 0.0006) < 1e-9:
        fid = validate_against_ep013_official(eq_df, ep013_root)
        meta["official_ep013_fidelity"] = fid
        print(
            f"\n  [FIDELITY CHECK vs EP013 Official Freqtrade]: "
            f"mean daily corr={fid['mean_daily_ret_corr']:.4f}, "
            f"median daily corr={fid['median_daily_ret_corr']:.4f}, "
            f"Sharpe Spearman={fid['cross_model_sharpe_spearman']:.4f} (p={fid['cross_model_sharpe_p']:.2e})",
            flush=True,
        )

    (out_dir / f"{tag}_summary.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", required=True, choices=list(UNIVERSE_COINS.keys()))
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--fee-bps", type=float, default=6.0)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()

    ep013_root = ROOT / ".external" / "ep013_repo" / "EP013_sixteen-llm-quant-benchmark"
    out_dir = ROOT / "results" / "replays"
    run_universe(
        universe=args.universe,
        start_date=args.start,
        end_date=args.end,
        fee=args.fee_bps / 1e4,
        tag=args.tag,
        ep013_root=ep013_root,
        out_dir=out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
