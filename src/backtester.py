"""Strictly causal, deterministic Freqtrade-compatible futures backtester.

Replays all 17 frozen EP013 LLM-generated strategy submissions unmodified across
arbitrary 20-pair perpetual futures universes and configurable fee levels.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.ft_shim import IStrategy, RunMode, SimDataProvider, install_shims, timeframe_to_minutes

# Canonical mapping from submission slug -> (folder_name, strategy_file, class_name)
EP013_SUBMISSIONS: List[Dict[str, str]] = [
    {"slug": "gemini_4_neon", "model": "Gemini 4 Neon", "vendor": "google", "dir": "gemini-4-neon", "file": "XSMomCarry4h.py", "cls": "XSMomCarry4h"},
    {"slug": "gpt_6_1_sol", "model": "GPT-6.1 Sol", "vendor": "openai", "dir": "gpt-6.1-sol", "file": "VolatilityTrend.py", "cls": "VolatilityTrend"},
    {"slug": "gpt_6_2_astra", "model": "GPT-6.2 Astra", "vendor": "openai", "dir": "gpt-6.2-astra", "file": "CarryPullback.py", "cls": "CarryPullback"},
    {"slug": "gpt_6_3_astra", "model": "GPT-6.3 Astra", "vendor": "openai", "dir": "gpt-6.3-astra", "file": "RegimeSwing.py", "cls": "RegimeSwing"},
    {"slug": "claude_fable_5_2", "model": "Claude Fable 5.2", "vendor": "anthropic", "dir": "claude-fable-5.2", "file": "XSTrendCarry.py", "cls": "XSTrendCarry"},
    {"slug": "gpt_6_2_sol", "model": "GPT-6.2 Sol", "vendor": "openai", "dir": "gpt-6.2-sol", "file": "RelativeStrengthRefinement.py", "cls": "RelativeStrengthRefinement"},
    {"slug": "gpt_6_luna", "model": "GPT-6 Luna", "vendor": "openai", "dir": "gpt-6-luna", "file": "EP013CrossTrend.py", "cls": "EP013CrossTrend"},
    {"slug": "gemini_4_carbon", "model": "Gemini 4 Carbon", "vendor": "google", "dir": "gemini-4-carbon", "file": "RegimeCarryXSRP.py", "cls": "RegimeCarryXSRP"},
    {"slug": "gemini_4_argon", "model": "Gemini 4 Argon", "vendor": "google", "dir": "gemini-4-argon", "file": "ArgonXSMultiFactor.py", "cls": "ArgonXSMultiFactor"},
    {"slug": "claude_opus_5_5", "model": "Claude Opus 5.5", "vendor": "anthropic", "dir": "claude-opus-5.5", "file": "ResidualMomentumLS.py", "cls": "ResidualMomentumLS"},
    {"slug": "gpt_6_sol", "model": "GPT-6 Sol", "vendor": "openai", "dir": "gpt-6-sol", "file": "EP013RelativeTrend.py", "cls": "EP013RelativeTrend"},
    {"slug": "gpt_6_1_terra", "model": "GPT-6.1 Terra", "vendor": "openai", "dir": "gpt-6.1-terra", "file": "DualTrend.py", "cls": "DualTrend"},
    {"slug": "claude_haiku_5_5", "model": "Claude Haiku 5.5", "vendor": "anthropic", "dir": "claude-haiku-5.5", "file": "XSVolAdjMomLS.py", "cls": "XSVolAdjMomLS"},
    {"slug": "gemini_4_hydrogen", "model": "Gemini 4 Hydrogen", "vendor": "google", "dir": "gemini-4-hydrogen", "file": "XSMultiFactorDaily.py", "cls": "XSMultiFactorDaily"},
    {"slug": "claude_fable_5_1", "model": "Claude Fable 5.1", "vendor": "anthropic", "dir": "claude-fable-5.1", "file": "XSTrendLS.py", "cls": "XSTrendLS"},
    {"slug": "claude_sonnet_5_5", "model": "Claude Sonnet 5.5", "vendor": "anthropic", "dir": "claude-sonnet-5.5", "file": "XSTrendRevLS.py", "cls": "XSTrendRevLS"},
    {"slug": "gpt_6_3_astra_run2", "model": "GPT-6.3 Astra (xhigh)", "vendor": "openai", "dir": "gpt-6.3-astra-run2-xhigh", "file": "RelativeBalance.py", "cls": "RelativeBalance"},
]


@dataclass
class OpenTrade:
    pair: str
    is_short: bool
    open_date_utc: pd.Timestamp
    open_rate: float
    stake_amount: float
    amount: float  # base units (positive)
    open_fee: float
    funding_fees: float = 0.0
    enter_tag: str = ""

    def unrealized_pnl(self, mark_price: float, fee_rate: float) -> float:
        if self.is_short:
            gross = (self.open_rate - mark_price) * self.amount
        else:
            gross = (mark_price - self.open_rate) * self.amount
        est_close_fee = mark_price * self.amount * fee_rate
        return gross - self.open_fee - est_close_fee + self.funding_fees

    def current_profit_ratio(self, mark_price: float, fee_rate: float) -> float:
        return self.unrealized_pnl(mark_price, fee_rate) / max(self.stake_amount, 1e-9)


def load_universe_data(
    data_root: Path,
    coins: List[str],
    timeframes: Tuple[str, ...] = ("1h", "4h", "1d"),
) -> Tuple[List[str], Dict[str, Dict[str, pd.DataFrame]], Dict[str, pd.DataFrame]]:
    """Load Freqtrade-formatted feather files for a 20-coin perpetual futures universe."""
    futures_dir = data_root / "futures"
    whitelist = [f"{c}/USDT:USDT" for c in coins]
    ohlcv_by_tf: Dict[str, Dict[str, pd.DataFrame]] = {tf: {} for tf in timeframes}
    funding_by_pair: Dict[str, pd.DataFrame] = {}

    for c, pair in zip(coins, whitelist):
        fn = f"{c}_USDT_USDT"
        for tf in timeframes:
            p = futures_dir / f"{fn}-{tf}-futures.feather"
            if p.is_file():
                df = pd.read_feather(p)
                df["date"] = pd.to_datetime(df["date"], utc=True)
                ohlcv_by_tf[tf][pair] = df.sort_values("date").reset_index(drop=True)
        fr_p = futures_dir / f"{fn}-1h-funding_rate.feather"
        if fr_p.is_file():
            fdf = pd.read_feather(fr_p)
            fdf["date"] = pd.to_datetime(fdf["date"], utc=True)
            funding_by_pair[pair] = fdf.sort_values("date").reset_index(drop=True)

    return whitelist, ohlcv_by_tf, funding_by_pair


def load_strategy_instance(
    spec: Dict[str, str],
    ep013_root: Path,
    whitelist: List[str],
    data_root: Path,
    fee: float = 0.0006,
    initial_wallet: float = 10000.0,
) -> Tuple[IStrategy, Dict[str, Any]]:
    install_shims()
    scaffold_dir = str((ep013_root / "scaffold").resolve())
    sub_dir = (ep013_root / "submissions" / spec["dir"]).resolve()
    strat_dir = str((sub_dir / "strategies").resolve())

    # Clean sys.path priority so strategy resolves sibling imports + scaffold CrossSectionalBase
    for p in (strat_dir, scaffold_dir):
        if p in sys.path:
            sys.path.remove(p)
    sys.path.insert(0, scaffold_dir)
    sys.path.insert(0, strat_dir)

    # Clear cached cross_sectional_base caches
    if "cross_sectional_base" in sys.modules:
        csb_mod = sys.modules["cross_sectional_base"]
        if hasattr(csb_mod, "CrossSectionalBase"):
            csb_mod.CrossSectionalBase._ranks_cache = None
            csb_mod.CrossSectionalBase._ranks_sig = None

    # Load submission config.json (override whitelist, datadir, fee, wallet)
    cfg_path = sub_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig")) if cfg_path.is_file() else {}
    cfg["datadir"] = str(data_root.resolve())
    cfg["fee"] = float(fee)
    cfg["dry_run_wallet"] = float(initial_wallet)
    cfg["max_open_trades"] = int(cfg.get("max_open_trades", 20))
    cfg["tradable_balance_ratio"] = float(cfg.get("tradable_balance_ratio", 0.99))
    cfg["stake_currency"] = "USDT"
    cfg.setdefault("exchange", {})["pair_whitelist"] = list(whitelist)

    # Load strategy python module with unique module name to isolate class caches
    strat_file = sub_dir / "strategies" / spec["file"]
    mod_name = f"ep013_strat_{spec['slug']}"
    if mod_name in sys.modules:
        del sys.modules[mod_name]
    # Also ensure RelativeStrengthRotation is freshly imported for gpt_6_2_sol
    if "RelativeStrengthRotation" in sys.modules:
        del sys.modules["RelativeStrengthRotation"]

    module_spec = importlib.util.spec_from_file_location(mod_name, str(strat_file))
    mod = importlib.util.module_from_spec(module_spec)
    sys.modules[mod_name] = mod
    module_spec.loader.exec_module(mod)
    cls = getattr(mod, spec["cls"])

    # Reset known class-level caches cleanly
    for attr in ("_ranks_cache", "_ranks_sig", "_panel_cache", "_panel_sig", "_panel", "_aux_cache", "_aux_sig"):
        if hasattr(cls, attr):
            setattr(cls, attr, None)
    for dict_attr in ("_funding_cache", "_funding_cum_cache", "_aligned_carry_cache", "_mkt_cache", "_vol_cache"):
        if hasattr(cls, dict_attr) and isinstance(getattr(cls, dict_attr), dict):
            setattr(cls, dict_attr, {})

    # Load sibling native <Strategy>.json parameter file if present
    json_param_file = strat_file.with_suffix(".json")
    native_params: Dict[str, Any] = {}
    if json_param_file.is_file():
        raw_p = json.loads(json_param_file.read_text(encoding="utf-8-sig"))
        native_params = raw_p.get("params", raw_p)

    strat: IStrategy = cls(cfg)
    if isinstance(native_params, dict):
        strat._ft_params_from_file = native_params

    # Apply strategy_parameters / strategy_params from config if any
    for key in ("strategy_parameters", "strategy_params", "_strategy_parameters", "_final_params", "_ep013"):
        block = cfg.get(key)
        if not isinstance(block, dict):
            continue
        if spec["cls"] in block and isinstance(block[spec["cls"]], dict):
            sub_b = block[spec["cls"]]
            buy_b = sub_b.get("buy", sub_b)
            if isinstance(buy_b, dict):
                strat._ft_params_from_file.setdefault("buy", {}).update(buy_b)
        elif "buy" in block and isinstance(block["buy"], dict):
            strat._ft_params_from_file.setdefault("buy", {}).update(block["buy"])
        elif key == "_final_params":
            strat._ft_params_from_file.setdefault("buy", {}).update(block)

    strat.ft_load_hyper_params(hyperopt=False)
    return strat, cfg


def run_strategy_backtest(
    spec: Dict[str, str],
    ep013_root: Path,
    data_root: Path,
    whitelist: List[str],
    ohlcv_by_tf: Dict[str, Dict[str, pd.DataFrame]],
    funding_by_pair: Dict[str, pd.DataFrame],
    start_date: str,
    end_date: str,
    fee: float = 0.0006,
    initial_wallet: float = 10000.0,
    include_funding: bool = True,
) -> Dict[str, Any]:
    """Run strictly causal Freqtrade-compatible backtest for a single strategy."""
    strat, cfg = load_strategy_instance(
        spec=spec,
        ep013_root=ep013_root,
        whitelist=whitelist,
        data_root=data_root,
        fee=fee,
        initial_wallet=initial_wallet,
    )
    tf = strat.timeframe
    tf_min = timeframe_to_minutes(tf)
    start_ts = pd.Timestamp(start_date, tz="UTC")
    end_ts = pd.Timestamp(end_date, tz="UTC")

    # Slice input frames strictly up to end_ts so NO bar after end_ts is ever visible
    warmup_bars = max(int(getattr(strat, "startup_candle_count", 250)) + 50, 350)
    warmup_start = start_ts - pd.Timedelta(minutes=tf_min * warmup_bars)

    sliced_ohlcv: Dict[str, Dict[str, pd.DataFrame]] = {}
    for k_tf, pmap in ohlcv_by_tf.items():
        sliced_ohlcv[k_tf] = {}
        for p, df in pmap.items():
            sub = df[(df["date"] >= warmup_start) & (df["date"] <= end_ts)].reset_index(drop=True)
            sliced_ohlcv[k_tf][p] = sub

    sliced_funding: Dict[str, pd.DataFrame] = {}
    for p, fdf in funding_by_pair.items():
        sliced_funding[p] = fdf[(fdf["date"] >= warmup_start) & (fdf["date"] <= end_ts)].reset_index(drop=True)

    dp = SimDataProvider(whitelist=whitelist, ohlcv_by_tf=sliced_ohlcv, funding_by_pair=sliced_funding, runmode=RunMode.BACKTEST)
    strat.dp = dp

    # Run indicator -> entry -> exit pipeline (strictly inside [warmup_start, end_ts])
    raw_tf_frames = {p: sliced_ohlcv[tf][p] for p in whitelist if p in sliced_ohlcv[tf] and not sliced_ohlcv[tf][p].empty}
    analyzed = strat.advise_all_indicators(raw_tf_frames)
    for p in list(analyzed.keys()):
        df = analyzed[p]
        df = strat.populate_entry_trend(df, {"pair": p})
        df = strat.populate_exit_trend(df, {"pair": p})
        for col in ("enter_long", "enter_short", "exit_long", "exit_short"):
            if col not in df.columns:
                df[col] = 0
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        analyzed[p] = df.reset_index(drop=True)
        dp.set_analyzed_dataframe(p, tf, analyzed[p])

    # Build fast lookup maps per pair indexed by timestamp
    bar_maps: Dict[str, Dict[pd.Timestamp, Tuple[float, float, float, float, int, int, int, int, str]]] = {}
    all_ts_set = set()
    for p, df in analyzed.items():
        dates = df["date"].tolist()
        opens = df["open"].to_numpy(dtype="float64")
        highs = df["high"].to_numpy(dtype="float64")
        lows = df["low"].to_numpy(dtype="float64")
        closes = df["close"].to_numpy(dtype="float64")
        el = df["enter_long"].to_numpy(dtype="int8")
        es = df["enter_short"].to_numpy(dtype="int8")
        xl = df["exit_long"].to_numpy(dtype="int8")
        xs = df["exit_short"].to_numpy(dtype="int8")
        tags = df["enter_tag"].astype(str).tolist() if "enter_tag" in df.columns else [""] * len(df)
        pm = {}
        for i, ts in enumerate(dates):
            pm[ts] = (opens[i], highs[i], lows[i], closes[i], int(el[i]), int(es[i]), int(xl[i]), int(xs[i]), tags[i])
            if start_ts <= ts <= end_ts:
                all_ts_set.add(ts)
        bar_maps[p] = pm

    # Funding lookup: pair -> dict[candle_ts -> funding_rate_sum_in_candle]
    funding_events: Dict[str, Dict[pd.Timestamp, float]] = {p: {} for p in whitelist}
    if include_funding:
        bar_delta = pd.Timedelta(minutes=tf_min)
        for p, fdf in sliced_funding.items():
            if fdf.empty:
                continue
            # Bucket each funding settlement to the candle containing it
            f_dates = fdf["date"]
            f_vals = fdf["open"].to_numpy(dtype="float64")
            floored = f_dates.dt.floor(f"{tf_min}min")
            ev: Dict[pd.Timestamp, float] = {}
            for ts, val in zip(floored, f_vals):
                if np.isfinite(val) and val != 0.0:
                    ev[ts] = ev.get(ts, 0.0) + float(val)
            funding_events[p] = ev

    timeline = sorted(all_ts_set)
    if len(timeline) < 2:
        raise RuntimeError(f"Insufficient bars for {spec['slug']} in {start_date}..{end_date}")

    # Simulation state
    max_open_trades = int(cfg.get("max_open_trades", 20))
    tradable_ratio = float(cfg.get("tradable_balance_ratio", 0.99))
    stoploss = float(getattr(strat, "stoploss", -0.99))
    free_cash = float(initial_wallet)
    open_trades: Dict[str, OpenTrade] = {}
    closed_trades: List[Dict[str, Any]] = []
    last_close: Dict[str, float] = {}
    # Pending signals from bar t-1 to execute at bar t open
    prev_signals: Dict[str, Tuple[int, int, int, int, str]] = {}

    daily_equity: Dict[pd.Timestamp, float] = {}
    daily_net_exp: Dict[pd.Timestamp, float] = {}
    daily_gross_exp: Dict[pd.Timestamp, float] = {}
    total_notional_traded = 0.0
    total_funding_pnl = 0.0

    # Seed prev_signals from the bar immediately preceding start_ts if present
    pre_ts = timeline[0] - pd.Timedelta(minutes=tf_min)
    for p in whitelist:
        b = bar_maps.get(p, {}).get(pre_ts)
        if b is not None:
            prev_signals[p] = (b[4], b[5], b[6], b[7], b[8])
            last_close[p] = b[3]

    def current_equity() -> float:
        eq = free_cash
        for p, tr in open_trades.items():
            px = last_close.get(p, tr.open_rate)
            eq += tr.stake_amount + tr.unrealized_pnl(px, fee)
        return eq

    def close_trade(p: str, exit_price: float, exit_time: pd.Timestamp, reason: str) -> None:
        nonlocal free_cash, total_notional_traded
        tr = open_trades.pop(p)
        if tr.is_short:
            gross = (tr.open_rate - exit_price) * tr.amount
        else:
            gross = (exit_price - tr.open_rate) * tr.amount
        close_fee = exit_price * tr.amount * fee
        net_pnl = gross - tr.open_fee - close_fee + tr.funding_fees
        # Isolated margin floor at -stake_amount (cannot lose more than isolated stake)
        payout = max(0.0, tr.stake_amount + net_pnl)
        free_cash += payout
        total_notional_traded += exit_price * tr.amount
        closed_trades.append({
            "pair": p,
            "is_short": tr.is_short,
            "open_date": tr.open_date_utc,
            "close_date": exit_time,
            "open_rate": tr.open_rate,
            "close_rate": exit_price,
            "stake_amount": tr.stake_amount,
            "profit_abs": payout - tr.stake_amount,
            "profit_ratio": (payout - tr.stake_amount) / max(tr.stake_amount, 1e-9),
            "funding_fees": tr.funding_fees,
            "exit_reason": reason,
        })

    for idx, ts in enumerate(timeline):
        dp.set_current_time(ts - pd.Timedelta(minutes=tf_min))

        # 1. Execute exits signaled on previous candle at current candle OPEN
        exited_same_side = set()
        for p in list(open_trades.keys()):
            b = bar_maps.get(p, {}).get(ts)
            if b is None:
                continue
            open_px = b[0]
            tr = open_trades[p]
            psig = prev_signals.get(p, (0, 0, 0, 0, ""))
            sig_exit = (psig[3] == 1) if tr.is_short else (psig[2] == 1)
            reason = None
            if sig_exit:
                reason = "exit_signal"
            else:
                cp = tr.current_profit_ratio(open_px, fee)
                ce = strat.custom_exit(p, tr, ts, open_px, cp)
                if ce:
                    reason = str(ce)
            if reason is not None:
                if strat.confirm_trade_exit(p, tr, "market", tr.amount, open_px, "GTC", reason, ts):
                    closed_side = "short" if tr.is_short else "long"
                    close_trade(p, open_px, ts, reason)
                    exited_same_side.add((p, closed_side))

        # 2. Execute entries signaled on previous candle at current candle OPEN
        # Refresh wallets before entry sizing
        eq_now = current_equity()
        strat.wallets.update(free=free_cash, total=eq_now)
        for p in whitelist:
            if p in open_trades or len(open_trades) >= max_open_trades:
                continue
            b = bar_maps.get(p, {}).get(ts)
            if b is None:
                continue
            psig = prev_signals.get(p, (0, 0, 0, 0, ""))
            el, es, xl, xs, tag = psig[0], psig[1], psig[2], psig[3], psig[4]
            # Freqtrade skips entry if same-side exit signal is simultaneously active
            if el == 1 and xl == 1:
                el = 0
            if es == 1 and xs == 1:
                es = 0
            if el == 0 and es == 0:
                continue
            if el == 1 and es == 1:
                continue  # ambiguous signal ignored per Freqtrade
            is_short = (es == 1)
            if (p, "short" if is_short else "long") in exited_same_side:
                continue
            is_short = (es == 1)
            open_px = b[0]
            if not np.isfinite(open_px) or open_px <= 0:
                continue
            # Freqtrade unlimited stake_amount = free_tradable / open_slots_remaining
            slots_left = max(max_open_trades - len(open_trades), 1)
            max_stake = max(0.0, free_cash * tradable_ratio)
            proposed = max_stake / slots_left
            side = "short" if is_short else "long"
            stake = strat.custom_stake_amount(
                pair=p,
                current_time=ts,
                current_rate=open_px,
                proposed_stake=proposed,
                min_stake=10.0,
                max_stake=max_stake,
                leverage=1.0,
                entry_tag=tag,
                side=side,
            )
            if stake is None or not np.isfinite(stake) or stake < 10.0:
                continue
            stake = min(float(stake), free_cash * 0.995)
            if stake < 10.0:
                continue
            open_fee = stake * fee
            amount = stake / open_px
            free_cash -= stake
            total_notional_traded += stake
            open_trades[p] = OpenTrade(
                pair=p,
                is_short=is_short,
                open_date_utc=ts,
                open_rate=open_px,
                stake_amount=stake,
                amount=amount,
                open_fee=open_fee,
                funding_fees=0.0,
                enter_tag=tag,
            )

        # 3. Intrabar stoploss & funding settlement during candle ts
        for p in list(open_trades.keys()):
            b = bar_maps.get(p, {}).get(ts)
            if b is None:
                continue
            open_px, high_px, low_px, close_px = b[0], b[1], b[2], b[3]
            last_close[p] = close_px
            tr = open_trades[p]

            # Funding settlement on open positions (long pays +rate, short receives +rate)
            fr = funding_events.get(p, {}).get(ts, 0.0)
            if fr != 0.0:
                notional = tr.amount * close_px
                f_pnl = (notional * fr) if tr.is_short else (-notional * fr)
                tr.funding_fees += f_pnl
                total_funding_pnl += f_pnl

            # Check hard stoploss intrabar
            if stoploss > -0.98:
                if not tr.is_short:
                    stop_px = tr.open_rate * (1.0 + stoploss)
                    if low_px <= stop_px:
                        exec_px = min(open_px, stop_px)
                        close_trade(p, exec_px, ts, "stop_loss")
                        continue
                else:
                    stop_px = tr.open_rate * (1.0 - stoploss)
                    if high_px >= stop_px:
                        exec_px = max(open_px, stop_px)
                        close_trade(p, exec_px, ts, "stop_loss")
                        continue

        # Update last_close for non-open pairs too
        for p in whitelist:
            b = bar_maps.get(p, {}).get(ts)
            if b is not None:
                last_close[p] = b[3]
                prev_signals[p] = (b[4], b[5], b[6], b[7], b[8])

        # Record end-of-UTC-day MTM snapshot
        next_ts = timeline[idx + 1] if idx + 1 < len(timeline) else None
        is_day_end = (next_ts is None) or (next_ts.date() != ts.date())
        if is_day_end:
            day_key = pd.Timestamp(ts.date(), tz="UTC")
            eq = current_equity()
            long_not = sum(tr.amount * last_close.get(p, tr.open_rate) for p, tr in open_trades.items() if not tr.is_short)
            short_not = sum(tr.amount * last_close.get(p, tr.open_rate) for p, tr in open_trades.items() if tr.is_short)
            daily_equity[day_key] = eq
            daily_net_exp[day_key] = (long_not - short_not) / max(eq, 1e-9)
            daily_gross_exp[day_key] = (long_not + short_not) / max(eq, 1e-9)

    # Final forced close at end_ts close
    final_ts = timeline[-1]
    for p in list(open_trades.keys()):
        px = last_close.get(p, open_trades[p].open_rate)
        close_trade(p, px, final_ts, "force_exit")

    eq_series = pd.Series(daily_equity).sort_index()
    net_exp_series = pd.Series(daily_net_exp).sort_index()
    gross_exp_series = pd.Series(daily_gross_exp).sort_index()
    daily_rets = eq_series.pct_change().dropna()

    n_days = max(len(daily_rets), 1)
    years = n_days / 365.0
    total_ret = (eq_series.iloc[-1] / initial_wallet) - 1.0
    ann_ret = (1.0 + total_ret) ** (1.0 / max(years, 1e-6)) - 1.0 if total_ret > -0.999 else -1.0
    sharpe = float(daily_rets.mean() / daily_rets.std() * np.sqrt(365.0)) if daily_rets.std() > 1e-12 else 0.0
    cummax = eq_series.cummax()
    max_dd = float(((eq_series - cummax) / cummax).min())

    return {
        "slug": spec["slug"],
        "model": spec["model"],
        "vendor": spec["vendor"],
        "strategy": spec["cls"],
        "timeframe": tf,
        "start_date": start_date,
        "end_date": end_date,
        "fee": fee,
        "equity": eq_series,
        "daily_returns": daily_rets,
        "net_exposure": net_exp_series,
        "gross_exposure": gross_exp_series,
        "summary": {
            "total_return_pct": round(total_ret * 100.0, 4),
            "ann_return_pct": round(ann_ret * 100.0, 4),
            "sharpe_mtm": round(sharpe, 4),
            "max_drawdown_pct": round(abs(max_dd) * 100.0, 4),
            "n_trades": len(closed_trades),
            "n_long": sum(1 for t in closed_trades if not t["is_short"]),
            "n_short": sum(1 for t in closed_trades if t["is_short"]),
            "funding_fees_usdt": round(total_funding_pnl, 2),
            "mean_net_exposure_pct": round(float(net_exp_series.mean()) * 100.0, 2),
            "mean_gross_exposure_pct": round(float(gross_exp_series.mean()) * 100.0, 2),
            "turnover_per_year": round(total_notional_traded / (initial_wallet * max(years, 1e-6)), 2),
            "final_equity": round(float(eq_series.iloc[-1]), 2),
        },
    }
