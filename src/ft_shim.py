"""Lightweight, zero-dependency Freqtrade + TA-Lib compatibility shim.

Allows executing all 17 frozen EP013 LLM-authored strategy files unmodified
in a deterministic, strictly causal pure-Python backtesting engine.
"""
from __future__ import annotations

import json
import sys
import types
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


class CandleType(str, Enum):
    SPOT = "spot"
    FUTURES = "futures"
    MARK = "mark"
    INDEX = "index"
    PREMIUMINDEX = "premiumIndex"
    FUNDING_RATE = "funding_rate"


class RunMode(str, Enum):
    LIVE = "live"
    DRY_RUN = "dry_run"
    BACKTEST = "backtest"
    EDGE = "edge"
    HYPEROPT = "hyperopt"
    UTIL_EXCHANGE = "util_exchange"
    UTIL_NO_EXCHANGE = "util_no_exchange"
    PLOT = "plot"
    OTHER = "other"


def timeframe_to_minutes(timeframe: str) -> int:
    tf = str(timeframe).strip().lower()
    if tf.endswith("m"):
        return int(tf[:-1])
    if tf.endswith("h"):
        return int(tf[:-1]) * 60
    if tf.endswith("d"):
        return int(tf[:-1]) * 1440
    if tf.endswith("w"):
        return int(tf[:-1]) * 10080
    raise ValueError(f"Unsupported timeframe: {timeframe}")


class BaseParameter:
    def __init__(self, default: Any, space: str = "buy", optimize: bool = True, **kwargs):
        self.default = default
        self._value = default
        self.space = space
        self.optimize = optimize
        self.name: Optional[str] = None

    @property
    def value(self) -> Any:
        return self._value

    @value.setter
    def value(self, val: Any) -> None:
        self._value = val


class IntParameter(BaseParameter):
    def __init__(self, low: int, high: int, *, default: int, space: str = "buy", optimize: bool = True, **kwargs):
        super().__init__(int(default), space=space, optimize=optimize, **kwargs)
        self.low = int(low)
        self.high = int(high)
        self.range = range(self.low, self.high + 1)
        self.opt_range = list(self.range)

    @BaseParameter.value.setter
    def value(self, val: Any) -> None:
        self._value = int(val)


class DecimalParameter(BaseParameter):
    def __init__(
        self,
        low: float,
        high: float,
        *,
        default: float,
        decimals: int = 3,
        space: str = "buy",
        optimize: bool = True,
        **kwargs,
    ):
        super().__init__(round(float(default), decimals), space=space, optimize=optimize, **kwargs)
        self.low = float(low)
        self.high = float(high)
        self.decimals = int(decimals)

    @BaseParameter.value.setter
    def value(self, val: Any) -> None:
        self._value = round(float(val), self.decimals)


class CategoricalParameter(BaseParameter):
    def __init__(self, categories: List[Any], *, default: Any, space: str = "buy", optimize: bool = True, **kwargs):
        super().__init__(default, space=space, optimize=optimize, **kwargs)
        self.categories = list(categories)
        self.range = list(categories)
        self.opt_range = list(categories)


class BooleanParameter(BaseParameter):
    def __init__(self, *, default: bool = False, space: str = "buy", optimize: bool = True, **kwargs):
        super().__init__(bool(default), space=space, optimize=optimize, **kwargs)
        self.range = [False, True]
        self.opt_range = [False, True]

    @BaseParameter.value.setter
    def value(self, val: Any) -> None:
        self._value = bool(val)


class SimWallets:
    def __init__(self, stake_currency: str = "USDT", initial_wallet: float = 10000.0):
        self.stake_currency = stake_currency
        self._free = float(initial_wallet)
        self._total = float(initial_wallet)

    def update(self, free: float, total: float) -> None:
        self._free = float(free)
        self._total = float(total)

    def get_free(self, currency: str) -> float:
        return self._free

    def get_total(self, currency: str) -> float:
        return self._total

    def get_total_stake_amount(self) -> float:
        return self._total


class SimDataProvider:
    def __init__(
        self,
        whitelist: List[str],
        ohlcv_by_tf: Dict[str, Dict[str, pd.DataFrame]],
        funding_by_pair: Dict[str, pd.DataFrame],
        runmode: RunMode = RunMode.BACKTEST,
    ):
        self._whitelist = list(whitelist)
        self._ohlcv = ohlcv_by_tf
        self._funding = funding_by_pair
        self.runmode = runmode
        self._analyzed: Dict[Tuple[str, str], pd.DataFrame] = {}
        self._current_time: Optional[pd.Timestamp] = None

    def current_whitelist(self) -> List[str]:
        return list(self._whitelist)

    def set_current_time(self, ts: Optional[pd.Timestamp]) -> None:
        self._current_time = ts

    def set_analyzed_dataframe(self, pair: str, timeframe: str, df: pd.DataFrame) -> None:
        self._analyzed[(pair, timeframe)] = df

    def get_pair_dataframe(
        self,
        pair: str,
        timeframe: str = "4h",
        candle_type: Any = "futures",
    ) -> pd.DataFrame:
        ct = candle_type.value if isinstance(candle_type, CandleType) else str(candle_type).lower()
        if ct == "funding_rate":
            df = self._funding.get(pair)
            return df.copy() if df is not None else pd.DataFrame()
        tf_map = self._ohlcv.get(timeframe, {})
        df = tf_map.get(pair)
        return df.copy() if df is not None else pd.DataFrame()

    def historic_ohlcv(self, pair: str, timeframe: str = "4h", candle_type: Any = "futures") -> pd.DataFrame:
        return self.get_pair_dataframe(pair, timeframe, candle_type)

    def get_analyzed_dataframe(self, pair: str, timeframe: str) -> Tuple[pd.DataFrame, Optional[pd.Timestamp]]:
        df = self._analyzed.get((pair, timeframe))
        if df is None or df.empty:
            return pd.DataFrame(), self._current_time
        if self._current_time is not None:
            # Strictly causal slice: only candles with timestamp <= current_time (signal candle)
            pos = df["date"].searchsorted(self._current_time, side="right")
            return df.iloc[:pos], self._current_time
        return df, self._current_time


class IStrategy:
    INTERFACE_VERSION = 3
    timeframe = "4h"
    can_short = True
    process_only_new_candles = True
    startup_candle_count = 200
    stoploss = -0.99
    minimal_roi: Dict[str, float] = {"0": 100}
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False
    trailing_stop = False
    position_adjustment_enable = False
    buy_params: Dict[str, Any] = {}
    sell_params: Dict[str, Any] = {}

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.dp: Optional[SimDataProvider] = None
        self.wallets: SimWallets = SimWallets(
            stake_currency=config.get("stake_currency", "USDT"),
            initial_wallet=float(config.get("dry_run_wallet", 10000.0)),
        )
        self._ft_params_from_file: Dict[str, Dict[str, Any]] = {}
        self._ft_hyper_params: Dict[str, Dict[str, BaseParameter]] = {"buy": {}, "sell": {}}
        # Clone class-level BaseParameter descriptors onto the instance so instances don't leak state
        for cls in reversed(type(self).__mro__):
            for name, attr in cls.__dict__.items():
                if isinstance(attr, BaseParameter):
                    cloned = self._clone_param(attr)
                    cloned.name = name
                    setattr(self, name, cloned)
                    self._ft_hyper_params.setdefault(cloned.space, {})[name] = cloned

    @staticmethod
    def _clone_param(p: BaseParameter) -> BaseParameter:
        if isinstance(p, IntParameter):
            return IntParameter(p.low, p.high, default=p.default, space=p.space, optimize=p.optimize)
        if isinstance(p, DecimalParameter):
            return DecimalParameter(p.low, p.high, default=p.default, decimals=p.decimals, space=p.space, optimize=p.optimize)
        if isinstance(p, CategoricalParameter):
            return CategoricalParameter(p.categories, default=p.default, space=p.space, optimize=p.optimize)
        if isinstance(p, BooleanParameter):
            return BooleanParameter(default=p.default, space=p.space, optimize=p.optimize)
        return BaseParameter(p.default, space=p.space, optimize=p.optimize)

    def ft_load_hyper_params(self, hyperopt: bool = False) -> None:
        if hyperopt:
            return
        # Apply buy_params from class, then _ft_params_from_file (native JSON)
        merged: Dict[str, Any] = {}
        if isinstance(getattr(self, "buy_params", None), dict):
            merged.update(self.buy_params)
        if isinstance(self._ft_params_from_file.get("buy"), dict):
            merged.update(self._ft_params_from_file["buy"])
        buy_map = self._ft_hyper_params.get("buy", {})
        for k, v in merged.items():
            if k in buy_map:
                buy_map[k].value = v

    def advise_all_indicators(self, data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        out = {}
        for pair, df in data.items():
            out[pair] = self.populate_indicators(df.copy(), {"pair": pair})
        return out

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        return dataframe

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        return dataframe

    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        return dataframe

    def confirm_trade_exit(self, pair, trade, order_type, amount, rate, time_in_force, exit_reason, current_time, **kwargs) -> bool:
        return True

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        return None

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake, min_stake, max_stake, leverage, entry_tag, side, **kwargs):
        return proposed_stake

    def leverage(self, pair, current_time, current_rate, proposed_leverage, max_leverage, side, **kwargs) -> float:
        return 1.0


def _ta_ema(df: pd.DataFrame, timeperiod: int = 30, price: str = "close") -> pd.Series:
    s = pd.to_numeric(df[price], errors="coerce").astype("float64")
    vals = s.to_numpy()
    out = np.full(len(vals), np.nan, dtype="float64")
    if len(vals) < timeperiod:
        return pd.Series(out, index=df.index)
    # Match TA-Lib EMA: SMA seed on first `timeperiod` valid points, alpha = 2/(n+1)
    valid_idx = np.where(np.isfinite(vals))[0]
    if len(valid_idx) < timeperiod:
        return pd.Series(out, index=df.index)
    start = valid_idx[0]
    if start + timeperiod > len(vals):
        return pd.Series(out, index=df.index)
    alpha = 2.0 / (timeperiod + 1.0)
    out[start + timeperiod - 1] = np.mean(vals[start : start + timeperiod])
    for i in range(start + timeperiod, len(vals)):
        if np.isfinite(vals[i]):
            out[i] = alpha * vals[i] + (1.0 - alpha) * out[i - 1]
        else:
            out[i] = out[i - 1]
    return pd.Series(out, index=df.index)


def _ta_atr(df: pd.DataFrame, timeperiod: int = 14) -> pd.Series:
    h = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype="float64")
    l = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype="float64")
    c = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype="float64")
    n = len(c)
    out = np.full(n, np.nan, dtype="float64")
    if n <= timeperiod:
        return pd.Series(out, index=df.index)
    tr = np.empty(n, dtype="float64")
    tr[0] = h[0] - l[0]
    prev_c = c[:-1]
    tr[1:] = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - prev_c), np.abs(l[1:] - prev_c)))
    # TA-Lib ATR: first value at index `timeperiod` is mean of tr[1:timeperiod+1], then Wilder smoothing
    out[timeperiod] = np.mean(tr[1 : timeperiod + 1])
    for i in range(timeperiod + 1, n):
        out[i] = (out[i - 1] * (timeperiod - 1) + tr[i]) / timeperiod
    return pd.Series(out, index=df.index)


def install_shims() -> None:
    """Register freqtrade.* and talib.abstract shims into sys.modules."""
    ft_mod = types.ModuleType("freqtrade")
    ft_enums = types.ModuleType("freqtrade.enums")
    ft_enums.CandleType = CandleType
    ft_enums.RunMode = RunMode

    ft_exchange = types.ModuleType("freqtrade.exchange")
    ft_exchange.timeframe_to_minutes = timeframe_to_minutes

    ft_params = types.ModuleType("freqtrade.strategy.parameters")
    ft_params.BaseParameter = BaseParameter
    ft_params.IntParameter = IntParameter
    ft_params.DecimalParameter = DecimalParameter
    ft_params.CategoricalParameter = CategoricalParameter
    ft_params.BooleanParameter = BooleanParameter

    ft_strategy = types.ModuleType("freqtrade.strategy")
    ft_strategy.IStrategy = IStrategy
    ft_strategy.BaseParameter = BaseParameter
    ft_strategy.IntParameter = IntParameter
    ft_strategy.DecimalParameter = DecimalParameter
    ft_strategy.CategoricalParameter = CategoricalParameter
    ft_strategy.BooleanParameter = BooleanParameter
    ft_strategy.parameters = ft_params

    ft_mod.enums = ft_enums
    ft_mod.exchange = ft_exchange
    ft_mod.strategy = ft_strategy

    sys.modules["freqtrade"] = ft_mod
    sys.modules["freqtrade.enums"] = ft_enums
    sys.modules["freqtrade.exchange"] = ft_exchange
    sys.modules["freqtrade.strategy"] = ft_strategy
    sys.modules["freqtrade.strategy.parameters"] = ft_params

    ta_mod = types.ModuleType("talib")
    ta_abs = types.ModuleType("talib.abstract")
    ta_abs.EMA = _ta_ema
    ta_abs.ATR = _ta_atr
    ta_mod.abstract = ta_abs
    sys.modules["talib"] = ta_mod
    sys.modules["talib.abstract"] = ta_abs
