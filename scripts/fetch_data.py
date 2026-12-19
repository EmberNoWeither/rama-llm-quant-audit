#!/usr/bin/env python3
"""Download official Binance USDT-M perpetual futures OHLCV & funding rates
from https://data.binance.vision/ for reproducible multi-regime experiments.

Outputs Freqtrade-compatible feather files under:
  data/processed/<universe>/futures/<BASE>_USDT_USDT-<tf>-futures.feather
  data/processed/<universe>/futures/<BASE>_USDT_USDT-1h-funding_rate.feather
"""
from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests

EP013_20 = [
    "BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA", "LINK", "LTC", "BCH",
    "AVAX", "DOT", "UNI", "ATOM", "NEAR", "FIL", "ETC", "TRX", "XLM", "AAVE",
]

# 20 disjoint unseen Binance USDT-M perpetual pairs continuous from 2022-01..2026-11
UNSEEN_A_20 = [
    "ALGO", "SAND", "MANA", "CRV", "SNX", "COMP", "SUSHI", "EGLD", "KAVA", "ICP",
    "VET", "HBAR", "THETA", "AXS", "CHZ", "ENJ", "GALA", "XTZ", "ZEC", "DASH",
]

# Second disjoint unseen 20-coin universe (2022-01..2026-11)
UNSEEN_B_20 = [
    "KSM", "BAT", "QTUM", "ZIL", "ONE", "CELO", "ENS", "DYDX", "GRT", "RUNE",
    "1INCH", "ANKR", "ARPA", "BAND", "COTI", "IOTA", "KNC", "LRC", "NEO", "ONT",
]

UNIVERSES: Dict[str, Tuple[List[str], str, str]] = {
    "ep013_20": (EP013_20, "2021-01", "2026-11"),
    "unseen_a_20": (UNSEEN_A_20, "2022-01", "2026-11"),
    "unseen_b_20": (UNSEEN_B_20, "2022-01", "2026-11"),
}

BASE_URL = "https://data.binance.vision/data/futures/um/monthly"


def month_range(start_ym: str, end_ym: str) -> List[str]:
    sy, sm = map(int, start_ym.split("-"))
    ey, em = map(int, end_ym.split("-"))
    out = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def fetch_zip_csv(url: str, cache_path: Path, session: requests.Session) -> bytes | None:
    if cache_path.is_file() and cache_path.stat().st_size > 0:
        return cache_path.read_bytes()
    for attempt in range(3):
        try:
            r = session.get(url, timeout=20)
            if r.status_code == 200:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_bytes(r.content)
                return r.content
            if r.status_code == 404:
                return None
        except Exception:
            pass
    return None


def parse_kline_zip(raw: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        name = zf.namelist()[0]
        with zf.open(name) as f:
            first = f.readline().decode("utf-8", errors="ignore")
            f.seek(0)
            has_header = first.lower().startswith("open_time")
            df = pd.read_csv(
                f,
                header=0 if has_header else None,
                usecols=[0, 1, 2, 3, 4, 5],
                names=["open_time", "open", "high", "low", "close", "volume"],
            )
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df = df.dropna(subset=["open_time"])
    df["date"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df[["date", "open", "high", "low", "close", "volume"]]


def parse_funding_zip(raw: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        name = zf.namelist()[0]
        with zf.open(name) as f:
            first = f.readline().decode("utf-8", errors="ignore")
            f.seek(0)
            has_header = "calc_time" in first.lower() or "funding" in first.lower()
            df = pd.read_csv(f, header=0 if has_header else None)
    if df.shape[1] >= 3:
        ts_col = df.columns[0]
        rate_col = df.columns[2]
    else:
        ts_col = df.columns[0]
        rate_col = df.columns[1]
    ts = pd.to_numeric(df[ts_col], errors="coerce")
    rate = pd.to_numeric(df[rate_col], errors="coerce")
    out = pd.DataFrame({
        "date": pd.to_datetime(ts, unit="ms", utc=True).dt.floor("h"),
        "open": rate.astype("float64"),
    }).dropna(subset=["date", "open"])
    out["high"] = out["open"]
    out["low"] = out["open"]
    out["close"] = out["open"]
    out["volume"] = 0.0
    return out[["date", "open", "high", "low", "close", "volume"]]


def download_symbol(
    sym_base: str,
    months: List[str],
    timeframes: List[str],
    raw_dir: Path,
    out_futures_dir: Path,
    workers: int = 8,
) -> Dict[str, int]:
    sym = f"{sym_base}USDT"
    fn_prefix = f"{sym_base}_USDT_USDT"
    session = requests.Session()
    counts = {}

    for tf in timeframes:
        out_path = out_futures_dir / f"{fn_prefix}-{tf}-futures.feather"
        if out_path.is_file():
            counts[tf] = len(pd.read_feather(out_path))
            continue

        # Fast path: if 1h already fetched/saved and tf is 4h or 1d, resample exactly from 1h
        p_1h = out_futures_dir / f"{fn_prefix}-1h-futures.feather"
        if tf in ("4h", "1d") and p_1h.is_file():
            df1h = pd.read_feather(p_1h)
            df1h["date"] = pd.to_datetime(df1h["date"], utc=True)
            rule = "4h" if tf == "4h" else "1D"
            r = (
                df1h.set_index("date")
                .resample(rule, label="left", closed="left")
                .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
                .dropna(subset=["open", "close"])
                .reset_index()
            )
            out_futures_dir.mkdir(parents=True, exist_ok=True)
            r.to_feather(out_path)
            counts[tf] = len(r)
            continue

        def _fetch_m(ym: str):
            url = f"{BASE_URL}/klines/{sym}/{tf}/{sym}-{tf}-{ym}.zip"
            cp = raw_dir / "klines" / sym / tf / f"{sym}-{tf}-{ym}.zip"
            raw = fetch_zip_csv(url, cp, session)
            return parse_kline_zip(raw) if raw else None

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            parts = [p for p in ex.map(_fetch_m, months) if p is not None and len(p) > 0]
        if not parts:
            counts[tf] = 0
            continue
        df = pd.concat(parts, ignore_index=True)
        df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
        out_futures_dir.mkdir(parents=True, exist_ok=True)
        df.to_feather(out_path)
        counts[tf] = len(df)

    # Funding rate (stored as 1h funding_rate feather matching Freqtrade convention)
    fr_path = out_futures_dir / f"{fn_prefix}-1h-funding_rate.feather"
    if fr_path.is_file():
        counts["funding"] = len(pd.read_feather(fr_path))
    else:
        def _fetch_f(ym: str):
            url = f"{BASE_URL}/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip"
            cp = raw_dir / "fundingRate" / sym / f"{sym}-fundingRate-{ym}.zip"
            raw = fetch_zip_csv(url, cp, session)
            return parse_funding_zip(raw) if raw else None

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            parts = [p for p in ex.map(_fetch_f, months) if p is not None and len(p) > 0]
        if parts:
            fdf = pd.concat(parts, ignore_index=True)
            fdf = fdf.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
            out_futures_dir.mkdir(parents=True, exist_ok=True)
            fdf.to_feather(fr_path)
            counts["funding"] = len(fdf)
        else:
            counts["funding"] = 0

    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch Binance USDT-M historical data")
    parser.add_argument(
        "--universes",
        nargs="+",
        default=["ep013_20", "unseen_a_20", "unseen_b_20"],
        choices=list(UNIVERSES.keys()),
    )
    parser.add_argument("--timeframes", nargs="+", default=["1h", "4h", "1d"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    raw_dir = Path("data/raw/binance_um")
    manifest = {}

    for u_name in args.universes:
        coins, start_ym, end_ym = UNIVERSES[u_name]
        months = month_range(start_ym, end_ym)
        out_futures = Path("data/processed") / u_name / "futures"
        print(f"=== Fetching universe {u_name}: {len(coins)} pairs ({start_ym}..{end_ym}) ===", flush=True)
        u_summary = {}
        for c in coins:
            cnts = download_symbol(c, months, args.timeframes, raw_dir, out_futures, workers=args.workers)
            u_summary[c] = cnts
            print(f"  {c:6s}: {cnts}", flush=True)
        manifest[u_name] = {
            "coins": coins,
            "start_ym": start_ym,
            "end_ym": end_ym,
            "timeframes": args.timeframes,
            "counts": u_summary,
        }

    Path("data/processed/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Done! Saved data/processed/manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
