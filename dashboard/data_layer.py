#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Data loading layer for the dashboard package."""

from __future__ import annotations

import contextlib
import io
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from shutil import copy2
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from universal_data_updater_5m import DataLoader5m
from v85_research_suite_v2 import ensure_datetime

DASHBOARD_ROOT = Path(__file__).resolve().parent
DASHBOARD_DATA = DASHBOARD_ROOT / "data"
ROOT_DATA = REPO_ROOT / "data"
BOOTSTRAP_FILES = ["btc_usdt_swap_5m.csv"]


def ensure_dashboard_data() -> None:
    DASHBOARD_DATA.mkdir(parents=True, exist_ok=True)
    for name in BOOTSTRAP_FILES:
        src = ROOT_DATA / name
        dst = DASHBOARD_DATA / name
        if not dst.exists() and src.exists():
            copy2(src, dst)


def strict_refresh(use_cache_only: bool = False) -> None:
    ensure_dashboard_data()
    missing = [name for name in BOOTSTRAP_FILES if not (DASHBOARD_DATA / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"dashboard bootstrap data missing: {missing}. "
            f"Expected local seed files under {DASHBOARD_DATA} or repo data bootstrap."
        )
    if use_cache_only or os.environ.get("DASHBOARD_USE_CACHE_ONLY", "0") == "1":
        return

    loader = DataLoader5m(str(DASHBOARD_DATA))
    try:
        loader.fetch_5m_data(force=False)
        loader.resample_to_1h(pd.read_csv(DASHBOARD_DATA / "btc_usdt_swap_5m.csv"))
        loader.resample_to_4h(pd.read_csv(DASHBOARD_DATA / "btc_usdt_swap_5m.csv"))
    except Exception as exc:
        if not all((DASHBOARD_DATA / name).exists() for name in BOOTSTRAP_FILES):
            raise
        if os.environ.get("DASHBOARD_ALLOW_CACHE_FALLBACK", "0") == "1":
            print(f"[WARN] dashboard refresh failed; using cached data instead: {exc}")
            return
        raise RuntimeError(
            "dashboard refresh failed before signal generation. "
            "Set DASHBOARD_ALLOW_CACHE_FALLBACK=1 only if you intentionally want stale-cache fallback."
        ) from exc


def load_market_data(use_cache_only: bool=False) -> Tuple[pd.DataFrame,pd.DataFrame]:
    strict_refresh(use_cache_only=use_cache_only)
    from canonical_market_data import load_canonical_market_data
    return load_canonical_market_data()


def data_freshness_report(df_5m: pd.DataFrame, df_4h: pd.DataFrame, now_utc=None) -> Dict:
    from runtime_v2.data_quality import inspect_bars
    now_utc=pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    d5=inspect_bars(df_5m,5,now_utc);d4=inspect_bars(df_4h,240,now_utc)
    reasons=["5m_"+x for x in d5["reasons"]]+["4h_"+x for x in d4["reasons"]]
    if d5["gaps"]:reasons.append("5m_gap_in_180d_signal_window")
    if d4["gaps"]:reasons.append("4h_gap_in_180d_signal_window")
    return {"generated_at_utc":str(now_utc),"last_5m_bar_utc":d5["last"],"last_4h_bar_utc":d4["last"],
      "expected_last_5m_open_utc":str(now_utc.floor("5min")-pd.Timedelta(minutes=5)),
      "expected_last_4h_open_utc":str(now_utc.floor("4h")-pd.Timedelta(hours=4)),
      "lag_5m_minutes":d5.get("lag_minutes",float("inf")),"lag_4h_minutes":d4.get("lag_minutes",float("inf")),
      "quality_window_days":180,"missing_5m_bar_gaps":d5["gaps"],"missing_4h_bar_gaps":d4["gaps"],
      "stale_reasons":reasons,"is_stale":bool(reasons),"quality_5m":d5,"quality_4h":d4}


def direct_aux_report() -> Dict:
    report: Dict[str, object] = {}
    file_1h = DASHBOARD_DATA / "btc_usdt_swap_1h.csv"
    file_1d = DASHBOARD_DATA / "btc_usdt_swap_1d.csv"

    if file_1h.exists():
        df_1h = pd.read_csv(file_1h)
        df_1h["timestamp"] = pd.to_datetime(df_1h["timestamp"], utc=True)
        report["last_1h_bar_utc"] = str(df_1h["timestamp"].max())
    if file_1d.exists():
        df_1d = pd.read_csv(file_1d)
        df_1d["timestamp"] = pd.to_datetime(df_1d["timestamp"], utc=True)
        report["last_1d_bar_utc"] = str(df_1d["timestamp"].max())
    return report
