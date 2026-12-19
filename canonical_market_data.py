#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Canonical local market-data root for the current BTC mainline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import pandas as pd

from universal_data_updater_5m import DataLoader5m
from v85_research_suite_v2 import ensure_datetime


REPO_ROOT = Path(__file__).resolve().parent
DASHBOARD_DATA = REPO_ROOT / "dashboard" / "data"
ROOT_DATA = REPO_ROOT / "data"
REQUIRED_FILES = ("btc_usdt_swap_5m.csv",)


def canonical_market_data_dir() -> Path:
    explicit=os.getenv("TREND_CANONICAL_DATA_DIR")
    if explicit:
        chosen=Path(explicit).expanduser().resolve()
        if not all((chosen/name).is_file() for name in REQUIRED_FILES):raise FileNotFoundError("explicit canonical data source missing")
        return chosen
    if all((DASHBOARD_DATA / name).exists() for name in REQUIRED_FILES):
        return DASHBOARD_DATA
    return ROOT_DATA


def canonical_market_data_label() -> str:
    path = canonical_market_data_dir()
    if path == DASHBOARD_DATA:
        return "dashboard/data"
    return "data"


def load_canonical_market_data() -> Tuple[pd.DataFrame,pd.DataFrame]:
    from runtime_v2.data_quality import complete_resample, inspect_bars
    root=canonical_market_data_dir()
    df5=pd.read_csv(root/"btc_usdt_swap_5m.csv")
    df5["timestamp"]=pd.to_datetime(df5.timestamp,utc=True)
    q=inspect_bars(df5,5)
    fatal=[x for x in q["reasons"] if x not in {"lag","gap_in_window"}]
    if fatal:raise ValueError("canonical market data invalid: "+",".join(fatal))
    # Rebuild in memory from the sole 5m source. Cached high-timeframe files
    # cannot hide a corrected constituent with an unchanged last timestamp.
    df4=complete_resample(df5,"4h")
    return df5,df4
