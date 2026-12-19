#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared OKX execution defaults for the dashboard operating package."""

from __future__ import annotations

DEFAULT_SMOKE_SYMBOL = "BTC/USDT:USDT"
DEFAULT_ENTRY_ORDER_TYPE = "limit"
DEFAULT_ENTRY_REFERENCE = "bid1"
DEFAULT_ENTRY_POST_ONLY = True
DEFAULT_CLOSE_ORDER_TYPE = "market"

MAKER_FEE_BPS = 2.0
TAKER_FEE_BPS = 5.0
ASSUMED_NORMAL_FUNDING_BPS_PER_8H = 0.50

DEFAULT_LEVERAGE = 3
DEFAULT_MARGIN_MODE = "cross"

VALIDATION_SCOPE = [
    "OKX public ticker fetch",
    "OKX private account and open-order reads",
    "Telegram notifications",
    "real limit buy open on BTC-USDT-SWAP",
    "real cancel path",
    "real stop-loss algo placement and replacement",
    "real stop-loss close fill",
    "maker/taker fee observation",
]
