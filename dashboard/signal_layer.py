#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Signal/state layer for the dashboard package."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE_ROOT = REPO_ROOT / "live_operating_layer"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(LIVE_ROOT) not in sys.path:
    sys.path.insert(0, str(LIVE_ROOT))

_stderr_fd = os.dup(2)
_devnull_fd = os.open(os.devnull, os.O_WRONLY)
os.dup2(_devnull_fd, 2)
try:
    from v132_live_operating_layer import (  # noqa: E402
        ADOPTED_POSTURE,
        HARD_CAP,
        build_live_package,
        build_state_series,
        classify_core_riskoff_state,
        classify_governance_alert,
        classify_portfolio_state,
        classify_soft_cap_band,
        days_since_high,
        path_bundle,
        rolling_return,
    )
    from v90_asset_management_system_aligned import current_research_optimal as riskoff_current_research_optimal  # noqa: E402
    from v121_coreonly_riskoff_sellside_ema_audit import build_indicators, build_instability_flags, build_target_trace  # noqa: E402
    from v123_formal_launch_and_layer2_weight_audit import ADOPTED_SPEC, SCENARIOS, base_bundle, simulate_weight_combo  # noqa: E402
finally:
    os.dup2(_stderr_fd, 2)
    os.close(_stderr_fd)
    os.close(_devnull_fd)

from data_layer import data_freshness_report, direct_aux_report, load_market_data


def transition_events(series: pd.Series, active_fn) -> pd.DataFrame:
    cur = series.astype(float)
    prev = cur.shift(1).fillna(cur.iloc[0])
    rows = []
    for ts, p, c in zip(cur.index, prev, cur):
        was_active = active_fn(float(p))
        is_active = active_fn(float(c))
        if not was_active and is_active:
            rows.append({"timestamp": ts, "event": "entry", "value": float(c)})
        elif was_active and not is_active:
            rows.append({"timestamp": ts, "event": "exit", "value": float(c)})
    return pd.DataFrame(rows)


def contiguous_flat_spans(series: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    flat = series.astype(float) <= 1e-9
    spans: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    start = None
    prev_ts = None
    for ts, is_flat in flat.items():
        if is_flat and start is None:
            start = ts
        if not is_flat and start is not None:
            spans.append((start, prev_ts if prev_ts is not None else ts))
            start = None
        prev_ts = ts
    if start is not None and prev_ts is not None:
        spans.append((start, prev_ts))
    return spans


def build_signal_snapshot(use_cache_only: bool = False, variant_id=None) -> Dict:
    from runtime_v2.identity import resolve
    identity = resolve(variant_id)
    df_5m, df_4h = load_market_data(use_cache_only=use_cache_only)
    freshness = data_freshness_report(df_5m, df_4h)
    freshness.update(direct_aux_report())
    bundle = base_bundle(df_5m, df_4h, SCENARIOS[0], atrvt_spec=ADOPTED_POSTURE)
    live_pkg = build_live_package(bundle=bundle)
    riskoff_ind = bundle["core_indicators_4h"].copy()
    core_trace = live_pkg["core_trace_4h"].copy()
    instability = live_pkg["core_instability_4h"].copy()
    s1_gate_trace = live_pkg["s1_gate_trace"].copy()

    idx = live_pkg["equity"].index
    equity = live_pkg["equity"].astype(float)
    total_exp = live_pkg["total_exposure"].astype(float)
    core_exp = live_pkg["core_exposure"].reindex(idx).astype(float)
    s1_exp = live_pkg["sleeve1_exposure"].reindex(idx).astype(float)
    s2_exp = live_pkg["sleeve2_exposure"].reindex(idx).astype(float)
    dd = (equity / equity.cummax() - 1.0) * 100.0
    dsh = days_since_high(equity)
    state_series = live_pkg["state_series"].reindex(idx)
    latest = dict(live_pkg["latest"])
    latest["core_reentry_family"] = str(ADOPTED_SPEC["name"])
    latest["core_instability_source"] = latest.pop("instability_source")
    pb = path_bundle(equity)
    latest["trailing_3m_cluster_loss_pct"] = pb["worst_3m_cluster_return_pct"]
    latest["trailing_6m_cluster_loss_pct"] = pb["worst_6m_cluster_return_pct"]
    latest["governance_alert_level"] = classify_governance_alert(
        latest["current_drawdown_pct"],
        latest["days_since_equity_high"],
        latest["trailing_6m_cluster_loss_pct"],
        latest["total_exposure"],
    )

    recent_bars = 180 * 6
    recent_4h = df_4h.set_index("timestamp").sort_index().tail(recent_bars).copy()
    recent_4h["ema250"] = riskoff_ind["ema"].reindex(recent_4h.index).astype(float)
    recent_4h["ema50"] = riskoff_ind["ema50"].reindex(recent_4h.index).astype(float)
    recent_4h["core_target"] = core_exp.reindex(recent_4h.index).ffill().fillna(0.0).astype(float)
    recent_4h["core_gate"] = core_trace["active_gate"].reindex(recent_4h.index).ffill().fillna("baseline_close3")
    recent_4h["core_instability_state"] = core_trace["instability_state"].reindex(recent_4h.index).ffill().fillna("stable")
    recent_4h["core_instability_source"] = instability["instability_source"].reindex(recent_4h.index).ffill().fillna("stable")
    recent_4h["atr_scale"] = live_pkg["atr_scale"].reindex(recent_4h.index).ffill().fillna(1.0).astype(float)
    recent_4h["atr_scale_s1"] = live_pkg["atr_scale_s1"].reindex(recent_4h.index).ffill().fillna(1.0).astype(float)
    recent_4h["atr_scale_s2"] = live_pkg["atr_scale_s2"].reindex(recent_4h.index).ffill().fillna(1.0).astype(float)
    recent_4h["hv_pct_180d"] = live_pkg["hv_pct_180d"].reindex(recent_4h.index).ffill().astype(float)
    recent_4h["s1_weight"] = s1_exp.reindex(recent_4h.index).fillna(0.0).astype(float)
    recent_4h["s2_weight"] = s2_exp.reindex(recent_4h.index).fillna(0.0).astype(float)
    recent_4h["s1_gate_candidate"] = (
        s1_gate_trace["s1_candidate"].reindex(recent_4h.index).where(lambda s: s.notna(), False).astype(bool)
    )
    recent_4h["s1_gate_pass"] = (
        s1_gate_trace["s1_gate_pass"].reindex(recent_4h.index).where(lambda s: s.notna(), False).astype(bool)
    )
    recent_4h["s1_gate_reason"] = s1_gate_trace["s1_gate_reason"].reindex(recent_4h.index).fillna(
        "disabled" if not bool(latest["s1_gate_enabled"]) else "not_applicable"
    )
    recent_4h["s1_vp_hvn_escape_atr"] = s1_gate_trace["s1_vp_hvn_escape_atr"].reindex(recent_4h.index)
    recent_4h["s1_vp_volume_ratio20"] = s1_gate_trace["s1_vp_volume_ratio20"].reindex(recent_4h.index)
    core_events = transition_events(recent_4h["core_target"], lambda x: x > 1e-9)
    s1_events = transition_events(recent_4h["s1_weight"], lambda x: x > 1e-9)
    s2_events = transition_events(recent_4h["s2_weight"], lambda x: x > 1e-9)
    flat_spans = contiguous_flat_spans(recent_4h["core_target"])

    payload = {
        "variant_id": identity["id"],
        "capital_accounting_mode": identity["accounting_mode"],
        "execution_scope": identity["scope"],
        "timestamp": latest["timestamp"],
        "state": str(state_series.iloc[-1]),
        "portfolio_state": latest["portfolio_state"],
        "core_riskoff_state": latest["core_riskoff_state"],
        "riskoff_active": latest["riskoff_active"],
        "core_exposure": latest["core_exposure"],
        "sleeve1_exposure": latest["sleeve1_exposure"],
        "sleeve2_exposure": latest["sleeve2_exposure"],
        "total_exposure": latest["total_exposure"],
        "cap_headroom": latest["cap_headroom"],
        "hard_cap": HARD_CAP,
        "soft_cap_band": latest["soft_cap_band"],
        "governance_alert_level": latest["governance_alert_level"],
        "core_reentry_family": latest["core_reentry_family"],
        "core_reentry_state": latest["core_reentry_state"],
        "core_reentry_gate": latest["core_reentry_gate"],
        "core_instability_state": latest["core_instability_state"],
        "core_instability_source": latest["core_instability_source"],
        "atr_scale": latest["atr_scale"],
        "atr_scale_s1": latest["atr_scale_s1"],
        "atr_scale_s2": latest["atr_scale_s2"],
        "hv_pct_180d": latest["hv_pct_180d"],
        "atrvt_label": latest["atrvt_label"],
        "atrvt_s1_label": latest["atrvt_s1_label"],
        "atrvt_s2_label": latest["atrvt_s2_label"],
        "atr_ref_days": latest["atr_ref_days"],
        "atr_ref_stat": latest["atr_ref_stat"],
        "atr_scale_min": latest["atr_scale_min"],
        "atr_scale_max": latest["atr_scale_max"],
        "atrvt_s1_ref_days": latest["atrvt_s1_ref_days"],
        "atrvt_s1_ref_stat": latest["atrvt_s1_ref_stat"],
        "atrvt_s1_scale_min": latest["atrvt_s1_scale_min"],
        "atrvt_s1_scale_max": latest["atrvt_s1_scale_max"],
        "atrvt_s2_ref_days": latest["atrvt_s2_ref_days"],
        "atrvt_s2_ref_stat": latest["atrvt_s2_ref_stat"],
        "atrvt_s2_scale_min": latest["atrvt_s2_scale_min"],
        "atrvt_s2_scale_max": latest["atrvt_s2_scale_max"],
        "hv_forced_high_churn": latest["hv_forced_high_churn"],
        "s1_gate_enabled": latest["s1_gate_enabled"],
        "s1_gate_family": latest["s1_gate_family"],
        "s1_gate_label": latest["s1_gate_label"],
        "s1_gate_candidate": latest["s1_gate_candidate"],
        "s1_gate_pass": latest["s1_gate_pass"],
        "s1_gate_reason": latest["s1_gate_reason"],
        "s1_vp_hvn_escape_atr": latest["s1_vp_hvn_escape_atr"],
        "s1_vp_volume_ratio20": latest["s1_vp_volume_ratio20"],
        "current_drawdown_pct": latest["current_drawdown_pct"],
        "days_since_equity_high": latest["days_since_equity_high"],
        "trailing_3m_cluster_loss_pct": latest["trailing_3m_cluster_loss_pct"],
        "trailing_6m_cluster_loss_pct": latest["trailing_6m_cluster_loss_pct"],
        "preferred_onboarding": "immediate_full",
        "adopted_posture": ADOPTED_POSTURE,
        "recent_equity": equity.tail(180 * 6),
        "recent_total_exposure": total_exp.tail(180 * 6),
        "recent_ohlc": recent_4h[["open", "high", "low", "close", "ema250", "ema50", "core_target", "core_gate", "core_instability_state", "core_instability_source", "atr_scale", "atr_scale_s1", "atr_scale_s2", "hv_pct_180d", "s1_weight", "s2_weight", "s1_gate_candidate", "s1_gate_pass", "s1_gate_reason", "s1_vp_hvn_escape_atr", "s1_vp_volume_ratio20"]],
        "core_events": core_events,
        "s1_events": s1_events,
        "s2_events": s2_events,
        "core_flat_spans": flat_spans,
        "data_freshness": freshness,
    }
    return payload
