#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Adoption audit for full-stack cash-like Risk-Off overlays on the current formal portfolio."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Dict, List

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from universal_data_updater_5m import DataLoader5m
from v85_research_suite_v2 import ensure_datetime
from v90_addon_grading_study import INIT_EQUITY, constant_weight_plan, current_research_optimal as formal_current_research_optimal, prepare_base_run
from v90_asset_management_system_aligned import (
    apply_side_bps,
    compute_metrics,
    current_research_optimal as riskoff_current_research_optimal,
    slippage_bps,
    simulate_core,
)
from v90_riskoff_promotion_validation import load_overlay
from v91_exposure_engine_e1_constant_mapping import extended_metrics
from v92_const1x_deployment_audit import loss_cluster_diagnostics, path_diagnostics
from v95_range_rotation_mean_reversion_audit import make_range_rotation_params, run_range_rotation_candidate
from v96_range_rotation_mean_reversion_s3_audit import scenario_systems
from v110_riskoff_lowvalue_reentry_candidates import build_bundle as build_riskoff_bundle


AUDIT_MD = Path("FULLSTACK_RISKOFF_ADOPTION_AUDIT.md")
REPORT_JSON = Path("fullstack_riskoff_adoption_audit.json")
PLOTS_HTML = Path("FULLSTACK_RISKOFF_ADOPTION_PLOTS.html")
CANDIDATES = ["RO_LOWVALUE_WEEKLY_RSI30_HOLD", "RO_LOWVALUE_4H_RSI10_HOLD"]

SCENARIOS = [
    {
        "name": "default",
        "label": "Default tuple",
        "formal_overrides": {},
        "riskoff_overrides": {
            "entry_execution_mode": "next_bar_open",
            "intrabar_execution_model": "legacy_bar_extrema",
            "intrabar_path_mode": "midpoint",
        },
    },
    {
        "name": "stress",
        "label": "Stress tuple",
        "formal_overrides": {
            "entry_execution_mode": "live_runner_next_5m_close",
            "intrabar_execution_model": "segment_path_same_bar",
            "intrabar_path_mode": "pessimistic",
        },
        "riskoff_overrides": {
            "entry_execution_mode": "live_runner_next_5m_close",
            "intrabar_execution_model": "segment_path_same_bar",
            "intrabar_path_mode": "pessimistic",
        },
    },
    {
        "name": "harsh_friction",
        "label": "Harsh friction",
        "formal_overrides": {
            "entry_execution_mode": "live_runner_next_5m_close",
            "intrabar_execution_model": "segment_path_same_bar",
            "intrabar_path_mode": "pessimistic",
            "commission_pct": 0.12,
            "close_delay_bps": 12.0,
            "slippage_fixed_bps": 8.0,
            "slippage_breakout_extra_bps": 8.0,
            "slippage_stop_extra_bps": 12.0,
            "slippage_range_weight": 0.08,
            "slippage_max_bps": 35.0,
        },
        "riskoff_overrides": {
            "entry_execution_mode": "live_runner_next_5m_close",
            "intrabar_execution_model": "segment_path_same_bar",
            "intrabar_path_mode": "pessimistic",
            "commission_pct": 0.12,
            "close_delay_bps": 12.0,
            "slippage_fixed_bps": 8.0,
            "slippage_breakout_extra_bps": 8.0,
            "slippage_stop_extra_bps": 12.0,
            "slippage_range_weight": 0.08,
            "slippage_max_bps": 35.0,
        },
    },
]


def path_bundle(equity: pd.Series) -> Dict:
    pdx = path_diagnostics(equity)
    clusters = loss_cluster_diagnostics(equity)
    maxdd_episode = pdx["worst_underwater_episodes"][0] if pdx["worst_underwater_episodes"] else None
    return {
        "worst_3m_cluster_return_pct": float(clusters["worst_3m_cluster_return_pct"]),
        "worst_6m_cluster_return_pct": float(clusters["worst_6m_cluster_return_pct"]),
        "rolling_180d_worst_maxdd_pct": float(pdx["rolling_180d"]["worst_maxdd_pct"]),
        "rolling_365d_worst_return_pct": float(pdx["rolling_365d"]["worst_return_pct"]),
        "longest_negative_month_streak": int(clusters["longest_negative_month_streak"]),
        "recovery_days_from_maxdd": (
            float(maxdd_episode["recovery_days_from_trough"]) if maxdd_episode is not None else 0.0
        ),
    }


def build_first5_mapping(df_5m: pd.DataFrame, df_4h_index: pd.Index) -> Dict[pd.Timestamp, pd.Series | None]:
    d5 = ensure_datetime(df_5m).set_index("timestamp").sort_index()
    mapping: Dict[pd.Timestamp, pd.Series | None] = {}
    for ts in df_4h_index:
        first = d5[(d5.index >= ts) & (d5.index < ts + timedelta(hours=4))]
        mapping[ts] = first.iloc[0] if len(first) else None
    return mapping


def forced_exit_price(ts: pd.Timestamp, row_4h: pd.Series, first5: pd.Series | None, params) -> float:
    raw = float(row_4h["open"])
    bar_5m = None
    if params.entry_execution_mode == "live_runner_next_5m_close" and first5 is not None:
        raw = float(first5["close"])
        bar_5m = first5
    bps = slippage_bps(params, row_4h, bar_5m)
    return float(apply_side_bps(raw, "sell", bps))


def simulate_trade_events_with_gate(
    df_4h: pd.DataFrame,
    df_5m: pd.DataFrame,
    trades: pd.DataFrame,
    core_gate: pd.Series,
    params,
    weight_col: str,
    default_weight: float,
) -> Dict:
    d4 = ensure_datetime(df_4h).set_index("timestamp").sort_index()
    gate = core_gate.reindex(d4.index).ffill().fillna(1.0).astype(float)
    first5_map = build_first5_mapping(df_5m, d4.index)

    items = trades.copy()
    items["entry_time"] = pd.to_datetime(items["entry_time"], utc=True)
    items["exit_time"] = pd.to_datetime(items["exit_time"], utc=True)
    items = items.sort_values("entry_time").reset_index(drop=True)

    cash = float(INIT_EQUITY)
    qty = 0.0
    current_weight = 0.0
    current_idx = None
    active_exit_time = None
    active_exit_price = None
    accepted = 0
    forced_exits = 0
    rows: List[Dict] = []

    entry_ptr = 0
    for ts, row in d4.iterrows():
        gate_on = bool(gate.loc[ts] > 0.9999)

        if qty > 0.0 and not gate_on:
            px = forced_exit_price(ts, row, first5_map.get(ts), params)
            cash += qty * px * (1.0 - float(params.commission_pct) / 100.0)
            qty = 0.0
            current_weight = 0.0
            current_idx = None
            active_exit_time = None
            active_exit_price = None
            forced_exits += 1

        if qty > 0.0 and active_exit_time is not None and active_exit_time <= ts:
            px = float(active_exit_price)
            cash += qty * px * (1.0 - float(params.commission_pct) / 100.0)
            qty = 0.0
            current_weight = 0.0
            current_idx = None
            active_exit_time = None
            active_exit_price = None

        while entry_ptr < len(items) and items.loc[entry_ptr, "entry_time"] <= ts:
            rec = items.loc[entry_ptr]
            rec_gate = bool(gate.reindex([rec["entry_time"]], method="ffill").fillna(1.0).iloc[0] > 0.9999)
            if qty <= 0.0 and gate_on and rec_gate:
                weight = float(rec[weight_col]) if weight_col in rec and pd.notna(rec[weight_col]) else float(default_weight)
                entry_price = float(rec["entry_price"])
                if entry_price > 0.0 and weight > 0.0:
                    target_qty = (weight * cash) / max(entry_price * (1.0 + float(params.commission_pct) / 100.0), 1e-12)
                    cost = target_qty * entry_price * (1.0 + float(params.commission_pct) / 100.0)
                    cash -= cost
                    qty = target_qty
                    current_weight = weight
                    current_idx = int(entry_ptr)
                    active_exit_time = pd.Timestamp(rec["exit_time"])
                    active_exit_price = float(rec["exit_price"])
                    accepted += 1
            entry_ptr += 1

        equity = cash + qty * float(row["close"])
        rows.append({"time": ts, "equity": equity, "weight": current_weight if qty > 0.0 else 0.0})

    out = pd.DataFrame(rows).set_index("time")
    return {
        "equity": out["equity"].astype(float),
        "weight": out["weight"].astype(float),
        "active_ratio_pct": float((out["weight"] > 0.0).mean() * 100.0),
        "accepted_trade_count": int(accepted),
        "forced_exit_count": int(forced_exits),
    }


def fullstack_combo(df_4h: pd.DataFrame, df_5m: pd.DataFrame, formal_payload: Dict, plan: pd.DataFrame, rr_result: Dict, core_target: pd.Series, riskoff_params) -> Dict:
    d4 = ensure_datetime(df_4h).set_index("timestamp").sort_index()
    core_sim = simulate_core(df_5m, df_4h, core_target.reindex(d4.index).ffill().fillna(1.0), riskoff_params, riskoff_params.entry_execution_mode)
    core_eq = core_sim["equity"]["equity"].reindex(d4.index).ffill().bfill().astype(float)
    core_exp = core_sim["equity"]["exposure"].reindex(d4.index).ffill().bfill().astype(float)

    s1 = simulate_trade_events_with_gate(df_4h, df_5m, plan, core_exp, riskoff_params, "addon_weight", 1.0)
    s2 = simulate_trade_events_with_gate(df_4h, df_5m, rr_result["trade_meta"], core_exp, riskoff_params, "__missing__", 1.0)

    combo_eq = core_eq + (s1["equity"] - INIT_EQUITY) + (s2["equity"] - INIT_EQUITY)
    combo_exp = core_exp + s1["weight"] + s2["weight"]
    metrics = extended_metrics({"combo_equity": combo_eq, "combo_metrics": compute_metrics(combo_eq, combo_exp)})
    return {
        "combo_equity": combo_eq.astype(float),
        "combo_exposure": combo_exp.astype(float),
        "metrics": metrics,
        "path": path_bundle(combo_eq),
        "avg_total_exposure_pct": float(combo_exp.mean() * 100.0),
        "peak_total_exposure_pct": float(combo_exp.max() * 100.0),
        "avg_core_exposure_pct": float(core_exp.mean() * 100.0),
        "riskoff_active_ratio_pct": float((core_exp < 0.9999).mean() * 100.0),
        "sleeve1_active_ratio_pct": float(s1["active_ratio_pct"]),
        "sleeve2_active_ratio_pct": float(s2["active_ratio_pct"]),
        "sleeve1_accepted_trades": int(s1["accepted_trade_count"]),
        "sleeve2_accepted_trades": int(s2["accepted_trade_count"]),
        "sleeve1_forced_exits": int(s1["forced_exit_count"]),
        "sleeve2_forced_exits": int(s2["forced_exit_count"]),
        "causality": core_sim["causality"],
    }


def write_report(report: Dict) -> None:
    default = report["default"]
    base = default["FormalPortfolio"]
    lines = [
        "# Full-Stack Risk-Off Adoption Audit",
        "",
        "- Semantics: full-stack cash-like Risk-Off. `Core + Sleeve #1 + Sleeve #2` all flatten when Risk-Off is active.",
        "- Re-entry restores core first; sleeves only participate when core is on and fresh native trades occur.",
        "",
        "## Default",
        "",
        "| System | Return% | CAGR% | Sharpe | Calmar | MaxDD% | RecoveryDays | Worst3m | Worst6m | AvgTotalExp% | AvgCoreExp% | RiskOffActive% | S1Active% | S2Active% |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key in ["FormalPortfolio"] + CANDIDATES:
        row = default[key]
        label = "Formal Portfolio" if key == "FormalPortfolio" else f"Formal + {key}"
        core_exp = 100.0 if key == "FormalPortfolio" else row["avg_core_exposure_pct"]
        riskoff = 0.0 if key == "FormalPortfolio" else row["riskoff_active_ratio_pct"]
        lines.append(
            f"| {label} | {row['metrics']['TotalReturn_pct']:.2f} | {row['metrics']['CAGR_pct']:.2f} | {row['metrics']['Sharpe']:.3f} | "
            f"{row['metrics']['Calmar']:.3f} | {row['metrics']['MaxDD_pct']:.2f} | {row['metrics']['recovery_days_from_maxdd']:.1f} | "
            f"{row['path']['worst_3m_cluster_return_pct']:.2f} | {row['path']['worst_6m_cluster_return_pct']:.2f} | {row['avg_total_exposure_pct']:.2f} | "
            f"{core_exp:.2f} | {riskoff:.2f} | {row['sleeve1_active_ratio_pct']:.2f} | {row['sleeve2_active_ratio_pct']:.2f} |"
        )
    lines.extend([
        "",
        "## Stress / Harsh Delta Vs Formal",
        "",
        "| System | Stress dReturn | Stress dCalmar | Stress dMaxDD | Harsh dReturn | Harsh dCalmar | Harsh dMaxDD |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for key in CANDIDATES:
        s = report["stress"][key]["metrics"]
        sb = report["stress"]["FormalPortfolio"]["metrics"]
        h = report["harsh_friction"][key]["metrics"]
        hb = report["harsh_friction"]["FormalPortfolio"]["metrics"]
        lines.append(
            f"| Formal + {key} | {s['TotalReturn_pct'] - sb['TotalReturn_pct']:+.2f}pp | {s['Calmar'] - sb['Calmar']:+.3f} | {s['MaxDD_pct'] - sb['MaxDD_pct']:+.2f}pp | "
            f"{h['TotalReturn_pct'] - hb['TotalReturn_pct']:+.2f}pp | {h['Calmar'] - hb['Calmar']:+.3f} | {h['MaxDD_pct'] - hb['MaxDD_pct']:+.2f}pp |"
        )
    AUDIT_MD.write_text("\n".join(lines), encoding="utf-8")


def write_plot(default: Dict) -> None:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.62, 0.38], subplot_titles=("Equity Curves", "Underwater Curves"))
    curves = [
        ("Formal Portfolio", default["FormalPortfolio"]["combo_equity"], "#0f172a"),
        ("Formal + RO_LOWVALUE_WEEKLY_RSI30_HOLD", default["RO_LOWVALUE_WEEKLY_RSI30_HOLD"]["combo_equity"], "#059669"),
        ("Formal + RO_LOWVALUE_4H_RSI10_HOLD", default["RO_LOWVALUE_4H_RSI10_HOLD"]["combo_equity"], "#dc2626"),
    ]
    for label, series, color in curves:
        uw = (series / series.cummax() - 1.0) * 100.0
        fig.add_trace(go.Scatter(x=series.index, y=series, mode="lines", name=label, line=dict(width=2.0, color=color)), row=1, col=1)
        fig.add_trace(go.Scatter(x=uw.index, y=uw, mode="lines", name=f"{label} UW", line=dict(width=1.2, color=color), showlegend=False), row=2, col=1)
    fig.update_layout(template="plotly_white", height=960, hovermode="x unified", title="Full-Stack Risk-Off Adoption Audit")
    fig.update_yaxes(title_text="Equity", row=1, col=1)
    fig.update_yaxes(title_text="Underwater %", row=2, col=1)
    PLOTS_HTML.write_text(fig.to_html(full_html=True, include_plotlyjs=True), encoding="utf-8")


def main():
    loader = DataLoader5m("./data")
    df_5m, df_4h = loader.load_data()
    df_5m = ensure_datetime(df_5m)
    df_4h = ensure_datetime(df_4h)
    overlay = load_overlay()
    report: Dict[str, Dict] = {}

    for scenario in SCENARIOS:
        formal_params = formal_current_research_optimal(**scenario["formal_overrides"])
        range_params = make_range_rotation_params(**scenario["formal_overrides"])
        formal_payload = scenario_systems(formal_params, range_params, df_5m, df_4h)
        base = prepare_base_run(df_5m, df_4h, formal_params)
        plan = constant_weight_plan(base["entries"], 1.0)
        rr_result = run_range_rotation_candidate(df_5m, df_4h, range_params)

        riskoff_params = riskoff_current_research_optimal(**scenario["riskoff_overrides"])
        bundle = build_riskoff_bundle(df_5m, df_4h, overlay, riskoff_params, riskoff_params.entry_execution_mode)

        formal_sys = formal_payload["systems"]["Core+ConstAddOn[1.00x]+RangeRotation"]
        rows = {
            "FormalPortfolio": {
                "combo_equity": formal_sys["combo_equity"].astype(float),
                "combo_exposure": formal_sys["combo_exposure"].astype(float),
                "metrics": extended_metrics({"combo_equity": formal_sys["combo_equity"], "combo_metrics": formal_sys["combo_metrics"]}),
                "path": path_bundle(formal_sys["combo_equity"]),
                "avg_total_exposure_pct": float(formal_sys["combo_exposure"].mean() * 100.0),
                "peak_total_exposure_pct": float(formal_sys["combo_exposure"].max() * 100.0),
                "sleeve1_active_ratio_pct": float((formal_payload["systems"]["Core+ConstAddOn[1.00x]"]["sleeve"]["weight"] > 0).mean() * 100.0),
                "sleeve2_active_ratio_pct": float((formal_payload["candidate_sleeve"]["weight"] > 0).mean() * 100.0),
            }
        }
        for name in CANDIDATES:
            core_target = (bundle["systems"][f"Core+AddOnOverlay+{name}"]["target"].astype(float) >= 0.9999).astype(float)
            rows[name] = fullstack_combo(df_4h, df_5m, formal_payload, plan, rr_result, core_target, riskoff_params)
        report[scenario["name"]] = rows

    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    write_report(report)
    write_plot(report["default"])
    print(json.dumps({"audit": AUDIT_MD.name, "plots": PLOTS_HTML.name, "json": REPORT_JSON.name}, ensure_ascii=False))


if __name__ == "__main__":
    main()
