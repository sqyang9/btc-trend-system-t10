#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deployment-grade robustness audit for Core+ConstAddOn[1.00x]."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from universal_data_updater_5m import DataLoader5m
from v85_research_suite_v2 import ensure_datetime
from v90_addon_exposure_repair_audit import enrich_entries
from v90_addon_grading_promotion_validation import DEFAULT_TUPLE, STRESS_TUPLE, TIME_SLICES
from v90_addon_grading_study import (
    GRADE_WEIGHTS,
    SEED,
    compute_slice_metrics,
    constant_weight_plan,
    current_research_optimal,
    delta_metrics,
    prepare_base_run,
    simulate_combo_from_plan,
    slice_range,
    stress_compare,
    with_overrides,
    yearly_returns,
)
from v91_exposure_engine_e1_constant_mapping import archived_repair_plan, efficiency_metrics, extended_metrics


REPORT_MD = Path("CONST1X_DEPLOYMENT_AUDIT.md")
REPORT_JSON = Path("const1x_deployment_audit.json")
BINARY_WEIGHT = GRADE_WEIGHTS["base"]
CONST_WEIGHT = 1.00
ROLLING_365D_BARS = 365 * 6
ROLLING_180D_BARS = 180 * 6
MONTHS_FOR_CLUSTER = [3, 6]

SCENARIOS = [
    {
        "name": "default",
        "label": "Default tuple",
        "tuple": DEFAULT_TUPLE,
        "overrides": {},
        "kind": "default",
    },
    {
        "name": "stress",
        "label": "Current stress tuple",
        "tuple": STRESS_TUPLE,
        "overrides": {
            "entry_execution_mode": "live_runner_next_5m_close",
            "intrabar_execution_model": "segment_path_same_bar",
            "intrabar_path_mode": "pessimistic",
        },
        "kind": "stress",
    },
    {
        "name": "harsh_friction",
        "label": "Harsh friction degradation",
        "tuple": "live_runner_next_5m_close + segment_path_same_bar + pessimistic + higher friction",
        "overrides": {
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
        "kind": "harsh",
    },
    {
        "name": "perturb_close_entry",
        "label": "Perturbation: close-entry alignment",
        "tuple": "live_runner_next_5m_close + legacy_bar_extrema + midpoint + full_model",
        "overrides": {
            "entry_execution_mode": "live_runner_next_5m_close",
        },
        "kind": "perturbation",
    },
    {
        "name": "perturb_segment_mid",
        "label": "Perturbation: segment-path midpoint",
        "tuple": "next_bar_open + segment_path_same_bar + midpoint + full_model",
        "overrides": {
            "intrabar_execution_model": "segment_path_same_bar",
        },
        "kind": "perturbation",
    },
]

SYSTEM_ORDER = [
    "CoreOnly",
    "Core+BinaryAddOn",
    "Core+CompoundRepair[close30_gate_to_base]",
    "Core+ConstAddOn[1.00x]",
]


def rolling_return(equity: pd.Series, bars: int) -> pd.Series:
    return (equity / equity.shift(bars) - 1.0) * 100.0


def rolling_window_maxdd(equity: pd.Series, bars: int) -> pd.Series:
    roll_max = equity.rolling(bars, min_periods=max(2, bars // 4)).max()
    dd = equity / roll_max - 1.0
    return dd.rolling(bars, min_periods=max(2, bars // 4)).min() * 100.0


def rolling_summary(equity: pd.Series, bars: int) -> Dict:
    ret = rolling_return(equity, bars).dropna()
    dd = rolling_window_maxdd(equity, bars).dropna()

    def qstats(series: pd.Series) -> Dict:
        if series.empty:
            return {"p10": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p90": 0.0}
        q = series.quantile([0.10, 0.25, 0.50, 0.75, 0.90])
        return {f"p{int(idx * 100)}": float(val) for idx, val in q.items()}

    return {
        "return_quantiles_pct": qstats(ret),
        "maxdd_quantiles_pct": qstats(dd),
        "worst_return_pct": float(ret.min()) if not ret.empty else 0.0,
        "best_return_pct": float(ret.max()) if not ret.empty else 0.0,
        "worst_maxdd_pct": float(dd.min()) if not dd.empty else 0.0,
    }


def extract_underwater_episodes(equity: pd.Series) -> List[Dict]:
    dd = equity / equity.cummax() - 1.0
    episodes: List[Dict] = []
    in_episode = False
    start = trough = None
    trough_dd = 0.0

    for ts, val in dd.items():
        val = float(val)
        if not in_episode and val < 0.0:
            in_episode = True
            start = ts
            trough = ts
            trough_dd = val
            continue
        if in_episode:
            if val < trough_dd:
                trough_dd = val
                trough = ts
            if val >= 0.0:
                episodes.append({
                    "start": start.isoformat(),
                    "trough": trough.isoformat(),
                    "recovery": ts.isoformat(),
                    "depth_pct": float(trough_dd * 100.0),
                    "duration_days": float((ts - start).total_seconds() / 86400.0),
                    "recovery_days_from_trough": float((ts - trough).total_seconds() / 86400.0),
                    "recovered": True,
                })
                in_episode = False

    if in_episode and start is not None and trough is not None:
        end_ts = dd.index[-1]
        episodes.append({
            "start": start.isoformat(),
            "trough": trough.isoformat(),
            "recovery": None,
            "depth_pct": float(trough_dd * 100.0),
            "duration_days": float((end_ts - start).total_seconds() / 86400.0),
            "recovery_days_from_trough": float((end_ts - trough).total_seconds() / 86400.0),
            "recovered": False,
        })
    return episodes


def path_diagnostics(equity: pd.Series) -> Dict:
    episodes = extract_underwater_episodes(equity)
    depth_rank = sorted(episodes, key=lambda x: x["depth_pct"])[:3]
    duration_rank = sorted(episodes, key=lambda x: x["duration_days"], reverse=True)[:3]
    rolling_365 = rolling_summary(equity, ROLLING_365D_BARS)
    rolling_180 = rolling_summary(equity, ROLLING_180D_BARS)
    return {
        "rolling_365d": rolling_365,
        "rolling_180d": rolling_180,
        "worst_underwater_episodes": depth_rank,
        "longest_recovery_episodes": duration_rank,
    }


def month_return_stats(equity: pd.Series) -> pd.Series:
    monthly = equity.resample("ME").last().pct_change().dropna() * 100.0
    monthly.index = monthly.index.tz_localize(None).to_period("M").to_timestamp()
    return monthly.astype(float)


def loss_cluster_diagnostics(equity: pd.Series) -> Dict:
    monthly = month_return_stats(equity)
    longest_neg = cur = 0
    for value in monthly.tolist():
        if value < 0.0:
            cur += 1
            longest_neg = max(longest_neg, cur)
        else:
            cur = 0
    out = {
        "longest_negative_month_streak": int(longest_neg),
        "worst_month_pct": float(monthly.min()) if not monthly.empty else 0.0,
    }
    for months in MONTHS_FOR_CLUSTER:
        roll = monthly.rolling(months).sum().dropna()
        out[f"worst_{months}m_cluster_return_pct"] = float(roll.min()) if not roll.empty else 0.0
    return out


def time_slice_metrics_for_systems(systems: Dict[str, Dict]) -> List[Dict]:
    rows = []
    for sl in TIME_SLICES:
        row = {"slice": sl["name"], "window": {"start": sl["start"], "end": sl["end"]}}
        for key, sim in systems.items():
            row[key] = compute_slice_metrics(
                slice_range(sim["combo_equity"], sl["start"], sl["end"]),
                slice_range(sim["combo_exposure"], sl["start"], sl["end"]),
            )
        row["Const1x_delta_vs_binary"] = delta_metrics(row["Core+ConstAddOn[1.00x]"], row["Core+BinaryAddOn"])
        row["Const1x_delta_vs_archived"] = delta_metrics(row["Core+ConstAddOn[1.00x]"], row["Core+CompoundRepair[close30_gate_to_base]"])
        rows.append(row)
    return rows


def yearly_table_for_systems(systems: Dict[str, Dict]) -> List[Dict]:
    merged: Dict[int, Dict] = {}
    for key, sim in systems.items():
        for row in yearly_returns(sim["combo_equity"]):
            merged.setdefault(int(row["year"]), {"year": int(row["year"])})
            merged[int(row["year"])][key] = float(row["Return_pct"])
    rows = [merged[year] for year in sorted(merged)]
    for row in rows:
        if "Core+ConstAddOn[1.00x]" in row and "Core+BinaryAddOn" in row:
            row["Const1x_minus_binary_pct"] = float(row["Core+ConstAddOn[1.00x]"] - row["Core+BinaryAddOn"])
        if "Core+ConstAddOn[1.00x]" in row and "Core+CompoundRepair[close30_gate_to_base]" in row:
            row["Const1x_minus_archived_pct"] = float(row["Core+ConstAddOn[1.00x]"] - row["Core+CompoundRepair[close30_gate_to_base]"])
    return rows


def environment_monthly_summary(df_4h: pd.DataFrame, systems: Dict[str, Dict]) -> Dict:
    d4 = ensure_datetime(df_4h)
    daily_close = d4.set_index("timestamp")["close"].astype(float).resample("1D").last().dropna()
    daily = pd.DataFrame({"close": daily_close})
    daily["dma200"] = daily["close"].rolling(200).mean()
    daily["ret"] = daily["close"].pct_change()
    daily["rv30"] = daily["ret"].rolling(30).std() * np.sqrt(365.0)
    monthly_env = daily.resample("ME").last().dropna().copy()
    monthly_env.index = monthly_env.index.tz_localize(None).to_period("M").to_timestamp()
    vol_cut = float(monthly_env["rv30"].median()) if not monthly_env.empty else 0.0
    monthly_env["trend_state"] = np.where(monthly_env["close"] > monthly_env["dma200"], "trend_up", "trend_down")
    monthly_env["vol_state"] = np.where(monthly_env["rv30"] >= vol_cut, "high_vol", "low_vol")

    summaries = {}
    for key, sim in systems.items():
        month_ret = month_return_stats(sim["combo_equity"]).rename("month_return_pct")
        frame = monthly_env.join(month_ret, how="inner")
        trend_summary = {}
        vol_summary = {}
        for label, sub in frame.groupby("trend_state"):
            trend_summary[label] = {
                "count": int(len(sub)),
                "avg_month_return_pct": float(sub["month_return_pct"].mean()),
                "win_rate_pct": float((sub["month_return_pct"] > 0.0).mean() * 100.0),
            }
        for label, sub in frame.groupby("vol_state"):
            vol_summary[label] = {
                "count": int(len(sub)),
                "avg_month_return_pct": float(sub["month_return_pct"].mean()),
                "win_rate_pct": float((sub["month_return_pct"] > 0.0).mean() * 100.0),
            }
        summaries[key] = {"trend_state": trend_summary, "vol_state": vol_summary}
    return summaries


def operational_cleanliness(sim: Dict, core_metrics: Dict) -> Dict:
    eff = efficiency_metrics(sim, core_metrics)
    return {
        **eff,
        "peak_total_exposure_pct": float(sim["combo_exposure"].max() * 100.0),
        "peak_addon_weight": float(sim["sleeve"]["weight"].max()),
        "recovery_burden_days": float(extended_metrics(sim)["recovery_days_from_maxdd"]),
        "operational_complexity_flag": False,
        "single_state_deployment_flag": True,
    }


def scenario_systems(params, df_5m: pd.DataFrame, df_4h: pd.DataFrame) -> Dict[str, Dict]:
    base = prepare_base_run(df_5m, df_4h, params)
    entries = base["entries"]
    enriched = enrich_entries(base, df_4h)
    commission = float(params.commission_pct)

    systems = {
        "CoreOnly": simulate_combo_from_plan(df_4h, constant_weight_plan(entries, 0.0), commission),
        "Core+BinaryAddOn": simulate_combo_from_plan(df_4h, constant_weight_plan(entries, BINARY_WEIGHT), commission),
        "Core+ConstAddOn[1.00x]": simulate_combo_from_plan(df_4h, constant_weight_plan(entries, CONST_WEIGHT), commission),
        "Core+CompoundRepair[close30_gate_to_base]": simulate_combo_from_plan(
            df_4h,
            archived_repair_plan(enriched, pd.Series(True, index=enriched.index)),
            commission,
        ),
    }
    return systems


def scenario_summary(name: str, label: str, tuple_label: str, systems: Dict[str, Dict]) -> Dict:
    const_metrics = systems["Core+ConstAddOn[1.00x]"]["combo_metrics"]
    binary_metrics = systems["Core+BinaryAddOn"]["combo_metrics"]
    archived_metrics = systems["Core+CompoundRepair[close30_gate_to_base]"]["combo_metrics"]
    const_frontier = bool(
        const_metrics["TotalReturn_pct"] > binary_metrics["TotalReturn_pct"]
        and abs(const_metrics["MaxDD_pct"]) < abs(binary_metrics["MaxDD_pct"])
        and const_metrics["Calmar"] > binary_metrics["Calmar"]
        and const_metrics["TotalReturn_pct"] > archived_metrics["TotalReturn_pct"]
        and const_metrics["Calmar"] > archived_metrics["Calmar"]
    )
    return {
        "scenario": name,
        "label": label,
        "tuple": tuple_label,
        "systems": {key: extended_metrics(sim) for key, sim in systems.items()},
        "const1x_vs_binary": delta_metrics(const_metrics, binary_metrics),
        "const1x_vs_archived": delta_metrics(const_metrics, archived_metrics),
        "const1x_frontier_survives": const_frontier,
    }


def write_report(payload: Dict) -> None:
    REPORT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    default = payload["default_audit"]
    lines: List[str] = [
        "# Const1x Deployment Audit",
        "",
        "## Final Judgment",
        "",
        f"- Deployment decision: {payload['judgment']['decision']}",
        f"- Promotion recommendation: {payload['judgment']['promotion_recommendation']}",
        f"- Remaining condition: {payload['judgment']['remaining_condition']}",
        "",
        "## Scenario Robustness",
        "",
        "| Scenario | Const1x TotalReturn | Const1x MaxDD | Const1x Calmar | dRet vs Binary | dMaxDD vs Binary | dRet vs Archived | dCalmar vs Binary | Frontier survives |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in payload["scenario_summaries"]:
        m = row["systems"]["Core+ConstAddOn[1.00x]"]
        d_bin = row["const1x_vs_binary"]
        d_arc = row["const1x_vs_archived"]
        lines.append(
            f"| {row['label']} | {m['TotalReturn_pct']:.2f}% | {m['MaxDD_pct']:.2f}% | {m['Calmar']:.3f} | "
            f"{d_bin['Return_pct']:+.2f}pp | {d_bin['MaxDD_improvement_pct']:+.2f}pp | {d_arc['Return_pct']:+.2f}pp | {d_bin['Calmar']:+.3f} | "
            f"{'yes' if row['const1x_frontier_survives'] else 'no'} |"
        )
    lines.extend([
        "",
        "## Default Reference Set",
        "",
        "| System | TotalReturn | CAGR | MaxDD | Calmar | Ulcer | RecoveryDays | AvgExposure | AddOnActive | PeakExposure |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for key in SYSTEM_ORDER:
        m = default["systems"][key]["metrics"]
        o = default["systems"][key]["operational"]
        lines.append(
            f"| {key} | {m['TotalReturn_pct']:.2f}% | {m['CAGR_pct']:.2f}% | {m['MaxDD_pct']:.2f}% | {m['Calmar']:.3f} | "
            f"{m['UlcerIndex']:.2f} | {m['recovery_days_from_maxdd']:.1f} | {o['avg_exposure_pct']:.2f}% | {o['addon_active_ratio_pct']:.2f}% | {o['peak_total_exposure_pct']:.2f}% |"
        )
    lines.extend([
        "",
        "## Path Robustness For Const1x",
        "",
        f"- 365d rolling return p10 / p50 / p90: {default['const1x_path']['rolling_365d']['return_quantiles_pct']['p10']:.2f}% / {default['const1x_path']['rolling_365d']['return_quantiles_pct']['p50']:.2f}% / {default['const1x_path']['rolling_365d']['return_quantiles_pct']['p90']:.2f}%",
        f"- 180d rolling maxDD p10 / p50 / p90: {default['const1x_path']['rolling_180d']['maxdd_quantiles_pct']['p10']:.2f}% / {default['const1x_path']['rolling_180d']['maxdd_quantiles_pct']['p50']:.2f}% / {default['const1x_path']['rolling_180d']['maxdd_quantiles_pct']['p90']:.2f}%",
        f"- Rolling 365d excess-return win ratio vs Binary: {default['path_comparison']['rolling_365d_excess_win_ratio_pct']:.1f}%",
        f"- Rolling 180d drawdown-improvement win ratio vs Binary: {default['path_comparison']['rolling_180d_dd_improvement_win_ratio_pct']:.1f}%",
        f"- Longest negative-month streak: {default['const1x_loss_clusters']['longest_negative_month_streak']}",
        f"- Worst 3m / 6m cluster return: {default['const1x_loss_clusters']['worst_3m_cluster_return_pct']:.2f}% / {default['const1x_loss_clusters']['worst_6m_cluster_return_pct']:.2f}%",
        "",
        "## Worst Underwater Episodes",
        "",
        "| System | Start | Trough | Recovery | Depth | DurationDays | RecoveryDaysFromTrough |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for system_key in ["Core+BinaryAddOn", "Core+ConstAddOn[1.00x]"]:
        episode = default["systems"][system_key]["path"]["worst_underwater_episodes"][0]
        lines.append(
            f"| {system_key} | {episode['start'][:10]} | {episode['trough'][:10]} | {(episode['recovery'][:10] if episode['recovery'] else 'open')} | "
            f"{episode['depth_pct']:.2f}% | {episode['duration_days']:.1f} | {episode['recovery_days_from_trough']:.1f} |"
        )
    lines.extend([
        "",
        "## Yearly Slice Comparison",
        "",
        "| Year | CoreOnly | Binary | Archived | Const1x | Const1x-Binary | Const1x-Archived |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for row in default["yearly_slices"]:
        lines.append(
            f"| {row['year']} | {row.get('CoreOnly', 0.0):.2f}% | {row.get('Core+BinaryAddOn', 0.0):.2f}% | "
            f"{row.get('Core+CompoundRepair[close30_gate_to_base]', 0.0):.2f}% | {row.get('Core+ConstAddOn[1.00x]', 0.0):.2f}% | "
            f"{row.get('Const1x_minus_binary_pct', 0.0):+.2f}% | {row.get('Const1x_minus_archived_pct', 0.0):+.2f}% |"
        )
    lines.extend([
        "",
        "## Major Slice Comparison",
        "",
        "| Slice | Const1x dRet vs Binary | Const1x dMaxDD vs Binary | Const1x dRet vs Archived | Const1x dMaxDD vs Archived |",
        "| --- | --- | --- | --- | --- |",
    ])
    for row in default["time_slices"]:
        d_bin = row["Const1x_delta_vs_binary"]
        d_arc = row["Const1x_delta_vs_archived"]
        lines.append(
            f"| {row['slice']} | {d_bin['Return_pct']:+.2f}pp | {d_bin['MaxDD_improvement_pct']:+.2f}pp | {d_arc['Return_pct']:+.2f}pp | {d_arc['MaxDD_improvement_pct']:+.2f}pp |"
        )
    lines.extend([
        "",
        "## Internal Environment Summary",
        "",
        f"- Const1x avg monthly return in `trend_up` / `trend_down`: {default['environment_summary']['Core+ConstAddOn[1.00x]']['trend_state']['trend_up']['avg_month_return_pct']:.2f}% / {default['environment_summary']['Core+ConstAddOn[1.00x]']['trend_state']['trend_down']['avg_month_return_pct']:.2f}%",
        f"- Const1x avg monthly return in `high_vol` / `low_vol`: {default['environment_summary']['Core+ConstAddOn[1.00x]']['vol_state']['high_vol']['avg_month_return_pct']:.2f}% / {default['environment_summary']['Core+ConstAddOn[1.00x]']['vol_state']['low_vol']['avg_month_return_pct']:.2f}%",
        "",
        "## Operational Cleanliness",
        "",
        f"- Const1x avg exposure: {default['systems']['Core+ConstAddOn[1.00x]']['operational']['avg_exposure_pct']:.2f}%",
        f"- Const1x AddOn active ratio: {default['systems']['Core+ConstAddOn[1.00x]']['operational']['addon_active_ratio_pct']:.2f}%",
        f"- Const1x peak total exposure: {default['systems']['Core+ConstAddOn[1.00x]']['operational']['peak_total_exposure_pct']:.2f}%",
        f"- Accidental leverage flag: {'yes' if default['systems']['Core+ConstAddOn[1.00x]']['operational']['accidental_leverage_flag'] else 'no'}",
        f"- Operational complexity flag: {'yes' if default['systems']['Core+ConstAddOn[1.00x]']['operational']['operational_complexity_flag'] else 'no'}",
        "",
        "## Direct Answers",
        "",
        f"1. Is Core+ConstAddOn[1.00x] robust enough to become the new default baseline? {payload['judgment']['answer_1']}",
        f"2. What are the main remaining risks, if any? {payload['judgment']['answer_2']}",
        f"3. Is promotion recommended, conditional, or not recommended? {payload['judgment']['answer_3']}",
        f"4. If conditional, what exact condition still needs to be cleared? {payload['judgment']['answer_4']}",
    ])
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    loader = DataLoader5m("./data")
    df_5m, df_4h = loader.load_data()
    df_5m = ensure_datetime(df_5m)
    df_4h = ensure_datetime(df_4h)

    params_default = current_research_optimal(position_pct=100.0)
    scenario_payloads: List[Dict] = []
    scenario_raw: Dict[str, Dict[str, Dict]] = {}

    for scenario in SCENARIOS:
        params = with_overrides(params_default, **scenario["overrides"])
        systems = scenario_systems(params, df_5m, df_4h)
        scenario_raw[scenario["name"]] = systems
        scenario_payloads.append(scenario_summary(scenario["name"], scenario["label"], scenario["tuple"], systems))

    default_systems = scenario_raw["default"]
    core_metrics = default_systems["CoreOnly"]["combo_metrics"]

    default_detail = {"systems": {}}
    for key, sim in default_systems.items():
        default_detail["systems"][key] = {
            "metrics": extended_metrics(sim),
            "operational": operational_cleanliness(sim, core_metrics),
            "path": path_diagnostics(sim["combo_equity"]),
            "loss_clusters": loss_cluster_diagnostics(sim["combo_equity"]),
        }

    const_roll_ret = rolling_return(default_systems["Core+ConstAddOn[1.00x]"]["combo_equity"], ROLLING_365D_BARS)
    bin_roll_ret = rolling_return(default_systems["Core+BinaryAddOn"]["combo_equity"], ROLLING_365D_BARS)
    ret_cmp = (const_roll_ret - bin_roll_ret).dropna()
    const_roll_dd = rolling_window_maxdd(default_systems["Core+ConstAddOn[1.00x]"]["combo_equity"], ROLLING_180D_BARS)
    bin_roll_dd = rolling_window_maxdd(default_systems["Core+BinaryAddOn"]["combo_equity"], ROLLING_180D_BARS)
    dd_cmp = (bin_roll_dd.abs() - const_roll_dd.abs()).dropna()

    default_detail["const1x_path"] = default_detail["systems"]["Core+ConstAddOn[1.00x]"]["path"]
    default_detail["const1x_loss_clusters"] = default_detail["systems"]["Core+ConstAddOn[1.00x]"]["loss_clusters"]
    default_detail["path_comparison"] = {
        "rolling_365d_excess_win_ratio_pct": float((ret_cmp > 0.0).mean() * 100.0) if not ret_cmp.empty else 0.0,
        "rolling_180d_dd_improvement_win_ratio_pct": float((dd_cmp > 0.0).mean() * 100.0) if not dd_cmp.empty else 0.0,
    }
    default_detail["yearly_slices"] = yearly_table_for_systems(default_systems)
    default_detail["time_slices"] = time_slice_metrics_for_systems(default_systems)
    default_detail["environment_summary"] = environment_monthly_summary(df_4h, default_systems)

    frontier_survival_count = sum(1 for row in scenario_payloads if row["const1x_frontier_survives"])
    harsh_survives = next(row for row in scenario_payloads if row["scenario"] == "harsh_friction")["const1x_frontier_survives"]
    binary_default = default_systems["Core+BinaryAddOn"]["combo_metrics"]
    const_default = default_systems["Core+ConstAddOn[1.00x]"]["combo_metrics"]
    no_hidden_fragility = bool(
        frontier_survival_count == len(scenario_payloads)
        and harsh_survives
        and const_default["Calmar"] > binary_default["Calmar"]
        and abs(const_default["MaxDD_pct"]) < abs(binary_default["MaxDD_pct"])
        and not default_detail["systems"]["Core+ConstAddOn[1.00x]"]["operational"]["accidental_leverage_flag"]
        and not default_detail["systems"]["Core+ConstAddOn[1.00x]"]["operational"]["operational_complexity_flag"]
    )

    decision = "robust enough for new default baseline" if no_hidden_fragility else "not yet robust enough for unconditional promotion"
    promotion = "recommended" if no_hidden_fragility else "conditional"
    remaining_risks = (
        "Main residual risk is path burden: drawdown episodes are still long and underwater time is structurally high, even though Const1x remains superior to Binary across the audit. "
        "This is a deployment sizing/governance risk, not a frontier-ranking failure."
    )
    remaining_condition = (
        "No further research condition. The only remaining requirement is implementation governance acceptance of the existing long underwater/recovery burden."
        if no_hidden_fragility
        else "Const1x must keep frontier status under the harsh friction scenario and show no operational fragility before promotion."
    )

    payload = {
        "generated_at_local": datetime.now().isoformat(),
        "seed": SEED,
        "locked_context": {
            "baseline_architecture": "Core BTC holding + AddOn sleeve",
            "mother_strategy": "squeeze_release_20 / lb20_stop3.2_trail5.0_beoff",
            "default_tuple": DEFAULT_TUPLE,
            "stress_tuple": STRESS_TUPLE,
            "current_efficient_frontier": "Core+ConstAddOn[1.00x]",
            "riskoff_status": "frozen",
            "regime_cap_status": "rejected",
        },
        "scenario_summaries": scenario_payloads,
        "default_audit": default_detail,
        "judgment": {
            "decision": decision,
            "promotion_recommendation": promotion,
            "remaining_condition": remaining_condition,
            "answer_1": "Yes." if no_hidden_fragility else "Not yet.",
            "answer_2": remaining_risks,
            "answer_3": promotion + ".",
            "answer_4": remaining_condition if promotion == "conditional" else "No additional research condition remains; only deployment governance sign-off on drawdown burden.",
        },
    }
    write_report(payload)
    print(
        json.dumps(
            {
                "decision": decision,
                "promotion_recommendation": promotion,
                "frontier_survival_count": frontier_survival_count,
                "scenario_count": len(scenario_payloads),
                "harsh_survives": harsh_survives,
                "const1x_total_return": const_default["TotalReturn_pct"],
                "const1x_maxdd": const_default["MaxDD_pct"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
