#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""First-pass BitLangLang phase-classifier risk screen.

This is an independent research script. It tests whether a six-stage lifecycle
classifier can improve the current BTC mainline by allowing risk in phases
1/2/4 and reducing or vetoing risk in phases 3/5/6.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
for path in [ROOT, HERE]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

if "plotly" not in sys.modules:
    plotly_stub = types.ModuleType("plotly")
    graph_objects_stub = types.ModuleType("plotly.graph_objects")
    subplots_stub = types.ModuleType("plotly.subplots")
    subplots_stub.make_subplots = None
    sys.modules["plotly"] = plotly_stub
    sys.modules["plotly.graph_objects"] = graph_objects_stub
    sys.modules["plotly.subplots"] = subplots_stub

from canonical_market_data import load_canonical_market_data
from v85_research_suite_v2 import ensure_datetime
from v90_addon_grading_study import INIT_EQUITY
from v90_asset_management_system_aligned import compute_metrics
from v90_trend_long_mother import TrendIndicatorEngine
from v91_exposure_engine_e1_constant_mapping import extended_metrics
from v123_formal_launch_and_layer2_weight_audit import SCENARIOS, base_bundle, path_bundle


OUT_MD = HERE / "PHASE_CLASSIFIER_SCREEN.md"
OUT_JSON = HERE / "phase_classifier_screen.json"
SUMMARY_CSV = HERE / "phase_classifier_summary.csv"
ANNUAL_CSV = HERE / "phase_classifier_annual.csv"
OOS_CSV = HERE / "phase_classifier_oos.csv"
ATTRIBUTION_CSV = HERE / "phase_classifier_attribution.csv"


CANDIDATES: List[Dict] = [
    {
        "key": "addon_floor_070",
        "description": "Core unchanged; S1/S2 cut to 0.70x in phases 3/5/6.",
        "core": {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0, 6: 1.0},
        "s1": {1: 1.0, 2: 1.0, 3: 0.70, 4: 1.0, 5: 0.70, 6: 0.70},
        "s2": {1: 1.0, 2: 1.0, 3: 0.70, 4: 1.0, 5: 0.70, 6: 0.70},
    },
    {
        "key": "addon_floor_050",
        "description": "Core unchanged; S1/S2 cut to 0.50x in phases 3/5/6.",
        "core": {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0, 6: 1.0},
        "s1": {1: 1.0, 2: 1.0, 3: 0.50, 4: 1.0, 5: 0.50, 6: 0.50},
        "s2": {1: 1.0, 2: 1.0, 3: 0.50, 4: 1.0, 5: 0.50, 6: 0.50},
    },
    {
        "key": "addon_veto_bad",
        "description": "Core unchanged; S1/S2 vetoed in phases 3/5/6.",
        "core": {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0, 6: 1.0},
        "s1": {1: 1.0, 2: 1.0, 3: 0.0, 4: 1.0, 5: 0.0, 6: 0.0},
        "s2": {1: 1.0, 2: 1.0, 3: 0.0, 4: 1.0, 5: 0.0, 6: 0.0},
    },
    {
        "key": "portfolio_floor_080",
        "description": "Core/S1/S2 all cut to 0.80x in phases 3/5/6.",
        "core": {1: 1.0, 2: 1.0, 3: 0.80, 4: 1.0, 5: 0.80, 6: 0.80},
        "s1": {1: 1.0, 2: 1.0, 3: 0.80, 4: 1.0, 5: 0.80, 6: 0.80},
        "s2": {1: 1.0, 2: 1.0, 3: 0.80, 4: 1.0, 5: 0.80, 6: 0.80},
    },
    {
        "key": "portfolio_floor_070",
        "description": "Core/S1/S2 all cut to 0.70x in phases 3/5/6.",
        "core": {1: 1.0, 2: 1.0, 3: 0.70, 4: 1.0, 5: 0.70, 6: 0.70},
        "s1": {1: 1.0, 2: 1.0, 3: 0.70, 4: 1.0, 5: 0.70, 6: 0.70},
        "s2": {1: 1.0, 2: 1.0, 3: 0.70, 4: 1.0, 5: 0.70, 6: 0.70},
    },
    {
        "key": "weighted_lifecycle",
        "description": "Lifecycle gradient: phase 3 mild cut, phase 5/6 stronger cut.",
        "core": {1: 1.0, 2: 1.0, 3: 0.90, 4: 1.0, 5: 0.80, 6: 0.70},
        "s1": {1: 1.0, 2: 1.0, 3: 0.75, 4: 1.0, 5: 0.50, 6: 0.40},
        "s2": {1: 1.0, 2: 1.0, 3: 0.75, 4: 1.0, 5: 0.50, 6: 0.40},
    },
]


def rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    avg_up = up.ewm(alpha=1.0 / length, adjust=False).mean()
    avg_down = down.ewm(alpha=1.0 / length, adjust=False).mean()
    rs = avg_up / avg_down.replace(0.0, np.nan)
    return (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)


def build_phase_classifier(df_4h: pd.DataFrame) -> pd.DataFrame:
    """Build a deterministic 4h six-stage lifecycle classifier."""
    d4 = ensure_datetime(df_4h).set_index("timestamp").sort_index().copy()
    engine = TrendIndicatorEngine()
    d4["atr14"] = engine.calc_atr(d4, 14)
    d4["ema20"] = engine.calc_ema(d4["close"], 20)
    d4["ema50"] = engine.calc_ema(d4["close"], 50)
    d4["ema120"] = engine.calc_ema(d4["close"], 120)
    d4["ema200"] = engine.calc_ema(d4["close"], 200)
    d4["rsi14"] = rsi(d4["close"], 14)
    d4["ret_20"] = d4["close"] / d4["close"].shift(20) - 1.0
    d4["ret_40"] = d4["close"] / d4["close"].shift(40) - 1.0
    d4["ret_90"] = d4["close"] / d4["close"].shift(90) - 1.0

    prior_high_60 = d4["high"].shift(1).rolling(60).max()
    prior_low_60 = d4["low"].shift(1).rolling(60).min()
    prior_high_120 = d4["high"].shift(1).rolling(120).max()
    prior_low_120 = d4["low"].shift(1).rolling(120).min()
    range_20 = d4["high"].rolling(20).max() - d4["low"].rolling(20).min()
    range_80 = d4["high"].rolling(80).max() - d4["low"].rolling(80).min()

    d4["range_pos_120"] = ((d4["close"] - prior_low_120) / (prior_high_120 - prior_low_120)).replace([np.inf, -np.inf], np.nan).fillna(0.5)
    d4["drawdown_120"] = d4["close"] / prior_high_120.replace(0.0, np.nan) - 1.0
    d4["range_contract"] = (range_20 / range_80.replace(0.0, np.nan)).fillna(1.0)
    d4["ema50_slope_20"] = d4["ema50"] - d4["ema50"].shift(20)
    d4["ema200_slope_40"] = d4["ema200"] - d4["ema200"].shift(40)

    breakout = (
        (d4["close"] > prior_high_60 + 0.15 * d4["atr14"])
        & (d4["range_contract"].shift(1) <= 0.78)
        & (d4["ret_40"] > 0.04)
    ).fillna(False)
    uptrend = (
        (d4["close"] > d4["ema50"])
        & (d4["ema50"] > d4["ema120"])
        & (d4["ema50_slope_20"] > 0.0)
    ).fillna(False)
    down_or_late = (
        (d4["close"] < d4["ema120"])
        | ((d4["ema50"] < d4["ema120"]) & (d4["ema50_slope_20"] < 0.0))
        | (d4["drawdown_120"] <= -0.24)
    ).fillna(False)
    topping = (
        uptrend
        & (d4["range_pos_120"] >= 0.82)
        & ((d4["rsi14"] < d4["rsi14"].shift(12)) | (d4["close"] < d4["ema20"]))
        & (d4["ret_90"] > 0.20)
    ).fillna(False)
    chop_after_advance = (
        (~down_or_late)
        & (d4["ret_90"] > 0.18)
        & (d4["drawdown_120"].between(-0.24, -0.08))
        & (d4["range_contract"] >= 0.72)
        & (d4["close"].between(d4["ema50"] * 0.92, d4["ema50"] * 1.12))
    ).fillna(False)
    minor_disagreement = (
        uptrend
        & (d4["drawdown_120"].between(-0.14, -0.02))
        & (d4["close"] >= d4["ema50"] * 0.96)
    ).fillna(False)
    second_wave = (
        uptrend
        & (d4["ret_20"] > 0.06)
        & (d4["close"] > d4["ema20"])
        & (d4["drawdown_120"] > -0.08)
        & (d4["range_pos_120"] >= 0.62)
    ).fillna(False)

    phase = pd.Series(6, index=d4.index, dtype=int)
    phase.loc[uptrend] = 2
    phase.loc[breakout] = 1
    # Keep breakout context alive for roughly 10 trading days on 4h bars.
    recent_breakout = breakout.rolling(60).max().fillna(False).astype(bool)
    phase.loc[recent_breakout & uptrend & (d4["ret_40"] > 0.02)] = 1
    phase.loc[minor_disagreement] = 2
    phase.loc[second_wave] = 4
    phase.loc[chop_after_advance] = 3
    phase.loc[topping] = 5
    phase.loc[down_or_late] = 6
    phase.loc[(~uptrend) & (~down_or_late) & (d4["range_contract"] >= 0.70)] = 3

    labels = {
        1: "phase1_breakout_start",
        2: "phase2_minor_disagreement",
        3: "phase3_large_disagreement_chop",
        4: "phase4_second_wave",
        5: "phase5_topping",
        6: "phase6_late_decline_chop",
    }
    d4["phase"] = phase.astype(int)
    d4["phase_label"] = d4["phase"].map(labels)
    d4["risk_allowed"] = d4["phase"].isin([1, 2, 4])
    return d4.reset_index()


def phase_multiplier(phase: pd.Series, mapping: Dict[int, float]) -> pd.Series:
    return phase.map(mapping).astype(float).fillna(1.0)


def scale_sleeve_with_leg_cap(
    equity: pd.Series,
    raw_weight: pd.Series,
    scale: pd.Series,
    *,
    leg_cap: float = 1.0,
) -> tuple[pd.Series, pd.Series]:
    eq = equity.astype(float)
    wt = raw_weight.astype(float).reindex(eq.index).ffill().fillna(0.0)
    scl = scale.astype(float).reindex(eq.index).ffill().fillna(1.0)
    cap_scale = pd.Series(np.inf, index=eq.index, dtype=float)
    active = wt > 1e-12
    cap_scale.loc[active] = float(leg_cap) / wt.loc[active]
    eff_scale = pd.concat([scl, cap_scale], axis=1).min(axis=1).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    eff_scale = eff_scale.where(active, 0.0)

    ret = eq.pct_change().fillna(0.0)
    prev_eff = eff_scale.shift(1).fillna(0.0)
    scaled = pd.Series(index=eq.index, dtype=float)
    scaled.iloc[0] = INIT_EQUITY
    for i in range(1, len(eq)):
        scaled.iloc[i] = scaled.iloc[i - 1] * (1.0 + ret.iloc[i] * prev_eff.iloc[i])
    return scaled.astype(float), (wt * eff_scale).clip(upper=float(leg_cap)).astype(float)


def combine_budget(bundle: Dict, phase_df: pd.DataFrame, spec: Dict | None = None) -> Dict:
    idx = bundle["index"]
    phase = phase_df.set_index("timestamp")["phase"].reindex(idx).ffill().bfill().astype(int)
    if spec is None:
        core_mult = pd.Series(1.0, index=idx)
        s1_phase_mult = pd.Series(1.0, index=idx)
        s2_phase_mult = pd.Series(1.0, index=idx)
    else:
        core_mult = phase_multiplier(phase, spec["core"])
        s1_phase_mult = phase_multiplier(phase, spec["s1"])
        s2_phase_mult = phase_multiplier(phase, spec["s2"])

    core_pnl = bundle["base_core_pnl"].astype(float).reindex(idx).fillna(0.0) * core_mult.shift(1).fillna(1.0)
    core_weight = (bundle["base_core_exposure"].astype(float).reindex(idx).fillna(0.0) * core_mult).clip(upper=1.0)

    s1_scale = bundle["atr_scale_s1"].astype(float).reindex(idx).ffill().fillna(1.0) * s1_phase_mult
    s1_eq, s1_w = scale_sleeve_with_leg_cap(
        bundle["base_s1_equity"].reindex(idx).ffill().bfill().astype(float),
        bundle["base_s1_weight"].reindex(idx).fillna(0.0).astype(float),
        s1_scale,
        leg_cap=1.0,
    )
    s2_scale = bundle["atr_scale_s2"].astype(float).reindex(idx).ffill().fillna(1.0) * s2_phase_mult
    s2_eq, s2_w = scale_sleeve_with_leg_cap(
        bundle["base_s2_equity"].reindex(idx).ffill().bfill().astype(float),
        bundle["base_s2_weight"].reindex(idx).fillna(0.0).astype(float),
        s2_scale,
        leg_cap=1.0,
    )

    combo_equity = (INIT_EQUITY + (core_pnl + s1_eq.diff().fillna(0.0) + s2_eq.diff().fillna(0.0)).cumsum()).astype(float)
    combo_exposure = (core_weight + s1_w + s2_w).clip(upper=3.0).astype(float)
    metrics = extended_metrics({"combo_equity": combo_equity, "combo_metrics": compute_metrics(combo_equity, combo_exposure)})
    return {
        "combo_equity": combo_equity,
        "combo_exposure": combo_exposure,
        "effective_core_weight": core_weight,
        "effective_s1_weight": s1_w,
        "effective_s2_weight": s2_w,
        "metrics": metrics,
        "path": path_bundle(combo_equity),
        "avg_total_exposure_pct": float(combo_exposure.mean() * 100.0),
        "peak_total_exposure_pct": float(combo_exposure.max() * 100.0),
    }


def delta_row(scenario: str, candidate: str, result: Dict, baseline: Dict) -> Dict:
    m = result["metrics"]
    b = baseline["metrics"]
    return {
        "scenario": scenario,
        "candidate": candidate,
        "return_pct": float(m["TotalReturn_pct"]),
        "sharpe": float(m["Sharpe"]),
        "calmar": float(m["Calmar"]),
        "maxdd_pct": float(m["MaxDD_pct"]),
        "worst3m_pct": float(result["path"]["worst_3m_cluster_return_pct"]),
        "worst6m_pct": float(result["path"]["worst_6m_cluster_return_pct"]),
        "recovery_days": float(result["path"]["recovery_days_from_maxdd"]),
        "avg_total_exposure_pct": float(result["avg_total_exposure_pct"]),
        "peak_total_exposure_pct": float(result["peak_total_exposure_pct"]),
        "d_return_pct": float(m["TotalReturn_pct"] - b["TotalReturn_pct"]),
        "d_sharpe": float(m["Sharpe"] - b["Sharpe"]),
        "d_calmar": float(m["Calmar"] - b["Calmar"]),
        "d_maxdd_improve_pct": float(abs(b["MaxDD_pct"]) - abs(m["MaxDD_pct"])),
        "d_worst3m_pct": float(result["path"]["worst_3m_cluster_return_pct"] - baseline["path"]["worst_3m_cluster_return_pct"]),
        "d_worst6m_pct": float(result["path"]["worst_6m_cluster_return_pct"] - baseline["path"]["worst_6m_cluster_return_pct"]),
    }


def evaluate_scenario(df_5m: pd.DataFrame, df_4h: pd.DataFrame, phase_df: pd.DataFrame, scenario: Dict) -> Dict:
    bundle = base_bundle(df_5m, df_4h, scenario)
    baseline = combine_budget(bundle, phase_df, None)
    rows = [delta_row(scenario["name"], "budget_baseline", baseline, baseline)]
    results = {"budget_baseline": baseline}
    for spec in CANDIDATES:
        result = combine_budget(bundle, phase_df, spec)
        results[spec["key"]] = result
        rows.append(delta_row(scenario["name"], spec["key"], result, baseline))
    return {"rows": rows, "results": results}


def slice_metrics(result: Dict, start: pd.Timestamp) -> Dict:
    eq = result["combo_equity"][result["combo_equity"].index >= start]
    ex = result["combo_exposure"][result["combo_exposure"].index >= start]
    if len(eq) < 50:
        return {}
    return extended_metrics({"combo_equity": eq, "combo_metrics": compute_metrics(eq, ex)})


def annual_rows(default_results: Dict[str, Dict], years: Iterable[int]) -> pd.DataFrame:
    rows: List[Dict] = []
    baseline = default_results["budget_baseline"]
    for year in years:
        start = pd.Timestamp(f"{year}-01-01", tz="UTC")
        b = slice_metrics(baseline, start)
        if not b:
            continue
        for spec in CANDIDATES:
            c = slice_metrics(default_results[spec["key"]], start)
            rows.append(
                {
                    "candidate": spec["key"],
                    "start_year": year,
                    "candidate_return_pct": float(c["TotalReturn_pct"]),
                    "baseline_return_pct": float(b["TotalReturn_pct"]),
                    "d_return_pct": float(c["TotalReturn_pct"] - b["TotalReturn_pct"]),
                    "d_sharpe": float(c["Sharpe"] - b["Sharpe"]),
                    "d_calmar": float(c["Calmar"] - b["Calmar"]),
                    "d_maxdd_improve_pct": float(abs(b["MaxDD_pct"]) - abs(c["MaxDD_pct"])),
                }
            )
    return pd.DataFrame(rows)


def oos_rows(default_results: Dict[str, Dict]) -> pd.DataFrame:
    rows: List[Dict] = []
    baseline = default_results["budget_baseline"]
    for label, start in [
        ("wf_2023_plus", pd.Timestamp("2023-01-01", tz="UTC")),
        ("wf_2025_plus", pd.Timestamp("2025-01-01", tz="UTC")),
    ]:
        b = slice_metrics(baseline, start)
        for spec in CANDIDATES:
            c = slice_metrics(default_results[spec["key"]], start)
            rows.append(
                {
                    "split": label,
                    "candidate": spec["key"],
                    "candidate_return_pct": float(c["TotalReturn_pct"]),
                    "baseline_return_pct": float(b["TotalReturn_pct"]),
                    "d_return_pct": float(c["TotalReturn_pct"] - b["TotalReturn_pct"]),
                    "d_sharpe": float(c["Sharpe"] - b["Sharpe"]),
                    "d_calmar": float(c["Calmar"] - b["Calmar"]),
                    "d_maxdd_improve_pct": float(abs(b["MaxDD_pct"]) - abs(c["MaxDD_pct"])),
                }
            )
    return pd.DataFrame(rows)


def phase_attribution(phase_df: pd.DataFrame, baseline: Dict) -> pd.DataFrame:
    idx = baseline["combo_equity"].index
    phase = phase_df.set_index("timestamp")["phase"].reindex(idx).ffill().bfill().astype(int)
    ret = baseline["combo_equity"].pct_change().fillna(0.0)
    rows = []
    for p in range(1, 7):
        mask = phase == p
        rows.append(
            {
                "phase": p,
                "bars": int(mask.sum()),
                "bar_ratio_pct": float(mask.mean() * 100.0),
                "baseline_return_sum_pct": float(ret.loc[mask].sum() * 100.0),
                "baseline_return_mean_bp": float(ret.loc[mask].mean() * 10000.0),
                "avg_exposure_pct": float(baseline["combo_exposure"].loc[mask].mean() * 100.0),
            }
        )
    return pd.DataFrame(rows)


def write_report(summary: pd.DataFrame, annual: pd.DataFrame, oos: pd.DataFrame, attribution: pd.DataFrame) -> None:
    order = ["budget_baseline"] + [c["key"] for c in CANDIDATES]
    lines = [
        "# PhaseClassifier BitLangLang Screen",
        "",
        "- Scope: independent research only.",
        "- Baseline: current mainline replay under single-leg `1.0x` / total `3.0x` cap.",
        "- Classifier: 4h six-stage lifecycle proxy.",
        "- Test: phases `1/2/4` allow full risk; phases `3/5/6` reduce or veto risk depending on candidate.",
        "",
        "## Scenario Readout",
        "",
        "| Scenario | Candidate | Return% | Sharpe | Calmar | MaxDD% | AvgExp% | PeakExp% | dReturn | dSharpe | dCalmar | dMaxDD Improve |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scenario in ["default", "stress", "harsh_friction"]:
        sub = summary[summary["scenario"] == scenario].copy()
        sub["rank"] = sub["candidate"].apply(lambda x: order.index(x))
        for _, row in sub.sort_values("rank").iterrows():
            lines.append(
                f"| {scenario} | {row['candidate']} | {row['return_pct']:.2f} | {row['sharpe']:.3f} | "
                f"{row['calmar']:.3f} | {row['maxdd_pct']:.2f} | {row['avg_total_exposure_pct']:.2f} | "
                f"{row['peak_total_exposure_pct']:.2f} | {row['d_return_pct']:+.2f}pp | {row['d_sharpe']:+.3f} | "
                f"{row['d_calmar']:+.3f} | {row['d_maxdd_improve_pct']:+.2f}pp |"
            )
    lines.extend(["", "## Baseline Phase Attribution", "", "| Phase | Bars% | Return Sum% | Mean bp/bar | AvgExp% |", "| --- | ---: | ---: | ---: | ---: |"])
    for _, row in attribution.iterrows():
        lines.append(
            f"| {int(row['phase'])} | {row['bar_ratio_pct']:.2f} | {row['baseline_return_sum_pct']:.2f} | "
            f"{row['baseline_return_mean_bp']:.3f} | {row['avg_exposure_pct']:.2f} |"
        )
    lines.extend(["", "## Annual Starts", "", "| Candidate | Return Wins | Calmar Wins | MaxDD Non-Worse |", "| --- | ---: | ---: | ---: |"])
    for spec in CANDIDATES:
        sub = annual[annual["candidate"] == spec["key"]]
        lines.append(
            f"| {spec['key']} | {(sub['d_return_pct'] > 0).sum()}/{len(sub)} | "
            f"{(sub['d_calmar'] > 0).sum()}/{len(sub)} | {(sub['d_maxdd_improve_pct'] >= 0).sum()}/{len(sub)} |"
        )
    lines.extend(["", "## Freeze-Date OOS", "", "| Split | Candidate | dReturn | dSharpe | dCalmar | dMaxDD Improve |", "| --- | --- | ---: | ---: | ---: | ---: |"])
    for _, row in oos.iterrows():
        lines.append(
            f"| {row['split']} | {row['candidate']} | {row['d_return_pct']:+.2f}pp | {row['d_sharpe']:+.3f} | "
            f"{row['d_calmar']:+.3f} | {row['d_maxdd_improve_pct']:+.2f}pp |"
        )
    lines.extend(
        [
            "",
            "## Readout",
            "",
            "- This first-pass classifier is useful only if it improves default/stress/harsh without relying on extra exposure.",
            "- A strong warning sign is if phases 3/5/6 contain too much positive baseline return; in that case the classifier is vetoing trend continuation, not avoiding danger.",
        ]
    )
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    df_5m, df_4h = load_canonical_market_data()
    df_5m = ensure_datetime(df_5m)
    df_4h = ensure_datetime(df_4h)
    phase_df = build_phase_classifier(df_4h)

    all_rows: List[Dict] = []
    scenario_results: Dict[str, Dict[str, Dict]] = {}
    for scenario in SCENARIOS:
        evaluated = evaluate_scenario(df_5m, df_4h, phase_df, scenario)
        scenario_results[scenario["name"]] = evaluated["results"]
        all_rows.extend(evaluated["rows"])

    summary = pd.DataFrame(all_rows)
    annual = annual_rows(scenario_results["default"], range(2020, 2027))
    oos = oos_rows(scenario_results["default"])
    attribution = phase_attribution(phase_df, scenario_results["default"]["budget_baseline"])

    summary.to_csv(SUMMARY_CSV, index=False)
    annual.to_csv(ANNUAL_CSV, index=False)
    oos.to_csv(OOS_CSV, index=False)
    attribution.to_csv(ATTRIBUTION_CSV, index=False)
    OUT_JSON.write_text(
        json.dumps(
            {
                "candidates": CANDIDATES,
                "summary": summary.to_dict("records"),
                "annual": annual.to_dict("records"),
                "oos": oos.to_dict("records"),
                "attribution": attribution.to_dict("records"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_report(summary, annual, oos, attribution)
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
