#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""First-pass Christian / VCP filter screen on top of the promoted S1 VP gate."""

from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Some historical audit modules import Plotly at module import time even when
# this screen only needs their constants and portfolio helpers.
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
from v90_addon_grading_study import INIT_EQUITY, constant_weight_plan, simulate_sleeve
from v90_asset_management_system_aligned import compute_metrics
from v91_exposure_engine_e1_constant_mapping import extended_metrics
from v123_formal_launch_and_layer2_weight_audit import (
    BASELINE_ID,
    SCENARIOS,
    _scale_sleeve_equity,
    base_bundle,
    path_bundle,
    simulate_weight_combo,
)


OUT_DIR = Path(__file__).resolve().parent
OUT_MD = OUT_DIR / "CHRISTIAN_VCP_S1_FILTER_SCREEN.md"
OUT_JSON = OUT_DIR / "christian_vcp_s1_filter_screen.json"
OUT_CSV = OUT_DIR / "christian_vcp_s1_filter_summary.csv"
ANNUAL_CSV = OUT_DIR / "christian_vcp_s1_filter_annual_starts.csv"


@dataclass(frozen=True)
class FilterSpec:
    key: str
    description: str
    min_runup_90d: float
    min_runup_30d: float
    max_contraction_ratio: float
    require_higher_lows: bool
    require_ema_realign: bool
    require_ema_stack: bool
    require_vol_dryup: bool
    vcp_range_order: bool


FILTERS: List[FilterSpec] = [
    FilterSpec(
        key="christian_loose",
        description="Prior advance plus mild contraction and higher lows.",
        min_runup_90d=0.20,
        min_runup_30d=0.08,
        max_contraction_ratio=1.00,
        require_higher_lows=True,
        require_ema_realign=False,
        require_ema_stack=False,
        require_vol_dryup=False,
        vcp_range_order=False,
    ),
    FilterSpec(
        key="christian_core",
        description="Stronger prior advance, cleaner contraction, higher lows, and EMA realignment.",
        min_runup_90d=0.30,
        min_runup_30d=0.12,
        max_contraction_ratio=0.85,
        require_higher_lows=True,
        require_ema_realign=True,
        require_ema_stack=False,
        require_vol_dryup=False,
        vcp_range_order=False,
    ),
    FilterSpec(
        key="vcp_core",
        description="Prior advance plus VCP-style progressively narrower 120/60/20-bar ranges.",
        min_runup_90d=0.25,
        min_runup_30d=0.08,
        max_contraction_ratio=0.90,
        require_higher_lows=False,
        require_ema_realign=False,
        require_ema_stack=False,
        require_vol_dryup=True,
        vcp_range_order=True,
    ),
    FilterSpec(
        key="hybrid_mid",
        description="Christian/VCP hybrid with contraction, higher lows, EMA realignment, and pre-breakout volume dry-up.",
        min_runup_90d=0.25,
        min_runup_30d=0.10,
        max_contraction_ratio=0.90,
        require_higher_lows=True,
        require_ema_realign=True,
        require_ema_stack=False,
        require_vol_dryup=True,
        vcp_range_order=False,
    ),
    FilterSpec(
        key="hybrid_strict",
        description="Strict hybrid requiring VCP range order and EMA10/20/50 bullish stack.",
        min_runup_90d=0.30,
        min_runup_30d=0.12,
        max_contraction_ratio=0.85,
        require_higher_lows=True,
        require_ema_realign=True,
        require_ema_stack=True,
        require_vol_dryup=True,
        vcp_range_order=True,
    ),
]


ADOPTED_WEIGHT_SPEC = {
    "id": BASELINE_ID,
    "core_weight": 1.00,
    "sleeve1_weight": 1.00,
    "sleeve2_weight": 1.00,
    "atr_vol_target_s1": True,
    "atr_vol_target_s2": True,
}


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def build_christian_vcp_features(df_4h: pd.DataFrame) -> pd.DataFrame:
    d4 = ensure_datetime(df_4h).set_index("timestamp").sort_index()
    close = d4["close"].astype(float)
    high = d4["high"].astype(float)
    low = d4["low"].astype(float)
    volume = d4["volume"].astype(float)

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()

    # 4h crypto bars: 30d ~= 180 bars, 90d ~= 540 bars.
    runup_30d = close.shift(1) / low.shift(1).rolling(180).min() - 1.0
    runup_90d = close.shift(1) / low.shift(1).rolling(540).min() - 1.0

    recent_range_atr = ((high - low) / atr14.replace(0.0, np.nan)).shift(1).rolling(20).mean()
    prior_range_atr = ((high - low) / atr14.replace(0.0, np.nan)).shift(21).rolling(60).mean()
    contraction_ratio = recent_range_atr / prior_range_atr.replace(0.0, np.nan)

    range20_pct = (high.shift(1).rolling(20).max() / low.shift(1).rolling(20).min()) - 1.0
    range60_pct = (high.shift(1).rolling(60).max() / low.shift(1).rolling(60).min()) - 1.0
    range120_pct = (high.shift(1).rolling(120).max() / low.shift(1).rolling(120).min()) - 1.0
    vcp_range_order = (range20_pct < range60_pct * 0.82) & (range60_pct < range120_pct * 0.92)

    low_recent = low.shift(1).rolling(12).min()
    low_prior = low.shift(13).rolling(18).min()
    higher_lows = low_recent > low_prior

    ema10 = _ema(close, 10)
    ema20 = _ema(close, 20)
    ema50 = _ema(close, 50)
    ema_spread = (ema10 - ema50) / atr14.replace(0.0, np.nan)
    ema_realign = (ema10 > ema20) & (ema20 >= ema50 * 0.995) & (ema_spread > ema_spread.shift(8))
    ema_stack = (ema10 > ema20) & (ema20 > ema50)

    vol_recent = volume.shift(1).rolling(20).mean()
    vol_prior = volume.shift(21).rolling(60).mean()
    vol_dryup = vol_recent < vol_prior * 0.90

    out = pd.DataFrame(
        {
            "signal_bar": d4.index,
            "runup_30d": runup_30d,
            "runup_90d": runup_90d,
            "recent_range_atr": recent_range_atr,
            "prior_range_atr": prior_range_atr,
            "contraction_ratio": contraction_ratio,
            "range20_pct": range20_pct,
            "range60_pct": range60_pct,
            "range120_pct": range120_pct,
            "higher_lows": higher_lows.fillna(False),
            "ema_realign": ema_realign.fillna(False),
            "ema_stack": ema_stack.fillna(False),
            "vol_dryup": vol_dryup.fillna(False),
            "vcp_range_order": vcp_range_order.fillna(False),
        }
    )
    return out.reset_index(drop=True)


def apply_filter(entries: pd.DataFrame, spec: FilterSpec) -> pd.Series:
    mask = (
        entries["s1_gate_pass"].fillna(False).astype(bool)
        & (entries["runup_90d"] >= spec.min_runup_90d)
        & (entries["runup_30d"] >= spec.min_runup_30d)
        & (entries["contraction_ratio"] <= spec.max_contraction_ratio)
    )
    if spec.require_higher_lows:
        mask &= entries["higher_lows"].fillna(False).astype(bool)
    if spec.require_ema_realign:
        mask &= entries["ema_realign"].fillna(False).astype(bool)
    if spec.require_ema_stack:
        mask &= entries["ema_stack"].fillna(False).astype(bool)
    if spec.require_vol_dryup:
        mask &= entries["vol_dryup"].fillna(False).astype(bool)
    if spec.vcp_range_order:
        mask &= entries["vcp_range_order"].fillna(False).astype(bool)
    return mask.fillna(False)


def build_candidate_s1(entries: pd.DataFrame, df_4h: pd.DataFrame, commission_pct: float, pass_mask: pd.Series) -> Dict:
    plan = constant_weight_plan(entries.copy(), 1.0)
    plan["addon_weight"] = np.where(pass_mask.to_numpy(), 1.0, 0.0)
    sleeve = simulate_sleeve(df_4h, plan, commission_pct)
    return {
        "plan": plan,
        "sleeve_equity": sleeve["equity"].astype(float),
        "sleeve_weight": sleeve["weight"].astype(float),
        "sleeve": sleeve,
    }


def combine_with_candidate_s1(bundle: Dict, candidate_s1: Dict) -> Dict:
    core_pnl = bundle["base_core_pnl"].astype(float)
    s1_equity, s1_weight = _scale_sleeve_equity(
        candidate_s1["sleeve_equity"].reindex(bundle["index"]).ffill().bfill().astype(float),
        candidate_s1["sleeve_weight"].reindex(bundle["index"]).fillna(0.0).astype(float),
        bundle["atr_scale_s1"].astype(float),
    )
    s2_equity, s2_weight = _scale_sleeve_equity(
        bundle["base_s2_equity"].reindex(bundle["index"]).ffill().bfill().astype(float),
        bundle["base_s2_weight"].reindex(bundle["index"]).fillna(0.0).astype(float),
        bundle["atr_scale_s2"].astype(float),
    )
    combo_equity = (INIT_EQUITY + (core_pnl + s1_equity.diff().fillna(0.0) + s2_equity.diff().fillna(0.0)).cumsum()).astype(float)
    combo_exposure = (bundle["base_core_exposure"].astype(float) + s1_weight + s2_weight).astype(float)
    metrics = extended_metrics({"combo_equity": combo_equity, "combo_metrics": compute_metrics(combo_equity, combo_exposure)})
    return {
        "combo_equity": combo_equity,
        "combo_exposure": combo_exposure,
        "effective_s1_weight": s1_weight,
        "metrics": metrics,
        "path": path_bundle(combo_equity),
        "avg_total_exposure_pct": float(combo_exposure.mean() * 100.0),
        "peak_total_exposure_pct": float(combo_exposure.max() * 100.0),
        "s1_active_ratio_pct": float((s1_weight > 1e-9).mean() * 100.0),
    }


def metric_row(scenario: str, candidate: str, result: Dict, baseline: Dict, pass_count: int, base_pass_count: int) -> Dict:
    m = result["metrics"]
    b = baseline["metrics"]
    if "s1_active_ratio_pct" in result:
        s1_active_ratio_pct = float(result["s1_active_ratio_pct"])
    elif "effective_s1_weight" in result:
        s1_active_ratio_pct = float((result["effective_s1_weight"] > 1e-9).mean() * 100.0)
    else:
        s1_active_ratio_pct = 0.0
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
        "s1_active_ratio_pct": s1_active_ratio_pct,
        "s1_pass_count": int(pass_count),
        "s1_base_pass_count": int(base_pass_count),
        "s1_filtered_pct": float((1.0 - pass_count / max(base_pass_count, 1)) * 100.0),
        "d_return_pct": float(m["TotalReturn_pct"] - b["TotalReturn_pct"]),
        "d_sharpe": float(m["Sharpe"] - b["Sharpe"]),
        "d_calmar": float(m["Calmar"] - b["Calmar"]),
        "d_maxdd_improve_pct": float(abs(b["MaxDD_pct"]) - abs(m["MaxDD_pct"])),
        "d_worst3m_pct": float(result["path"]["worst_3m_cluster_return_pct"] - baseline["path"]["worst_3m_cluster_return_pct"]),
        "d_worst6m_pct": float(result["path"]["worst_6m_cluster_return_pct"] - baseline["path"]["worst_6m_cluster_return_pct"]),
        "d_recovery_days": float(result["path"]["recovery_days_from_maxdd"] - baseline["path"]["recovery_days_from_maxdd"]),
    }


def evaluate_scenario(df_5m: pd.DataFrame, df_4h: pd.DataFrame, scenario: Dict, features: pd.DataFrame) -> Dict:
    bundle = base_bundle(df_5m, df_4h, scenario)
    baseline = simulate_weight_combo(bundle, ADOPTED_WEIGHT_SPEC)
    entries = bundle["s1_gate_entries"].copy()
    if entries.empty:
        raise RuntimeError(f"no S1 gate entries for scenario {scenario['name']}")
    entries = entries.merge(features, on="signal_bar", how="left")
    base_pass = entries["s1_gate_pass"].fillna(False).astype(bool)
    rows: List[Dict] = [
        metric_row(scenario["name"], "baseline_mainline", baseline, baseline, int(base_pass.sum()), int(base_pass.sum()))
    ]
    results = {"baseline_mainline": baseline}
    for spec in FILTERS:
        pass_mask = apply_filter(entries, spec)
        commission_pct = float(scenario.get("formal_overrides", {}).get("commission_pct", 0.06))
        candidate_s1 = build_candidate_s1(entries, df_4h, commission_pct, pass_mask)
        result = combine_with_candidate_s1(bundle, candidate_s1)
        results[spec.key] = result
        rows.append(metric_row(scenario["name"], spec.key, result, baseline, int(pass_mask.sum()), int(base_pass.sum())))
    return {
        "rows": rows,
        "results": results,
        "entries": entries,
    }


def annual_start_rows(default_results: Dict[str, Dict], years: Iterable[int]) -> pd.DataFrame:
    rows: List[Dict] = []
    baseline = default_results["baseline_mainline"]
    for year in years:
        start = pd.Timestamp(f"{year}-01-01", tz="UTC")
        b_eq = baseline["combo_equity"][baseline["combo_equity"].index >= start]
        b_ex = baseline["combo_exposure"][baseline["combo_exposure"].index >= start]
        if len(b_eq) < 50:
            continue
        b_metrics = extended_metrics({"combo_equity": b_eq, "combo_metrics": compute_metrics(b_eq, b_ex)})
        for spec in FILTERS:
            c = default_results[spec.key]
            c_eq = c["combo_equity"][c["combo_equity"].index >= start]
            c_ex = c["combo_exposure"][c["combo_exposure"].index >= start]
            if len(c_eq) < 50:
                continue
            c_metrics = extended_metrics({"combo_equity": c_eq, "combo_metrics": compute_metrics(c_eq, c_ex)})
            rows.append(
                {
                    "candidate": spec.key,
                    "start_year": year,
                    "d_return_pct": float(c_metrics["TotalReturn_pct"] - b_metrics["TotalReturn_pct"]),
                    "d_sharpe": float(c_metrics["Sharpe"] - b_metrics["Sharpe"]),
                    "d_calmar": float(c_metrics["Calmar"] - b_metrics["Calmar"]),
                    "d_maxdd_improve_pct": float(abs(b_metrics["MaxDD_pct"]) - abs(c_metrics["MaxDD_pct"])),
                    "candidate_return_pct": float(c_metrics["TotalReturn_pct"]),
                    "baseline_return_pct": float(b_metrics["TotalReturn_pct"]),
                }
            )
    return pd.DataFrame(rows)


def candidate_verdict(summary: pd.DataFrame, annual: pd.DataFrame) -> str:
    candidates = [f.key for f in FILTERS]
    scored = []
    for key in candidates:
        sub = summary[summary["candidate"] == key]
        default = sub[sub["scenario"] == "default"].iloc[0]
        stress = sub[sub["scenario"] == "stress"].iloc[0]
        harsh = sub[sub["scenario"] == "harsh_friction"].iloc[0]
        ann = annual[annual["candidate"] == key]
        annual_calmar_wins = int((ann["d_calmar"] > 0).sum()) if not ann.empty else 0
        scored.append(
            {
                "key": key,
                "score": (
                    float(default["d_calmar"])
                    + 0.5 * float(stress["d_calmar"])
                    + 0.5 * float(harsh["d_calmar"])
                    + 0.05 * annual_calmar_wins
                ),
                "default": default,
                "stress": stress,
                "harsh": harsh,
                "annual_calmar_wins": annual_calmar_wins,
                "annual_n": int(len(ann)),
            }
        )
    best = max(scored, key=lambda x: x["score"])
    if (
        best["default"]["d_calmar"] > 0
        and best["stress"]["d_calmar"] > 0
        and best["harsh"]["d_calmar"] > 0
        and best["annual_calmar_wins"] >= max(1, best["annual_n"] - 1)
        and best["default"]["s1_pass_count"] >= 10
    ):
        return f"PROMOTION_AUDIT_CANDIDATE:{best['key']}"
    if best["default"]["d_calmar"] > 0 and best["default"]["d_maxdd_improve_pct"] > 0:
        return f"KEEP_RESEARCHING:{best['key']}"
    return f"NO_PROMOTION:{best['key']}"


def write_report(summary: pd.DataFrame, annual: pd.DataFrame, verdict: str) -> None:
    lines = [
        "# Christian / VCP S1 Filter Screen",
        "",
        "- Scope: independent first-pass research only.",
        "- Baseline: current adopted mainline replay with `S1_VP_LB60_EA050_VR120`.",
        "- Change tested: add Christian / Minervini VCP style filters after the promoted S1 VP gate.",
        f"- Verdict: `{verdict}`.",
        "",
    ]
    for scenario in ["default", "stress", "harsh_friction"]:
        lines.extend(
            [
                f"## {scenario}",
                "",
                "| Candidate | Return% | Sharpe | Calmar | MaxDD% | dReturn | dSharpe | dCalmar | dMaxDD Improve | S1 Pass | Filtered% |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        sub = summary[summary["scenario"] == scenario].copy()
        order = ["baseline_mainline"] + [f.key for f in FILTERS]
        sub["rank"] = sub["candidate"].apply(lambda x: order.index(x))
        for _, row in sub.sort_values("rank").iterrows():
            lines.append(
                f"| {row['candidate']} | {row['return_pct']:.2f} | {row['sharpe']:.3f} | {row['calmar']:.3f} | {row['maxdd_pct']:.2f} | "
                f"{row['d_return_pct']:+.2f}pp | {row['d_sharpe']:+.3f} | {row['d_calmar']:+.3f} | {row['d_maxdd_improve_pct']:+.2f}pp | "
                f"{int(row['s1_pass_count'])}/{int(row['s1_base_pass_count'])} | {row['s1_filtered_pct']:.1f}% |"
            )
        lines.append("")
    if not annual.empty:
        lines.extend(
            [
                "## Annual Start Checks",
                "",
                "| Candidate | Starts | Return Wins | Sharpe Wins | Calmar Wins | MaxDD Wins |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for key in [f.key for f in FILTERS]:
            ann = annual[annual["candidate"] == key]
            if ann.empty:
                continue
            lines.append(
                f"| {key} | {len(ann)} | {(ann['d_return_pct'] > 0).sum()}/{len(ann)} | {(ann['d_sharpe'] > 0).sum()}/{len(ann)} | "
                f"{(ann['d_calmar'] > 0).sum()}/{len(ann)} | {(ann['d_maxdd_improve_pct'] > 0).sum()}/{len(ann)} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Readout",
            "",
            "- This screen is intentionally conservative: it tests Christian/VCP as an incremental S1 filter, not a new sleeve.",
            "- A useful candidate must improve path quality without simply under-deploying S1.",
            "- If the best candidate only improves drawdown by removing too many S1 entries while return collapses, it should stay rejected.",
        ]
    )
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    df_5m, df_4h = load_canonical_market_data()
    df_5m = ensure_datetime(df_5m)
    df_4h = ensure_datetime(df_4h)
    features = build_christian_vcp_features(df_4h)

    all_rows: List[Dict] = []
    default_results: Dict[str, Dict] | None = None
    for scenario in SCENARIOS:
        evaluated = evaluate_scenario(df_5m, df_4h, scenario, features)
        all_rows.extend(evaluated["rows"])
        if scenario["name"] == "default":
            default_results = evaluated["results"]

    summary = pd.DataFrame(all_rows)
    if default_results is None:
        raise RuntimeError("default scenario did not run")
    annual = annual_start_rows(default_results, range(2020, 2027))
    verdict = candidate_verdict(summary, annual)

    summary.to_csv(OUT_CSV, index=False)
    annual.to_csv(ANNUAL_CSV, index=False)
    OUT_JSON.write_text(
        json.dumps(
            {
                "verdict": verdict,
                "filters": [spec.__dict__ for spec in FILTERS],
                "summary": summary.to_dict("records"),
                "annual": annual.to_dict("records"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_report(summary, annual, verdict)
    print(f"wrote {OUT_MD}")
    print(f"verdict={verdict}")


if __name__ == "__main__":
    main()
