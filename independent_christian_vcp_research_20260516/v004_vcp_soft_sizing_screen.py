#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VCP soft-sizing screen for S1 instead of hard pass/fail filtering."""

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
from v001_christian_vcp_s1_filter_screen import (
    ADOPTED_WEIGHT_SPEC,
    build_christian_vcp_features,
    build_candidate_s1,
    combine_with_candidate_s1,
    metric_row,
)
from v85_research_suite_v2 import ensure_datetime
from v90_asset_management_system_aligned import compute_metrics
from v90_addon_grading_study import constant_weight_plan, simulate_sleeve
from v91_exposure_engine_e1_constant_mapping import extended_metrics
from v123_formal_launch_and_layer2_weight_audit import SCENARIOS, base_bundle, simulate_weight_combo


OUT_MD = HERE / "VCP_SOFT_SIZING_SCREEN.md"
OUT_CSV = HERE / "vcp_soft_sizing_summary.csv"
ANNUAL_CSV = HERE / "vcp_soft_sizing_annual_starts.csv"
OUT_JSON = HERE / "vcp_soft_sizing_screen.json"


CANDIDATES: List[Dict] = [
    {
        "key": "vcp_floor_085",
        "description": "VCP shape pass keeps 1.00x S1; non-pass is reduced to 0.85x.",
        "mask": "shape",
        "pass_weight": 1.00,
        "fail_weight": 0.85,
        "bonus_weight": None,
    },
    {
        "key": "vcp_floor_075",
        "description": "VCP shape pass keeps 1.00x S1; non-pass is reduced to 0.75x.",
        "mask": "shape",
        "pass_weight": 1.00,
        "fail_weight": 0.75,
        "bonus_weight": None,
    },
    {
        "key": "vcp_floor_050",
        "description": "VCP shape pass keeps 1.00x S1; non-pass is reduced to 0.50x.",
        "mask": "shape",
        "pass_weight": 1.00,
        "fail_weight": 0.50,
        "bonus_weight": None,
    },
    {
        "key": "vcp_tilt_110_085",
        "description": "VCP shape pass gets 1.10x S1; non-pass is reduced to 0.85x.",
        "mask": "shape",
        "pass_weight": 1.10,
        "fail_weight": 0.85,
        "bonus_weight": None,
    },
    {
        "key": "vcp_tilt_110_075",
        "description": "VCP shape pass gets 1.10x S1; non-pass is reduced to 0.75x.",
        "mask": "shape",
        "pass_weight": 1.10,
        "fail_weight": 0.75,
        "bonus_weight": None,
    },
    {
        "key": "vcp_vol_floor_085",
        "description": "VCP price contraction plus volume dry-up keeps 1.00x S1; non-pass is reduced to 0.85x.",
        "mask": "shape_vol",
        "pass_weight": 1.00,
        "fail_weight": 0.85,
        "bonus_weight": None,
    },
    {
        "key": "vcp_vol_tilt_110_085",
        "description": "VCP price contraction plus volume dry-up gets 1.10x S1; non-pass is reduced to 0.85x.",
        "mask": "shape_vol",
        "pass_weight": 1.10,
        "fail_weight": 0.85,
        "bonus_weight": None,
    },
]


def candidate_mask(entries: pd.DataFrame, spec: Dict) -> pd.Series:
    shape = entries["vcp_range_order"].fillna(False).astype(bool)
    if spec.get("mask", "shape") == "shape":
        return shape
    if spec.get("mask") == "shape_vol":
        return shape & entries["vol_dryup"].fillna(False).astype(bool)
    raise ValueError(f"unsupported mask: {spec.get('mask')}")


def build_soft_s1(entries: pd.DataFrame, df_4h: pd.DataFrame, commission_pct: float, spec: Dict) -> Dict:
    mask = candidate_mask(entries, spec)
    plan = constant_weight_plan(entries.copy(), 1.0)
    plan["addon_weight"] = np.where(mask.to_numpy(), float(spec["pass_weight"]), float(spec["fail_weight"]))
    sleeve = simulate_sleeve(df_4h, plan, commission_pct)
    return {
        "plan": plan,
        "sleeve_equity": sleeve["equity"].astype(float),
        "sleeve_weight": sleeve["weight"].astype(float),
        "sleeve": sleeve,
        "vcp_pass_count": int(mask.sum()),
        "vcp_fail_count": int((~mask).sum()),
    }


def evaluate_scenario(df_5m: pd.DataFrame, df_4h: pd.DataFrame, scenario: Dict, features: pd.DataFrame) -> Dict:
    bundle = base_bundle(df_5m, df_4h, scenario)
    baseline = simulate_weight_combo(bundle, ADOPTED_WEIGHT_SPEC)
    entries = bundle["s1_gate_entries"].copy()
    entries = entries.loc[entries["s1_gate_pass"].fillna(False).astype(bool)].copy()
    entries = entries.merge(features, on="signal_bar", how="left")
    base_pass_count = int(len(entries))
    rows = [
        metric_row(scenario["name"], "baseline_mainline", baseline, baseline, base_pass_count, base_pass_count)
    ]
    results = {"baseline_mainline": baseline}
    commission_pct = float(scenario.get("formal_overrides", {}).get("commission_pct", 0.06))
    for spec in CANDIDATES:
        soft = build_soft_s1(entries, df_4h, commission_pct, spec)
        result = combine_with_candidate_s1(bundle, soft)
        result["vcp_pass_count"] = soft["vcp_pass_count"]
        result["vcp_fail_count"] = soft["vcp_fail_count"]
        results[spec["key"]] = result
        row = metric_row(scenario["name"], spec["key"], result, baseline, base_pass_count, base_pass_count)
        row["vcp_pass_count"] = soft["vcp_pass_count"]
        row["vcp_fail_count"] = soft["vcp_fail_count"]
        row["pass_weight"] = float(spec["pass_weight"])
        row["fail_weight"] = float(spec["fail_weight"])
        rows.append(row)
    return {"rows": rows, "results": results}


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
        for spec in CANDIDATES:
            c = default_results[spec["key"]]
            c_eq = c["combo_equity"][c["combo_equity"].index >= start]
            c_ex = c["combo_exposure"][c["combo_exposure"].index >= start]
            if len(c_eq) < 50:
                continue
            c_metrics = extended_metrics({"combo_equity": c_eq, "combo_metrics": compute_metrics(c_eq, c_ex)})
            rows.append(
                {
                    "candidate": spec["key"],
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


def verdict(summary: pd.DataFrame, annual: pd.DataFrame) -> str:
    best_key = None
    best_score = -1e9
    for spec in CANDIDATES:
        key = spec["key"]
        default = summary[(summary["scenario"] == "default") & (summary["candidate"] == key)].iloc[0]
        stress = summary[(summary["scenario"] == "stress") & (summary["candidate"] == key)].iloc[0]
        harsh = summary[(summary["scenario"] == "harsh_friction") & (summary["candidate"] == key)].iloc[0]
        ann = annual[annual["candidate"] == key]
        ann_calmar_wins = int((ann["d_calmar"] > 0).sum()) if not ann.empty else 0
        score = (
            float(default["d_calmar"])
            + 0.5 * float(stress["d_calmar"])
            + 0.5 * float(harsh["d_calmar"])
            + 0.03 * ann_calmar_wins
        )
        if score > best_score:
            best_score = score
            best_key = key
    assert best_key is not None
    d = summary[(summary["scenario"] == "default") & (summary["candidate"] == best_key)].iloc[0]
    s = summary[(summary["scenario"] == "stress") & (summary["candidate"] == best_key)].iloc[0]
    h = summary[(summary["scenario"] == "harsh_friction") & (summary["candidate"] == best_key)].iloc[0]
    ann = annual[annual["candidate"] == best_key]
    if (
        d["d_calmar"] > 0
        and s["d_calmar"] > 0
        and h["d_calmar"] > 0
        and (ann["d_calmar"] > 0).sum() >= max(1, len(ann) - 1)
    ):
        return f"PROMOTION_AUDIT_CANDIDATE:{best_key}"
    if d["d_calmar"] > 0 or d["d_maxdd_improve_pct"] > 0:
        return f"KEEP_RESEARCHING:{best_key}"
    return f"NO_PROMOTION:{best_key}"


def write_report(summary: pd.DataFrame, annual: pd.DataFrame, label: str) -> None:
    lines = [
        "# VCP Soft Sizing Screen",
        "",
        "- Scope: independent research only.",
        "- Baseline: current adopted mainline replay.",
        "- Change tested: use VCP range-order shape as a soft S1 sizing modifier, not a hard filter.",
        f"- Verdict: `{label}`.",
        "",
    ]
    for scenario in ["default", "stress", "harsh_friction"]:
        lines.extend(
            [
                f"## {scenario}",
                "",
                "| Candidate | Pass/Fail Weight | Return% | Sharpe | Calmar | MaxDD% | dReturn | dSharpe | dCalmar | dMaxDD Improve |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        sub = summary[summary["scenario"] == scenario].copy()
        order = ["baseline_mainline"] + [s["key"] for s in CANDIDATES]
        sub["rank"] = sub["candidate"].apply(lambda x: order.index(x))
        for _, row in sub.sort_values("rank").iterrows():
            if row["candidate"] == "baseline_mainline":
                weight_label = "1.00 / 1.00"
            else:
                weight_label = f"{row['pass_weight']:.2f} / {row['fail_weight']:.2f}"
            lines.append(
                f"| {row['candidate']} | {weight_label} | {row['return_pct']:.2f} | {row['sharpe']:.3f} | {row['calmar']:.3f} | {row['maxdd_pct']:.2f} | "
                f"{row['d_return_pct']:+.2f}pp | {row['d_sharpe']:+.3f} | {row['d_calmar']:+.3f} | {row['d_maxdd_improve_pct']:+.2f}pp |"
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
        for spec in CANDIDATES:
            ann = annual[annual["candidate"] == spec["key"]]
            lines.append(
                f"| {spec['key']} | {len(ann)} | {(ann['d_return_pct'] > 0).sum()}/{len(ann)} | {(ann['d_sharpe'] > 0).sum()}/{len(ann)} | "
                f"{(ann['d_calmar'] > 0).sum()}/{len(ann)} | {(ann['d_maxdd_improve_pct'] > 0).sum()}/{len(ann)} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Readout",
            "",
            "- This tests whether VCP has value as a sizing tilt after the promoted VP gate.",
            "- A viable result must improve default, stress, and harsh-friction path metrics, not just remove a few weak events.",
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
    if default_results is None:
        raise RuntimeError("default scenario did not run")
    summary = pd.DataFrame(all_rows)
    annual = annual_start_rows(default_results, range(2020, 2027))
    label = verdict(summary, annual)
    summary.to_csv(OUT_CSV, index=False)
    annual.to_csv(ANNUAL_CSV, index=False)
    OUT_JSON.write_text(
        json.dumps(
            {"verdict": label, "candidates": CANDIDATES, "summary": summary.to_dict("records"), "annual": annual.to_dict("records")},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_report(summary, annual, label)
    print(f"wrote {OUT_MD}")
    print(f"verdict={label}")


if __name__ == "__main__":
    main()
