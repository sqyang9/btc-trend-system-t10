#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 1/4 S1 1.5x with S2 residual capacity screen.

Tests the user's proposed risk-bucket idea:
- Core remains capped at 1.0x.
- S1 and S2 share a 2.0x add-on bucket.
- In Phase 1/4, S1 can expand to 1.5x.
- S2 then gets only the remaining bucket capacity, e.g. if S1 is 1.5x,
  S2 can be at most 0.5x.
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
VCP_DIR = ROOT / "independent_christian_vcp_research_20260516"
for path in [ROOT, HERE, VCP_DIR]:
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
from v001_christian_vcp_s1_filter_screen import build_christian_vcp_features
from v004_vcp_soft_sizing_screen import candidate_mask
from v001_phase_classifier_screen import build_phase_classifier, phase_multiplier
from v85_research_suite_v2 import ensure_datetime
from v90_addon_grading_study import INIT_EQUITY, constant_weight_plan, simulate_sleeve
from v90_asset_management_system_aligned import compute_metrics
from v91_exposure_engine_e1_constant_mapping import extended_metrics
from v123_formal_launch_and_layer2_weight_audit import SCENARIOS, base_bundle, path_bundle


OUT_MD = HERE / "PHASE14_S1_150_S2_RESIDUAL_SCREEN.md"
OUT_JSON = HERE / "phase14_s1_150_s2_residual_screen.json"
SUMMARY_CSV = HERE / "phase14_s1_150_s2_residual_summary.csv"
OOS_CSV = HERE / "phase14_s1_150_s2_residual_oos.csv"


def base_map(v: float = 1.0) -> Dict[int, float]:
    return {1: v, 2: v, 3: v, 4: v, 5: v, 6: v}


def with_updates(**kwargs: float) -> Dict[int, float]:
    out = base_map(1.0)
    for key, value in kwargs.items():
        out[int(key.replace("p", ""))] = float(value)
    return out


CANDIDATES: List[Dict] = [
    {
        "key": "phase14_s1_150_s2_residual",
        "s1_phase": with_updates(p1=1.50, p4=1.50),
        "use_vcp_phase6_reducer": False,
        "s1_leg_cap": 1.50,
        "addon_bucket_cap": 2.0,
    },
    {
        "key": "phase14_s1_150_s2_residual_with_vcp_phase6",
        "s1_phase": with_updates(p1=1.50, p4=1.50),
        "use_vcp_phase6_reducer": True,
        "s1_leg_cap": 1.50,
        "addon_bucket_cap": 2.0,
    },
    {
        "key": "phase14_s1_125_s2_residual_with_vcp_phase6",
        "s1_phase": with_updates(p1=1.25, p4=1.25),
        "use_vcp_phase6_reducer": True,
        "s1_leg_cap": 1.25,
        "addon_bucket_cap": 2.0,
    },
    {
        "key": "phase14_s1_150_no_s2_residual_with_vcp_phase6",
        "s1_phase": with_updates(p1=1.50, p4=1.50),
        "use_vcp_phase6_reducer": True,
        "s1_leg_cap": 1.50,
        "addon_bucket_cap": None,
    },
]


def scale_sleeve(
    equity: pd.Series,
    raw_weight: pd.Series,
    scale: pd.Series,
    *,
    leg_cap: float,
) -> tuple[pd.Series, pd.Series]:
    """Scale a sleeve without dropping entry- or exit-bar economics.

    The base sleeve equity books entry costs/PnL on the entry bar and exit
    economics on the exit bar.  Using only previous-bar activity therefore
    suppresses the first active-bar return.  Transition-aware interval
    scaling uses the current scale on 0->active entries, the previous scale
    while already active and on active->0 exits.  A constant 1.0 scale must
    reproduce the base sleeve equity exactly.
    """
    eq = equity.astype(float)
    wt = raw_weight.astype(float).reindex(eq.index).ffill().fillna(0.0)
    scl = scale.astype(float).reindex(eq.index).ffill().fillna(1.0)
    cap_scale = pd.Series(np.inf, index=eq.index, dtype=float)
    active = wt > 1e-12
    cap_scale.loc[active] = float(leg_cap) / wt.loc[active]
    eff_now = pd.concat([scl, cap_scale], axis=1).min(axis=1).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    eff_now = eff_now.where(active, 0.0)
    prev_active = active.shift(1).fillna(False).astype(bool)
    interval_scale = eff_now.shift(1).fillna(0.0)
    entries = active & ~prev_active
    interval_scale.loc[entries] = eff_now.loc[entries]
    interval_scale = interval_scale.where(active | prev_active, 0.0)
    ret = eq.pct_change().fillna(0.0)
    scaled = pd.Series(index=eq.index, dtype=float)
    scaled.iloc[0] = INIT_EQUITY
    for i in range(1, len(eq)):
        scaled.iloc[i] = scaled.iloc[i - 1] * (1.0 + ret.iloc[i] * interval_scale.iloc[i])
    return scaled.astype(float), (wt * eff_now).clip(upper=float(leg_cap)).astype(float)


def scale_sleeve_dynamic_cap(
    equity: pd.Series,
    raw_weight: pd.Series,
    scale: pd.Series,
    cap: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Transition-aware sleeve scaling with a time-varying exposure cap."""
    eq = equity.astype(float)
    wt = raw_weight.astype(float).reindex(eq.index).ffill().fillna(0.0)
    scl = scale.astype(float).reindex(eq.index).ffill().fillna(1.0)
    cap = cap.astype(float).reindex(eq.index).ffill().fillna(1.0).clip(lower=0.0)
    cap_scale = pd.Series(np.inf, index=eq.index, dtype=float)
    active = wt > 1e-12
    cap_scale.loc[active] = cap.loc[active] / wt.loc[active]
    eff_now = pd.concat([scl, cap_scale], axis=1).min(axis=1).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    eff_now = eff_now.where(active, 0.0)
    prev_active = active.shift(1).fillna(False).astype(bool)
    interval_scale = eff_now.shift(1).fillna(0.0)
    entries = active & ~prev_active
    interval_scale.loc[entries] = eff_now.loc[entries]
    interval_scale = interval_scale.where(active | prev_active, 0.0)
    ret = eq.pct_change().fillna(0.0)
    scaled = pd.Series(index=eq.index, dtype=float)
    scaled.iloc[0] = INIT_EQUITY
    for i in range(1, len(eq)):
        scaled.iloc[i] = scaled.iloc[i - 1] * (1.0 + ret.iloc[i] * interval_scale.iloc[i])
    return scaled.astype(float), (wt * eff_now).clip(upper=cap).astype(float)

def build_vcp_multiplier(df_4h: pd.DataFrame, bundle: Dict, features: pd.DataFrame, scenario: Dict, fail_weight: float = 0.80) -> pd.Series:
    idx = bundle["index"]
    entries = bundle["s1_gate_entries"].copy()
    entries = entries.loc[entries["s1_gate_pass"].fillna(False).astype(bool)].copy()
    entries = entries.merge(features, on="signal_bar", how="left")
    mask = candidate_mask(entries, {"mask": "shape"})
    plan = constant_weight_plan(entries.copy(), 1.0)
    plan["addon_weight"] = np.where(mask.to_numpy(), 1.0, float(fail_weight))
    commission_pct = float(scenario.get("formal_overrides", {}).get("commission_pct", 0.06))
    sleeve = simulate_sleeve(df_4h, plan, commission_pct)
    vcp_weight = sleeve["weight"].reindex(idx).fillna(0.0).astype(float)
    base_weight = bundle["base_s1_weight"].reindex(idx).fillna(0.0).astype(float)
    mult = pd.Series(1.0, index=idx, dtype=float)
    active = base_weight > 1e-12
    mult.loc[active] = (vcp_weight.loc[active] / base_weight.loc[active]).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    return mult.clip(lower=float(fail_weight), upper=1.0)


def build_phase6_floor(phase_df: pd.DataFrame, idx: pd.DatetimeIndex, fail_weight: float = 0.80) -> pd.Series:
    phase = phase_df.set_index("timestamp")["phase"].reindex(idx).ffill().bfill().astype(int)
    return pd.Series(np.where(phase == 6, float(fail_weight), 1.0), index=idx, dtype=float)


def combine(bundle: Dict, phase_df: pd.DataFrame, spec: Dict | None, vcp_mult: pd.Series | None) -> Dict:
    idx = bundle["index"]
    phase = phase_df.set_index("timestamp")["phase"].reindex(idx).ffill().bfill().astype(int)
    core_pnl = bundle["base_core_pnl"].reindex(idx).fillna(0.0).astype(float)
    core_weight = bundle["base_core_exposure"].reindex(idx).fillna(0.0).astype(float).clip(upper=1.0)

    if spec is None:
        s1_phase = pd.Series(1.0, index=idx)
        s1_reducer = pd.Series(1.0, index=idx)
        s1_leg_cap = 1.0
        addon_bucket_cap = 2.0
    else:
        s1_phase = phase_multiplier(phase, spec["s1_phase"])
        s1_leg_cap = float(spec["s1_leg_cap"])
        addon_bucket_cap = spec["addon_bucket_cap"]
        if spec.get("use_vcp_phase6_reducer", False):
            phase6 = build_phase6_floor(phase_df, idx, 0.80)
            s1_reducer = pd.concat([vcp_mult.reindex(idx), phase6], axis=1).min(axis=1)
        else:
            s1_reducer = pd.Series(1.0, index=idx)
    s1_scale = bundle["atr_scale_s1"].reindex(idx).ffill().fillna(1.0).astype(float) * s1_phase * s1_reducer.ffill().fillna(1.0)
    s1_eq, s1_w = scale_sleeve(
        bundle["base_s1_equity"].reindex(idx).ffill().bfill().astype(float),
        bundle["base_s1_weight"].reindex(idx).fillna(0.0).astype(float),
        s1_scale,
        leg_cap=s1_leg_cap,
    )

    s2_scale = bundle["atr_scale_s2"].reindex(idx).ffill().fillna(1.0).astype(float)
    if addon_bucket_cap is None:
        s2_eq, s2_w = scale_sleeve(
            bundle["base_s2_equity"].reindex(idx).ffill().bfill().astype(float),
            bundle["base_s2_weight"].reindex(idx).fillna(0.0).astype(float),
            s2_scale,
            leg_cap=1.0,
        )
    else:
        residual_cap = (float(addon_bucket_cap) - s1_w).clip(lower=0.0, upper=1.0)
        s2_eq, s2_w = scale_sleeve_dynamic_cap(
            bundle["base_s2_equity"].reindex(idx).ffill().bfill().astype(float),
            bundle["base_s2_weight"].reindex(idx).fillna(0.0).astype(float),
            s2_scale,
            residual_cap,
        )
    combo_equity = (INIT_EQUITY + (core_pnl + s1_eq.diff().fillna(0.0) + s2_eq.diff().fillna(0.0)).cumsum()).astype(float)
    combo_exposure = (core_weight + s1_w + s2_w).astype(float)
    metrics = extended_metrics({"combo_equity": combo_equity, "combo_metrics": compute_metrics(combo_equity, combo_exposure)})
    return {
        "combo_equity": combo_equity,
        "combo_exposure": combo_exposure,
        "effective_s1_weight": s1_w,
        "effective_s2_weight": s2_w,
        "metrics": metrics,
        "path": path_bundle(combo_equity),
        "avg_total_exposure_pct": float(combo_exposure.mean() * 100.0),
        "peak_total_exposure_pct": float(combo_exposure.max() * 100.0),
        "avg_s1_exposure_pct": float(s1_w.mean() * 100.0),
        "peak_s1_exposure_pct": float(s1_w.max() * 100.0),
        "avg_s2_exposure_pct": float(s2_w.mean() * 100.0),
        "peak_s2_exposure_pct": float(s2_w.max() * 100.0),
        "s2_residual_limited_ratio_pct": float((s2_w < bundle["base_s2_weight"].reindex(idx).fillna(0.0).astype(float)).mean() * 100.0),
    }


def row_for(scenario: str, candidate: str, result: Dict, baseline: Dict, residual: bool = True) -> Dict:
    m = result["metrics"]
    b = baseline["metrics"]
    return {
        "scenario": scenario,
        "candidate": candidate,
        "s2_residual_enabled": bool(residual),
        "return_pct": float(m["TotalReturn_pct"]),
        "sharpe": float(m["Sharpe"]),
        "calmar": float(m["Calmar"]),
        "maxdd_pct": float(m["MaxDD_pct"]),
        "avg_total_exposure_pct": float(result["avg_total_exposure_pct"]),
        "peak_total_exposure_pct": float(result["peak_total_exposure_pct"]),
        "peak_s1_exposure_pct": float(result["peak_s1_exposure_pct"]),
        "peak_s2_exposure_pct": float(result["peak_s2_exposure_pct"]),
        "s2_residual_limited_ratio_pct": float(result["s2_residual_limited_ratio_pct"]),
        "d_return_pct": float(m["TotalReturn_pct"] - b["TotalReturn_pct"]),
        "d_sharpe": float(m["Sharpe"] - b["Sharpe"]),
        "d_calmar": float(m["Calmar"] - b["Calmar"]),
        "d_maxdd_improve_pct": float(abs(b["MaxDD_pct"]) - abs(m["MaxDD_pct"])),
    }


def evaluate_scenario(df_5m: pd.DataFrame, df_4h: pd.DataFrame, phase_df: pd.DataFrame, features: pd.DataFrame, scenario: Dict) -> Dict:
    bundle = base_bundle(df_5m, df_4h, scenario)
    vcp_mult = build_vcp_multiplier(df_4h, bundle, features, scenario)
    baseline = combine(bundle, phase_df, None, vcp_mult)
    rows = [row_for(scenario["name"], "budget_baseline", baseline, baseline)]
    results = {"budget_baseline": baseline}
    for candidate in CANDIDATES:
        result = combine(bundle, phase_df, candidate, vcp_mult)
        results[candidate["key"]] = result
        rows.append(row_for(scenario["name"], candidate["key"], result, baseline, residual=candidate["addon_bucket_cap"] is not None))
    return {"rows": rows, "results": results}


def slice_metrics(result: Dict, start: pd.Timestamp) -> Dict:
    eq = result["combo_equity"][result["combo_equity"].index >= start]
    ex = result["combo_exposure"][result["combo_exposure"].index >= start]
    if len(eq) < 50:
        return {}
    return extended_metrics({"combo_equity": eq, "combo_metrics": compute_metrics(eq, ex)})


def oos_rows(default_results: Dict[str, Dict]) -> pd.DataFrame:
    rows: List[Dict] = []
    baseline = default_results["budget_baseline"]
    for label, start in [
        ("wf_2023_plus", pd.Timestamp("2023-01-01", tz="UTC")),
        ("wf_2025_plus", pd.Timestamp("2025-01-01", tz="UTC")),
    ]:
        b = slice_metrics(baseline, start)
        for candidate in CANDIDATES:
            c = slice_metrics(default_results[candidate["key"]], start)
            rows.append(
                {
                    "split": label,
                    "candidate": candidate["key"],
                    "d_return_pct": float(c["TotalReturn_pct"] - b["TotalReturn_pct"]),
                    "d_sharpe": float(c["Sharpe"] - b["Sharpe"]),
                    "d_calmar": float(c["Calmar"] - b["Calmar"]),
                    "d_maxdd_improve_pct": float(abs(b["MaxDD_pct"]) - abs(c["MaxDD_pct"])),
                }
            )
    return pd.DataFrame(rows)


def write_report(summary: pd.DataFrame, oos: pd.DataFrame) -> None:
    order = ["budget_baseline"] + [c["key"] for c in CANDIDATES]
    lines = [
        "# Phase 1/4 S1 1.5x With S2 Residual Screen",
        "",
        "- Scope: independent diagnostic only.",
        "- Core remains capped at `1.0x`.",
        "- S1/S2 share a `2.0x` add-on bucket when residual mode is enabled.",
        "- If S1 reaches `1.5x`, S2 max becomes `0.5x`.",
        "",
        "## Scenario Readout",
        "",
        "| Scenario | Candidate | Residual S2 | Return% | Sharpe | Calmar | MaxDD% | PeakExp% | PeakS1% | PeakS2% | S2Limited% | dReturn | dSharpe | dCalmar | dMaxDD Improve |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scenario in ["default", "stress", "harsh_friction"]:
        sub = summary[summary["scenario"] == scenario].copy()
        sub["rank"] = sub["candidate"].apply(lambda x: order.index(x))
        for _, row in sub.sort_values("rank").iterrows():
            lines.append(
                f"| {scenario} | {row['candidate']} | {row['s2_residual_enabled']} | {row['return_pct']:.2f} | "
                f"{row['sharpe']:.3f} | {row['calmar']:.3f} | {row['maxdd_pct']:.2f} | "
                f"{row['peak_total_exposure_pct']:.2f} | {row['peak_s1_exposure_pct']:.2f} | {row['peak_s2_exposure_pct']:.2f} | "
                f"{row['s2_residual_limited_ratio_pct']:.2f} | {row['d_return_pct']:+.2f}pp | {row['d_sharpe']:+.3f} | "
                f"{row['d_calmar']:+.3f} | {row['d_maxdd_improve_pct']:+.2f}pp |"
            )
    lines.extend(["", "## Freeze-Date OOS", "", "| Split | Candidate | dReturn | dSharpe | dCalmar | dMaxDD Improve |", "| --- | --- | ---: | ---: | ---: | ---: |"])
    for _, row in oos.iterrows():
        lines.append(
            f"| {row['split']} | {row['candidate']} | {row['d_return_pct']:+.2f}pp | {row['d_sharpe']:+.3f} | "
            f"{row['d_calmar']:+.3f} | {row['d_maxdd_improve_pct']:+.2f}pp |"
        )
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    df_5m, df_4h = load_canonical_market_data()
    df_5m = ensure_datetime(df_5m)
    df_4h = ensure_datetime(df_4h)
    phase_df = build_phase_classifier(df_4h)
    features = build_christian_vcp_features(df_4h)

    all_rows: List[Dict] = []
    scenario_results: Dict[str, Dict[str, Dict]] = {}
    for scenario in SCENARIOS:
        evaluated = evaluate_scenario(df_5m, df_4h, phase_df, features, scenario)
        scenario_results[scenario["name"]] = evaluated["results"]
        all_rows.extend(evaluated["rows"])

    summary = pd.DataFrame(all_rows)
    oos = oos_rows(scenario_results["default"])
    summary.to_csv(SUMMARY_CSV, index=False)
    oos.to_csv(OOS_CSV, index=False)
    OUT_JSON.write_text(
        json.dumps({"candidates": CANDIDATES, "summary": summary.to_dict("records"), "oos": oos.to_dict("records")}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_report(summary, oos)
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
