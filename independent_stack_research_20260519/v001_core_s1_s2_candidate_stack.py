#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stack current independent Core, S1, and S2 candidate rules.

Independent research only. This stacks:

- Core: `bottom_full_plus_tp`
  - true Core Risk-Off bottom-divergence full early re-entry
  - plus strict 4h top-divergence EMA10 Core TP multiplier
- S1/S2:
  - VCP + Phase 6 S1 reducer
  - Phase 1/4 S1 attack
  - S2 residual add-on bucket when S1 expands
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
VCP_DIR = ROOT / "independent_christian_vcp_research_20260516"
PHASE_DIR = ROOT / "independent_bitlanglang_phase_research_20260517"
PROFIT_DIR = ROOT / "independent_profit_taking_research_20260518"
MACD_DIR = ROOT / "independent_macd_divergence_research_20260518"
for path in [ROOT, HERE, VCP_DIR, PHASE_DIR, PROFIT_DIR, MACD_DIR]:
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
from v90_asset_management_system_aligned import (
    compute_metrics,
    current_research_optimal as riskoff_current_research_optimal,
    simulate_core,
)
from v91_exposure_engine_e1_constant_mapping import extended_metrics
from v123_formal_launch_and_layer2_weight_audit import ADOPTED_SPEC, SCENARIOS, base_bundle, path_bundle
from v001_christian_vcp_s1_filter_screen import build_christian_vcp_features
from v001_phase_classifier_screen import build_phase_classifier, phase_multiplier
from v004_vcp_soft_sizing_screen import candidate_mask
from independent_bitlanglang_phase_research_20260517.v007_phase14_s1_150_s2_residual_screen import (
    build_phase6_floor,
    build_vcp_multiplier,
    scale_sleeve,
    scale_sleeve_dynamic_cap,
    with_updates,
)
from independent_profit_taking_research_20260518.v005_core_riskoff_bottom_reentry import (
    build_bottom_signal,
    build_target_trace_variant,
)
from independent_profit_taking_research_20260518.v006_core_riskoff_half_bottom_stack import build_tp_reducer


OUT_MD = HERE / "CORE_S1_S2_CANDIDATE_STACK.md"
OUT_JSON = HERE / "core_s1_s2_candidate_stack.json"
OUT_SUMMARY = HERE / "core_s1_s2_candidate_stack_summary.csv"
OUT_OOS = HERE / "core_s1_s2_candidate_stack_oos.csv"


SLEEVE_SPECS: List[Dict] = [
    {
        "key": "s1qa_vcp_phase6",
        "label": "S1_QA_MIN080_VCP_OR_PHASE6",
        "s1_phase": {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0, 6: 1.0},
        "use_vcp_phase6_reducer": True,
        "s1_leg_cap": 1.0,
        "addon_bucket_cap": None,
    },
    {
        "key": "phase14_s1_150_s2_residual",
        "label": "Phase1/4 S1 1.5 + S2 residual",
        "s1_phase": with_updates(p1=1.50, p4=1.50),
        "use_vcp_phase6_reducer": False,
        "s1_leg_cap": 1.50,
        "addon_bucket_cap": 2.0,
    },
    {
        "key": "phase14_s1_150_s2_residual_vcp_phase6",
        "label": "Phase1/4 S1 1.5 + S2 residual + VCP/Phase6",
        "s1_phase": with_updates(p1=1.50, p4=1.50),
        "use_vcp_phase6_reducer": True,
        "s1_leg_cap": 1.50,
        "addon_bucket_cap": 2.0,
    },
    {
        "key": "phase14_s1_125_s2_residual_vcp_phase6",
        "label": "Phase1/4 S1 1.25 + S2 residual + VCP/Phase6",
        "s1_phase": with_updates(p1=1.25, p4=1.25),
        "use_vcp_phase6_reducer": True,
        "s1_leg_cap": 1.25,
        "addon_bucket_cap": 2.0,
    },
]


def current_sleeves_spec() -> Dict:
    return {
        "key": "current_sleeves",
        "label": "Current S1/S2",
        "s1_phase": {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0, 6: 1.0},
        "use_vcp_phase6_reducer": False,
        "s1_leg_cap": 1.0,
        "addon_bucket_cap": None,
    }



def combine_stack(
    bundle: Dict,
    core_equity: pd.Series,
    core_exposure: pd.Series,
    phase_df: pd.DataFrame,
    spec: Dict,
    vcp_mult: pd.Series,
) -> Dict:
    idx = bundle["index"]
    phase = phase_df.set_index("timestamp")["phase"].reindex(idx).ffill().bfill().astype(int)

    core_eq = core_equity.reindex(idx).ffill().bfill().astype(float)
    core_pnl = core_eq.diff().fillna(0.0)
    core_weight = core_exposure.reindex(idx).ffill().bfill().astype(float).clip(lower=0.0, upper=1.0)

    s1_phase = phase_multiplier(phase, spec["s1_phase"])
    if spec.get("use_vcp_phase6_reducer", False):
        phase6 = build_phase6_floor(phase_df, idx, 0.80)
        s1_reducer = pd.concat([vcp_mult.reindex(idx), phase6], axis=1).min(axis=1)
    else:
        s1_reducer = pd.Series(1.0, index=idx)

    s1_scale = (
        bundle["atr_scale_s1"].reindex(idx).ffill().fillna(1.0).astype(float)
        * s1_phase
        * s1_reducer.ffill().fillna(1.0)
    )
    s1_eq, s1_w = scale_sleeve(
        bundle["base_s1_equity"].reindex(idx).ffill().bfill().astype(float),
        bundle["base_s1_weight"].reindex(idx).fillna(0.0).astype(float),
        s1_scale,
        leg_cap=float(spec["s1_leg_cap"]),
    )

    s2_scale = bundle["atr_scale_s2"].reindex(idx).ffill().fillna(1.0).astype(float)
    addon_bucket_cap = spec.get("addon_bucket_cap")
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
    combo_exposure = (core_weight + s1_w + s2_w).clip(lower=0.0).astype(float)
    metrics = extended_metrics({"combo_equity": combo_equity, "combo_metrics": compute_metrics(combo_equity, combo_exposure)})
    path = path_bundle(combo_equity)
    return {
        "combo_equity": combo_equity,
        "combo_exposure": combo_exposure,
        "effective_core_weight": core_weight,
        "effective_s1_weight": s1_w,
        "effective_s2_weight": s2_w,
        "metrics": metrics,
        "path": path,
        "avg_total_exposure_pct": float(combo_exposure.mean() * 100.0),
        "peak_total_exposure_pct": float(combo_exposure.max() * 100.0),
        "avg_core_exposure_pct": float(core_weight.mean() * 100.0),
        "avg_s1_exposure_pct": float(s1_w.mean() * 100.0),
        "peak_s1_exposure_pct": float(s1_w.max() * 100.0),
        "avg_s2_exposure_pct": float(s2_w.mean() * 100.0),
        "peak_s2_exposure_pct": float(s2_w.max() * 100.0),
        "riskoff_active_ratio_pct": float((core_weight < 0.9999).mean() * 100.0),
        "s2_residual_limited_ratio_pct": float((s2_w < bundle["base_s2_weight"].reindex(idx).fillna(0.0).astype(float)).mean() * 100.0),
    }


def build_core_targets(df_5m: pd.DataFrame, df_4h: pd.DataFrame, bundle: Dict, scenario: Dict) -> Dict[str, Dict]:
    riskoff_params = riskoff_current_research_optimal(**scenario["riskoff_overrides"])
    indicators = bundle["core_indicators_4h"]
    instability = bundle["core_instability_4h"]["instability_state"]
    bottom = build_bottom_signal(df_4h, indicators.index)
    tp = build_tp_reducer(df_4h, indicators.index).reindex(indicators.index).ffill().fillna(1.0)

    baseline_trace = build_target_trace_variant(indicators, ADOPTED_SPEC, instability, bottom, mode="baseline_current")
    bottom_trace = build_target_trace_variant(indicators, ADOPTED_SPEC, instability, bottom, mode="bottom_add_override")
    target_map = {
        "current_core": baseline_trace["weight"].astype(float),
        "bottom_full_plus_tp": bottom_trace["weight"].astype(float) * tp,
    }

    out: Dict[str, Dict] = {}
    for key, target in target_map.items():
        core_sim = simulate_core(df_5m, df_4h, target, riskoff_params, riskoff_params.entry_execution_mode)
        out[key] = {
            "equity": core_sim["equity"]["equity"].astype(float),
            "exposure": core_sim["equity"]["exposure"].astype(float),
            "target": target,
        }
    return out


def row_for(scenario_name: str, candidate: str, result: Dict, baseline: Dict) -> Dict:
    m = result["metrics"]
    b = baseline["metrics"]
    return {
        "scenario": scenario_name,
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
        "avg_core_exposure_pct": float(result["avg_core_exposure_pct"]),
        "avg_s1_exposure_pct": float(result["avg_s1_exposure_pct"]),
        "peak_s1_exposure_pct": float(result["peak_s1_exposure_pct"]),
        "avg_s2_exposure_pct": float(result["avg_s2_exposure_pct"]),
        "peak_s2_exposure_pct": float(result["peak_s2_exposure_pct"]),
        "riskoff_active_ratio_pct": float(result["riskoff_active_ratio_pct"]),
        "s2_residual_limited_ratio_pct": float(result["s2_residual_limited_ratio_pct"]),
        "d_return_pct": float(m["TotalReturn_pct"] - b["TotalReturn_pct"]),
        "d_sharpe": float(m["Sharpe"] - b["Sharpe"]),
        "d_calmar": float(m["Calmar"] - b["Calmar"]),
        "d_maxdd_improve_pct": float(abs(b["MaxDD_pct"]) - abs(m["MaxDD_pct"])),
    }


def slice_metrics(result: Dict, start: pd.Timestamp) -> Dict:
    eq = result["combo_equity"].loc[start:]
    ex = result["combo_exposure"].loc[start:]
    if len(eq) < 50:
        return {}
    return extended_metrics({"combo_equity": eq, "combo_metrics": compute_metrics(eq, ex)})


def oos_rows(default_results: Dict[str, Dict]) -> pd.DataFrame:
    rows: List[Dict] = []
    baseline = default_results["budget_baseline"]
    for label, start in [
        ("wf_2021_plus", pd.Timestamp("2021-01-01", tz="UTC")),
        ("wf_2022_plus", pd.Timestamp("2022-01-01", tz="UTC")),
        ("wf_2023_plus", pd.Timestamp("2023-01-01", tz="UTC")),
        ("wf_2024_plus", pd.Timestamp("2024-01-01", tz="UTC")),
        ("wf_2025_plus", pd.Timestamp("2025-01-01", tz="UTC")),
    ]:
        b = slice_metrics(baseline, start)
        for key, result in default_results.items():
            if key == "budget_baseline":
                continue
            c = slice_metrics(result, start)
            if not c:
                continue
            rows.append(
                {
                    "split": label,
                    "candidate": key,
                    "d_return_pct": float(c["TotalReturn_pct"] - b["TotalReturn_pct"]),
                    "d_sharpe": float(c["Sharpe"] - b["Sharpe"]),
                    "d_calmar": float(c["Calmar"] - b["Calmar"]),
                    "d_maxdd_improve_pct": float(abs(b["MaxDD_pct"]) - abs(c["MaxDD_pct"])),
                }
            )
    return pd.DataFrame(rows)


def evaluate_scenario(df_5m: pd.DataFrame, df_4h: pd.DataFrame, phase_df: pd.DataFrame, features: pd.DataFrame, scenario: Dict) -> Dict:
    bundle = base_bundle(df_5m, df_4h, scenario)
    core_targets = build_core_targets(df_5m, df_4h, bundle, scenario)
    vcp_mult = build_vcp_multiplier(df_4h, bundle, features, scenario)

    current_core = core_targets["current_core"]
    core_stack = core_targets["bottom_full_plus_tp"]
    current_sleeves = current_sleeves_spec()

    results: Dict[str, Dict] = {}
    results["budget_baseline"] = combine_stack(
        bundle,
        current_core["equity"],
        current_core["exposure"],
        phase_df,
        current_sleeves,
        vcp_mult,
    )
    results["core_bottom_full_plus_tp"] = combine_stack(
        bundle,
        core_stack["equity"],
        core_stack["exposure"],
        phase_df,
        current_sleeves,
        vcp_mult,
    )
    for spec in SLEEVE_SPECS:
        results[spec["key"]] = combine_stack(
            bundle,
            current_core["equity"],
            current_core["exposure"],
            phase_df,
            spec,
            vcp_mult,
        )
        results[f"core_plus_{spec['key']}"] = combine_stack(
            bundle,
            core_stack["equity"],
            core_stack["exposure"],
            phase_df,
            spec,
            vcp_mult,
        )

    rows = [row_for(scenario["name"], key, result, results["budget_baseline"]) for key, result in results.items()]
    return {"rows": rows, "results": results}


def write_report(summary: pd.DataFrame, oos: pd.DataFrame) -> None:
    ordered = [
        "budget_baseline",
        "core_bottom_full_plus_tp",
        "s1qa_vcp_phase6",
        "core_plus_s1qa_vcp_phase6",
        "phase14_s1_150_s2_residual",
        "core_plus_phase14_s1_150_s2_residual",
        "phase14_s1_150_s2_residual_vcp_phase6",
        "core_plus_phase14_s1_150_s2_residual_vcp_phase6",
        "phase14_s1_125_s2_residual_vcp_phase6",
        "core_plus_phase14_s1_125_s2_residual_vcp_phase6",
    ]
    lines = [
        "# Core + S1/S2 Candidate Stack",
        "",
        "- Scope: independent research only; locked mainline unchanged.",
        "- Core stack: `bottom_full_plus_tp`.",
        "- S1/S2 stack: VCP/Phase6 S1 reducer, Phase1/4 S1 attack, and S2 residual add-on bucket.",
        "- Baseline is the current budget-capped mainline: Core/S1/S2 each capped at `1.0x`, total cap `3.0x`.",
        "",
        "## Scenario Readout",
        "",
        "| Scenario | Candidate | Return% | Sharpe | Calmar | MaxDD% | Worst3m% | Worst6m% | PeakExp% | PeakS1% | PeakS2% | S2Limited% | dReturn | dCalmar | dMaxDD Improve |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scenario in ["default", "stress", "harsh_friction"]:
        sub = summary[summary["scenario"] == scenario].copy()
        sub["rank"] = sub["candidate"].apply(lambda x: ordered.index(x) if x in ordered else 999)
        for _, r in sub.sort_values("rank").iterrows():
            lines.append(
                f"| {r['scenario']} | {r['candidate']} | {r['return_pct']:.2f} | {r['sharpe']:.3f} | "
                f"{r['calmar']:.3f} | {r['maxdd_pct']:.2f} | {r['worst3m_pct']:.2f} | {r['worst6m_pct']:.2f} | "
                f"{r['peak_total_exposure_pct']:.2f} | {r['peak_s1_exposure_pct']:.2f} | {r['peak_s2_exposure_pct']:.2f} | "
                f"{r['s2_residual_limited_ratio_pct']:.2f} | {r['d_return_pct']:+.2f}pp | "
                f"{r['d_calmar']:+.3f} | {r['d_maxdd_improve_pct']:+.2f}pp |"
            )

    lines.extend(["", "## Freeze-Date OOS", "", "| Split | Candidate | dReturn | dSharpe | dCalmar | dMaxDD Improve |", "| --- | --- | ---: | ---: | ---: | ---: |"])
    for _, r in oos.iterrows():
        lines.append(
            f"| {r['split']} | {r['candidate']} | {r['d_return_pct']:+.2f}pp | {r['d_sharpe']:+.3f} | "
            f"{r['d_calmar']:+.3f} | {r['d_maxdd_improve_pct']:+.2f}pp |"
        )
    lines.extend(
        [
            "",
            "## Readout",
            "",
            "- This is a same-curve stack test: Core candidate and sleeve candidates are applied together, not added arithmetically from separate reports.",
            "- Best full-sample stack in this pass is `core_plus_phase14_s1_150_s2_residual`: default `+1432.59pp` return, `+0.208` Calmar, with MaxDD worsening `-1.41pp` to `-25.66%`.",
            "- The most direct VCP/Phase full-stack expression, `core_plus_phase14_s1_150_s2_residual_vcp_phase6`, is slightly cleaner on full-sample MaxDD but weaker on return/Calmar: default `+1358.71pp` return, `+0.195` Calmar, MaxDD worsens `-1.38pp`.",
            "- Stress and harsh friction remain directionally positive for both `1.5x` stacks, but the Calmar lift compresses under stress because the Core bottom override drawdown still dominates part of the path.",
            "- `core_plus_phase14_s1_125_s2_residual_vcp_phase6` is not the better balanced stack in this pass: it has lower return and loses the stress/harsh Calmar edge once the aggressive Core layer is included.",
            "- OOS is the main caveat: the full stacks improve 2021+/2022+ and soften the 2023+/2024+ Core-only Calmar damage, but 2025+ remains negative because `bottom_full_plus_tp` itself is weak in that split.",
            "- No row is promoted by this report. Promotion would still require stress interpretation, landing implementation, parity, and documentation sync.",
        ]
    )
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    print("loading data...", flush=True)
    df_5m, df_4h = load_canonical_market_data()
    df_5m = ensure_datetime(df_5m)
    df_4h = ensure_datetime(df_4h)
    phase_df = build_phase_classifier(df_4h)
    features = build_christian_vcp_features(df_4h)

    all_rows: List[Dict] = []
    scenario_results: Dict[str, Dict[str, Dict]] = {}
    for scenario in SCENARIOS:
        print(f"evaluating {scenario['name']}...", flush=True)
        evaluated = evaluate_scenario(df_5m, df_4h, phase_df, features, scenario)
        scenario_results[scenario["name"]] = evaluated["results"]
        all_rows.extend(evaluated["rows"])

    summary = pd.DataFrame(all_rows)
    oos = oos_rows(scenario_results["default"])
    summary.to_csv(OUT_SUMMARY, index=False)
    oos.to_csv(OUT_OOS, index=False)
    OUT_JSON.write_text(
        json.dumps(
            {
                "sleeve_specs": SLEEVE_SPECS,
                "summary": summary.to_dict(orient="records"),
                "oos": oos.to_dict(orient="records"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_report(summary, oos)
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
