#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Alex buy-climax guard and core-hedge first-pass screen.

This is independent research only.

Two integration paths are tested:
- Use buy-climax weakness to reduce Phase 1/4 S1 attack from 1.5x.
- Use buy-climax weakness as a Core hedge trigger, but only while Core is long.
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
PHASE_DIR = ROOT / "independent_bitlanglang_phase_research_20260517"
VCP_DIR = ROOT / "independent_christian_vcp_research_20260516"
for path in [ROOT, HERE, PHASE_DIR, VCP_DIR]:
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
from v001_phase_classifier_screen import build_phase_classifier, phase_multiplier
from v85_research_suite_v2 import ensure_datetime
from v90_addon_grading_study import INIT_EQUITY
from v90_asset_management_system_aligned import compute_metrics
from v91_exposure_engine_e1_constant_mapping import extended_metrics
from v123_formal_launch_and_layer2_weight_audit import SCENARIOS, base_bundle, path_bundle
from v007_phase14_s1_150_s2_residual_screen import (
    build_phase6_floor,
    build_vcp_multiplier,
    scale_sleeve,
    scale_sleeve_dynamic_cap,
)


OUT_MD = HERE / "ALEX_BUY_CLIMAX_SCREEN.md"
OUT_JSON = HERE / "alex_buy_climax_screen.json"
SUMMARY_CSV = HERE / "alex_buy_climax_summary.csv"
OOS_CSV = HERE / "alex_buy_climax_oos.csv"
PERIOD_CSV = HERE / "alex_buy_climax_periods.csv"


SIGNAL_SPECS: List[Dict] = [
    {
        "key": "alex_moderate_h12",
        "hold_bars": 12,
        "runup_18": 0.10,
        "runup_30": 0.14,
        "dist20_atr": 2.0,
        "dist50_atr": 1.2,
        "roc6": 0.025,
        "require_accel": False,
    },
    {
        "key": "alex_strict_h18",
        "hold_bars": 18,
        "runup_18": 0.12,
        "runup_30": 0.18,
        "dist20_atr": 2.6,
        "dist50_atr": 1.8,
        "roc6": 0.035,
        "require_accel": True,
    },
    {
        "key": "alex_parabolic_h30",
        "hold_bars": 30,
        "runup_18": 0.15,
        "runup_30": 0.22,
        "dist20_atr": 3.2,
        "dist50_atr": 2.4,
        "roc6": 0.045,
        "require_accel": True,
    },
]


CANDIDATES: List[Dict] = [
    {"key": "phase14_s1_150_residual", "kind": "attack_base", "signal": None},
    {"key": "alex_mod_guard100", "kind": "attack_guard", "signal": "alex_moderate_h12", "guard_attack_cap": 1.00},
    {"key": "alex_mod_guard125", "kind": "attack_guard", "signal": "alex_moderate_h12", "guard_attack_cap": 1.25},
    {"key": "alex_strict_guard100", "kind": "attack_guard", "signal": "alex_strict_h18", "guard_attack_cap": 1.00},
    {"key": "alex_strict_guard125", "kind": "attack_guard", "signal": "alex_strict_h18", "guard_attack_cap": 1.25},
    {"key": "alex_para_guard100", "kind": "attack_guard", "signal": "alex_parabolic_h30", "guard_attack_cap": 1.00},
    {"key": "alex_mod_corehedge025", "kind": "core_hedge_budget", "signal": "alex_moderate_h12", "hedge_ratio": 0.25},
    {"key": "alex_mod_corehedge050", "kind": "core_hedge_budget", "signal": "alex_moderate_h12", "hedge_ratio": 0.50},
    {"key": "alex_mod_corehedge100", "kind": "core_hedge_budget", "signal": "alex_moderate_h12", "hedge_ratio": 1.00},
    {"key": "alex_strict_corehedge050", "kind": "core_hedge_budget", "signal": "alex_strict_h18", "hedge_ratio": 0.50},
    {"key": "alex_mod_guard100_corehedge050", "kind": "attack_guard_hedge", "signal": "alex_moderate_h12", "guard_attack_cap": 1.00, "hedge_ratio": 0.50},
    {"key": "alex_strict_guard100_corehedge050", "kind": "attack_guard_hedge", "signal": "alex_strict_h18", "guard_attack_cap": 1.00, "hedge_ratio": 0.50},
]


def ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False, min_periods=span).mean()


def atr14(d: pd.DataFrame) -> pd.Series:
    prev_close = d["close"].shift(1)
    tr = pd.concat(
        [
            d["high"] - d["low"],
            (d["high"] - prev_close).abs(),
            (d["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(14, min_periods=14).mean()


def build_alex_buy_climax_signals(df_4h: pd.DataFrame) -> pd.DataFrame:
    d = ensure_datetime(df_4h).set_index("timestamp").sort_index()
    close = d["close"].astype(float)
    open_ = d["open"].astype(float)
    atr = atr14(d).replace(0.0, np.nan)
    ema20 = ema(close, 20)
    ema50 = ema(close, 50)

    roc6 = close / close.shift(6) - 1.0
    prev_roc6 = close.shift(6) / close.shift(12) - 1.0
    prev2_roc6 = close.shift(12) / close.shift(18) - 1.0
    runup_18 = close / close.shift(18) - 1.0
    runup_30 = close / close.shift(30) - 1.0
    dist20 = (close - ema20) / atr
    dist50 = (close - ema50) / atr
    accel = (roc6 > prev_roc6) & (prev_roc6 > prev2_roc6)
    first_weak = (close < open_) & (close < close.shift(1))

    out = pd.DataFrame(index=d.index)
    out["timestamp"] = d.index
    out["runup_18"] = runup_18
    out["runup_30"] = runup_30
    out["dist20_atr"] = dist20
    out["dist50_atr"] = dist50
    out["roc6"] = roc6
    out["first_weak"] = first_weak.fillna(False)

    for spec in SIGNAL_SPECS:
        setup = (
            (runup_18 >= float(spec["runup_18"]))
            & (runup_30 >= float(spec["runup_30"]))
            & (dist20 >= float(spec["dist20_atr"]))
            & (dist50 >= float(spec["dist50_atr"]))
            & (roc6 >= float(spec["roc6"]))
        )
        if spec.get("require_accel", False):
            setup &= accel.fillna(False)
        trigger = setup.shift(1).fillna(False) & first_weak.fillna(False)
        active = trigger.rolling(int(spec["hold_bars"]), min_periods=1).max().astype(bool)
        out[f"{spec['key']}_setup"] = setup.fillna(False)
        out[f"{spec['key']}_trigger"] = trigger.fillna(False)
        out[f"{spec['key']}_active"] = active.fillna(False)
    return out.reset_index(drop=True)


def phase14_scale(phase: pd.Series, attack_cap: float, guard: pd.Series | None = None, guard_cap: float = 1.0) -> pd.Series:
    base = phase_multiplier(phase.astype(int), {1: attack_cap, 2: 1.0, 3: 1.0, 4: attack_cap, 5: 1.0, 6: 1.0})
    if guard is None:
        return base
    guarded = guard.reindex(base.index).ffill().fillna(False).astype(bool)
    attack_phase = phase.isin([1, 4])
    base.loc[guarded & attack_phase] = float(guard_cap)
    return base


def combine_budget(bundle: Dict) -> Dict:
    idx = bundle["index"]
    core_pnl = bundle["base_core_pnl"].reindex(idx).fillna(0.0).astype(float)
    core_weight = bundle["base_core_exposure"].reindex(idx).fillna(0.0).astype(float).clip(upper=1.0)
    s1_eq, s1_w = scale_sleeve(
        bundle["base_s1_equity"].reindex(idx).ffill().bfill().astype(float),
        bundle["base_s1_weight"].reindex(idx).fillna(0.0).astype(float),
        bundle["atr_scale_s1"].reindex(idx).ffill().fillna(1.0).astype(float),
        leg_cap=1.0,
    )
    s2_eq, s2_w = scale_sleeve(
        bundle["base_s2_equity"].reindex(idx).ffill().bfill().astype(float),
        bundle["base_s2_weight"].reindex(idx).fillna(0.0).astype(float),
        bundle["atr_scale_s2"].reindex(idx).ffill().fillna(1.0).astype(float),
        leg_cap=1.0,
    )
    return package_combo(bundle, core_pnl, core_weight, s1_eq, s1_w, s2_eq, s2_w)


def combine_attack(
    bundle: Dict,
    phase_df: pd.DataFrame,
    *,
    guard: pd.Series | None = None,
    guard_attack_cap: float = 1.0,
    use_vcp_phase6_reducer: bool = False,
    vcp_mult: pd.Series | None = None,
) -> Dict:
    idx = bundle["index"]
    phase = phase_df.set_index("timestamp")["phase"].reindex(idx).ffill().bfill().astype(int)
    core_pnl = bundle["base_core_pnl"].reindex(idx).fillna(0.0).astype(float)
    core_weight = bundle["base_core_exposure"].reindex(idx).fillna(0.0).astype(float).clip(upper=1.0)

    s1_phase = phase14_scale(phase, 1.50, guard, guard_attack_cap)
    if use_vcp_phase6_reducer:
        phase6 = build_phase6_floor(phase_df, idx, 0.80)
        reducer = pd.concat([vcp_mult.reindex(idx), phase6], axis=1).min(axis=1)
    else:
        reducer = pd.Series(1.0, index=idx)
    s1_scale = bundle["atr_scale_s1"].reindex(idx).ffill().fillna(1.0).astype(float) * s1_phase * reducer
    s1_eq, s1_w = scale_sleeve(
        bundle["base_s1_equity"].reindex(idx).ffill().bfill().astype(float),
        bundle["base_s1_weight"].reindex(idx).fillna(0.0).astype(float),
        s1_scale,
        leg_cap=1.5,
    )
    s2_scale = bundle["atr_scale_s2"].reindex(idx).ffill().fillna(1.0).astype(float)
    residual_cap = (2.0 - s1_w).clip(lower=0.0, upper=1.0)
    s2_eq, s2_w = scale_sleeve_dynamic_cap(
        bundle["base_s2_equity"].reindex(idx).ffill().bfill().astype(float),
        bundle["base_s2_weight"].reindex(idx).fillna(0.0).astype(float),
        s2_scale,
        residual_cap,
    )
    return package_combo(bundle, core_pnl, core_weight, s1_eq, s1_w, s2_eq, s2_w)


def package_combo(
    bundle: Dict,
    core_pnl: pd.Series,
    core_weight: pd.Series,
    s1_eq: pd.Series,
    s1_w: pd.Series,
    s2_eq: pd.Series,
    s2_w: pd.Series,
) -> Dict:
    idx = bundle["index"]
    combo_equity = (INIT_EQUITY + (core_pnl + s1_eq.diff().fillna(0.0) + s2_eq.diff().fillna(0.0)).cumsum()).astype(float)
    gross_exposure = (core_weight + s1_w + s2_w).astype(float)
    metrics = extended_metrics({"combo_equity": combo_equity, "combo_metrics": compute_metrics(combo_equity, gross_exposure)})
    return {
        "combo_equity": combo_equity,
        "combo_exposure": gross_exposure,
        "net_exposure": gross_exposure,
        "effective_core_weight": core_weight,
        "effective_s1_weight": s1_w,
        "effective_s2_weight": s2_w,
        "hedge_weight": pd.Series(0.0, index=idx),
        "metrics": metrics,
        "path": path_bundle(combo_equity),
        "avg_total_exposure_pct": float(gross_exposure.mean() * 100.0),
        "peak_total_exposure_pct": float(gross_exposure.max() * 100.0),
        "avg_net_exposure_pct": float(gross_exposure.mean() * 100.0),
        "peak_net_exposure_pct": float(gross_exposure.max() * 100.0),
        "peak_s1_exposure_pct": float(s1_w.max() * 100.0),
        "peak_s2_exposure_pct": float(s2_w.max() * 100.0),
        "hedge_active_ratio_pct": 0.0,
    }


def simulate_core_hedge(
    df_4h: pd.DataFrame,
    idx: pd.DatetimeIndex,
    guard: pd.Series,
    core_weight: pd.Series,
    hedge_ratio: float,
    commission_pct: float,
) -> Dict:
    d = ensure_datetime(df_4h).set_index("timestamp").sort_index()
    close = d["close"].reindex(idx).ffill().bfill().astype(float)
    ret = close.pct_change().fillna(0.0)
    active = guard.reindex(idx).ffill().fillna(False).astype(bool)
    core = core_weight.reindex(idx).fillna(0.0).clip(lower=0.0, upper=1.0)
    weight = (active.astype(float) * core * float(hedge_ratio)).clip(lower=0.0, upper=1.0)
    prev_weight = weight.shift(1).fillna(0.0)
    turnover = weight.diff().abs().fillna(weight.abs())
    cost = turnover * (float(commission_pct) / 100.0)
    eq = pd.Series(index=idx, dtype=float)
    eq.iloc[0] = INIT_EQUITY
    for i in range(1, len(idx)):
        eq.iloc[i] = eq.iloc[i - 1] * (1.0 - ret.iloc[i] * prev_weight.iloc[i] - cost.iloc[i])
    return {"equity": eq.astype(float), "weight": weight.astype(float)}


def add_core_hedge(base: Dict, hedge: Dict) -> Dict:
    idx = base["combo_equity"].index
    hedge_weight = hedge["weight"].reindex(idx).fillna(0.0).astype(float)
    hedge_pnl = hedge["equity"].reindex(idx).ffill().bfill().diff().fillna(0.0)
    combo_equity = (base["combo_equity"] + hedge_pnl.cumsum()).astype(float)
    gross_exposure = (base["combo_exposure"] + hedge_weight).astype(float)
    net_exposure = (base["net_exposure"] - hedge_weight).clip(lower=0.0).astype(float)
    metrics = extended_metrics({"combo_equity": combo_equity, "combo_metrics": compute_metrics(combo_equity, gross_exposure)})
    out = dict(base)
    out.update(
        {
            "combo_equity": combo_equity,
            "combo_exposure": gross_exposure,
            "net_exposure": net_exposure,
            "hedge_weight": hedge_weight,
            "metrics": metrics,
            "path": path_bundle(combo_equity),
            "avg_total_exposure_pct": float(gross_exposure.mean() * 100.0),
            "peak_total_exposure_pct": float(gross_exposure.max() * 100.0),
            "avg_net_exposure_pct": float(net_exposure.mean() * 100.0),
            "peak_net_exposure_pct": float(net_exposure.max() * 100.0),
            "hedge_active_ratio_pct": float((hedge_weight > 1e-12).mean() * 100.0),
        }
    )
    return out


def row_for(scenario: str, candidate: str, result: Dict, baseline: Dict, reference: Dict, trigger_ratio: float = 0.0) -> Dict:
    m = result["metrics"]
    b = baseline["metrics"]
    r = reference["metrics"]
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
        "avg_gross_exp_pct": float(result["avg_total_exposure_pct"]),
        "peak_gross_exp_pct": float(result["peak_total_exposure_pct"]),
        "avg_net_exp_pct": float(result["avg_net_exposure_pct"]),
        "peak_net_exp_pct": float(result["peak_net_exposure_pct"]),
        "peak_s1_exp_pct": float(result["peak_s1_exposure_pct"]),
        "hedge_active_ratio_pct": float(result.get("hedge_active_ratio_pct", 0.0)),
        "trigger_ratio_pct": float(trigger_ratio * 100.0),
        "d_return_vs_budget_pct": float(m["TotalReturn_pct"] - b["TotalReturn_pct"]),
        "d_calmar_vs_budget": float(m["Calmar"] - b["Calmar"]),
        "d_maxdd_vs_budget_improve_pct": float(abs(b["MaxDD_pct"]) - abs(m["MaxDD_pct"])),
        "d_return_vs_ref_pct": float(m["TotalReturn_pct"] - r["TotalReturn_pct"]),
        "d_calmar_vs_ref": float(m["Calmar"] - r["Calmar"]),
        "d_maxdd_vs_ref_improve_pct": float(abs(r["MaxDD_pct"]) - abs(m["MaxDD_pct"])),
    }


def slice_metrics(result: Dict, start: pd.Timestamp) -> Dict:
    eq = result["combo_equity"][result["combo_equity"].index >= start]
    ex = result["combo_exposure"][result["combo_exposure"].index >= start]
    if len(eq) < 50:
        return {}
    return extended_metrics({"combo_equity": eq, "combo_metrics": compute_metrics(eq, ex)})


def oos_rows(default_results: Dict[str, Dict], budget: Dict, attack: Dict) -> pd.DataFrame:
    rows: List[Dict] = []
    for label, start in [
        ("wf_2023_plus", pd.Timestamp("2023-01-01", tz="UTC")),
        ("wf_2025_plus", pd.Timestamp("2025-01-01", tz="UTC")),
    ]:
        b = slice_metrics(budget, start)
        a = slice_metrics(attack, start)
        for key, result in default_results.items():
            if key in {"budget_baseline"}:
                continue
            c = slice_metrics(result, start)
            ref = a if key.startswith("phase14") or "guard" in key else b
            rows.append(
                {
                    "split": label,
                    "candidate": key,
                    "d_return_vs_budget_pct": float(c["TotalReturn_pct"] - b["TotalReturn_pct"]),
                    "d_calmar_vs_budget": float(c["Calmar"] - b["Calmar"]),
                    "d_maxdd_vs_budget_improve_pct": float(abs(b["MaxDD_pct"]) - abs(c["MaxDD_pct"])),
                    "d_return_vs_reference_pct": float(c["TotalReturn_pct"] - ref["TotalReturn_pct"]),
                    "d_calmar_vs_reference": float(c["Calmar"] - ref["Calmar"]),
                    "d_maxdd_vs_reference_improve_pct": float(abs(ref["MaxDD_pct"]) - abs(c["MaxDD_pct"])),
                }
            )
    return pd.DataFrame(rows)


def period_rows(default_results: Dict[str, Dict], periods: Iterable[tuple[str, pd.Timestamp, pd.Timestamp]]) -> pd.DataFrame:
    rows: List[Dict] = []
    budget = default_results["budget_baseline"]
    attack = default_results["phase14_s1_150_residual"]
    for label, start, end in periods:
        b_eq = budget["combo_equity"].loc[start:end]
        a_eq = attack["combo_equity"].loc[start:end]
        b_ret = b_eq.iloc[-1] / b_eq.iloc[0] - 1.0
        a_ret = a_eq.iloc[-1] / a_eq.iloc[0] - 1.0
        for key, result in default_results.items():
            eq = result["combo_equity"].loc[start:end]
            if len(eq) < 2:
                continue
            ret = eq.iloc[-1] / eq.iloc[0] - 1.0
            rows.append(
                {
                    "period": label,
                    "candidate": key,
                    "return_pct": float(ret * 100.0),
                    "d_return_vs_budget_pct": float((ret - b_ret) * 100.0),
                    "d_return_vs_attack_pct": float((ret - a_ret) * 100.0),
                }
            )
    return pd.DataFrame(rows)


def evaluate_scenario(
    df_5m: pd.DataFrame,
    df_4h: pd.DataFrame,
    phase_df: pd.DataFrame,
    features: pd.DataFrame,
    alex_df: pd.DataFrame,
    scenario: Dict,
) -> Dict:
    bundle = base_bundle(df_5m, df_4h, scenario)
    idx = bundle["index"]
    vcp_mult = build_vcp_multiplier(df_4h, bundle, features, scenario)
    budget = combine_budget(bundle)
    attack = combine_attack(bundle, phase_df, use_vcp_phase6_reducer=False, vcp_mult=vcp_mult)
    rows = [
        row_for(scenario["name"], "budget_baseline", budget, budget, budget),
        row_for(scenario["name"], "phase14_s1_150_residual", attack, budget, budget),
    ]
    results = {"budget_baseline": budget, "phase14_s1_150_residual": attack}
    commission_pct = float(scenario.get("formal_overrides", {}).get("commission_pct", 0.06))
    alex_active = {
        spec["key"]: alex_df.set_index("timestamp")[f"{spec['key']}_active"].reindex(idx).ffill().fillna(False).astype(bool)
        for spec in SIGNAL_SPECS
    }
    diagnostics = {
        spec["key"]: {
            "trigger_ratio_pct": float(
                alex_df.set_index("timestamp")[f"{spec['key']}_trigger"].reindex(idx).ffill().fillna(False).mean() * 100.0
            ),
            "active_ratio_pct": float(alex_active[spec["key"]].mean() * 100.0),
        }
        for spec in SIGNAL_SPECS
    }
    for spec in CANDIDATES[1:]:
        active = alex_active[spec["signal"]]
        if spec["kind"] == "attack_guard":
            result = combine_attack(
                bundle,
                phase_df,
                guard=active,
                guard_attack_cap=float(spec["guard_attack_cap"]),
                use_vcp_phase6_reducer=False,
                vcp_mult=vcp_mult,
            )
            ref = attack
        elif spec["kind"] == "core_hedge_budget":
            hedge = simulate_core_hedge(
                df_4h,
                idx,
                active,
                budget["effective_core_weight"],
                float(spec["hedge_ratio"]),
                commission_pct,
            )
            result = add_core_hedge(budget, hedge)
            ref = budget
        elif spec["kind"] == "attack_guard_hedge":
            guarded = combine_attack(
                bundle,
                phase_df,
                guard=active,
                guard_attack_cap=float(spec["guard_attack_cap"]),
                use_vcp_phase6_reducer=False,
                vcp_mult=vcp_mult,
            )
            hedge = simulate_core_hedge(
                df_4h,
                idx,
                active,
                guarded["effective_core_weight"],
                float(spec["hedge_ratio"]),
                commission_pct,
            )
            result = add_core_hedge(guarded, hedge)
            ref = attack
        else:
            continue
        results[spec["key"]] = result
        rows.append(row_for(scenario["name"], spec["key"], result, budget, ref, float(active.mean())))
    return {"rows": rows, "results": results, "diagnostics": diagnostics}


def write_report(summary: pd.DataFrame, oos: pd.DataFrame, periods: pd.DataFrame, diagnostics: Dict) -> None:
    lines = [
        "# Alex Buy-Climax First-Pass Screen",
        "",
        "- Scope: independent research only; locked mainline is unchanged.",
        "- Alex signal is approximated on 4h bars as: parabolic run-up, stretched distance from EMA/ATR, then first weak red close.",
        "- Two integrations are tested:",
        "  - reduce Phase 1/4 S1 1.5x attack during the guard window",
        "  - add Core hedge shorts only when Core is long, so no naked short is allowed",
        "",
        "## Signal Coverage",
        "",
        "| Signal | Trigger% | Active% |",
        "| --- | ---: | ---: |",
    ]
    for key, info in diagnostics.items():
        lines.append(f"| {key} | {info['trigger_ratio_pct']:.2f} | {info['active_ratio_pct']:.2f} |")

    order = ["budget_baseline"] + [c["key"] for c in CANDIDATES]
    lines.extend(
        [
            "",
            "## Scenario Readout",
            "",
            "| Scenario | Candidate | Return% | Calmar | MaxDD% | PeakGross% | PeakNet% | PeakS1% | HedgeActive% | dRet vs Budget | dCalmar vs Ref | dMaxDD vs Ref |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for scenario in ["default", "stress", "harsh_friction"]:
        for key in order:
            row = summary[(summary["scenario"] == scenario) & (summary["candidate"] == key)]
            if row.empty:
                continue
            r = row.iloc[0]
            lines.append(
                f"| {scenario} | {key} | {r['return_pct']:.2f} | {r['calmar']:.3f} | {r['maxdd_pct']:.2f} | "
                f"{r['peak_gross_exp_pct']:.2f} | {r['peak_net_exp_pct']:.2f} | {r['peak_s1_exp_pct']:.2f} | "
                f"{r['hedge_active_ratio_pct']:.2f} | {r['d_return_vs_budget_pct']:+.2f}pp | "
                f"{r['d_calmar_vs_ref']:+.3f} | {r['d_maxdd_vs_ref_improve_pct']:+.2f}pp |"
            )

    lines.extend(["", "## Freeze-Date OOS", "", "| Split | Candidate | dRet vs Budget | dCalmar vs Budget | dMaxDD vs Budget | dRet vs Ref | dCalmar vs Ref | dMaxDD vs Ref |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for _, r in oos.iterrows():
        lines.append(
            f"| {r['split']} | {r['candidate']} | {r['d_return_vs_budget_pct']:+.2f}pp | "
            f"{r['d_calmar_vs_budget']:+.3f} | {r['d_maxdd_vs_budget_improve_pct']:+.2f}pp | "
            f"{r['d_return_vs_reference_pct']:+.2f}pp | {r['d_calmar_vs_reference']:+.3f} | "
            f"{r['d_maxdd_vs_reference_improve_pct']:+.2f}pp |"
        )

    lines.extend(["", "## Focus Period Returns", "", "| Period | Candidate | Return% | dRet vs Budget | dRet vs Attack |", "| --- | --- | ---: | ---: | ---: |"])
    show = periods[periods["candidate"].isin(["budget_baseline", "phase14_s1_150_residual", "alex_mod_guard100", "alex_mod_corehedge050", "alex_mod_guard100_corehedge050"])]
    for _, r in show.iterrows():
        lines.append(
            f"| {r['period']} | {r['candidate']} | {r['return_pct']:.2f} | "
            f"{r['d_return_vs_budget_pct']:+.2f}pp | {r['d_return_vs_attack_pct']:+.2f}pp |"
        )

    lines.extend(
        [
            "",
            "## Readout",
            "",
            "- Guard rows should be judged primarily against `phase14_s1_150_residual`, because they try to fix the known S1 1.5x pain point.",
            "- Core hedge rows should be judged against `budget_baseline`, because they test whether Alex can add scientific short hedging to the current mainline.",
            "- Gross exposure includes the hedge leg; net exposure subtracts it because the hedge is only allowed while Core is long.",
        ]
    )
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    df_5m, df_4h = load_canonical_market_data()
    df_5m = ensure_datetime(df_5m)
    df_4h = ensure_datetime(df_4h)
    phase_df = build_phase_classifier(df_4h)
    features = build_christian_vcp_features(df_4h)
    alex_df = build_alex_buy_climax_signals(df_4h)

    all_rows: List[Dict] = []
    scenario_results: Dict[str, Dict] = {}
    diagnostics_default: Dict = {}
    for scenario in SCENARIOS:
        evaluated = evaluate_scenario(df_5m, df_4h, phase_df, features, alex_df, scenario)
        all_rows.extend(evaluated["rows"])
        scenario_results[scenario["name"]] = evaluated["results"]
        if scenario["name"] == "default":
            diagnostics_default = evaluated["diagnostics"]

    summary = pd.DataFrame(all_rows)
    default_results = scenario_results["default"]
    oos = oos_rows(default_results, default_results["budget_baseline"], default_results["phase14_s1_150_residual"])
    periods = period_rows(
        default_results,
        [
            ("2024_climax_to_trough", pd.Timestamp("2024-03-13 16:00:00", tz="UTC"), pd.Timestamp("2024-10-10 16:00:00", tz="UTC")),
            ("2024_recovery_window", pd.Timestamp("2024-10-10 16:00:00", tz="UTC"), pd.Timestamp("2024-11-11 20:00:00", tz="UTC")),
        ],
    )

    summary.to_csv(SUMMARY_CSV, index=False)
    oos.to_csv(OOS_CSV, index=False)
    periods.to_csv(PERIOD_CSV, index=False)
    OUT_JSON.write_text(
        json.dumps(
            {
                "summary": summary.to_dict("records"),
                "oos": oos.to_dict("records"),
                "periods": periods.to_dict("records"),
                "diagnostics": diagnostics_default,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_report(summary, oos, periods, diagnostics_default)
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
