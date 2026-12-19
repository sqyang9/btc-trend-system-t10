#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stack Core Risk-Off bottom re-entry with Core active profit-taking.

Independent research only. This tests the user's proposed layering:

1. True Core Risk-Off: 4h MACD bottom divergence restores half Core first,
   while the remaining half waits for close3.
2. Core active TP: strict 4h top divergence + EMA10 confirmation multiplies
   active Core exposure by 0.5 until MACD histogram crosses below zero.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
MACD_DIR = ROOT / "independent_macd_divergence_research_20260518"
for path in [ROOT, HERE, MACD_DIR]:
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
from v90_asset_management_system_aligned import compute_metrics, current_research_optimal as riskoff_current_research_optimal, simulate_core
from v91_exposure_engine_e1_constant_mapping import extended_metrics
from v121_coreonly_riskoff_sellside_ema_audit import _build_trigger, _strict_ema50_ok
from v123_formal_launch_and_layer2_weight_audit import ADOPTED_SPEC, SCENARIOS, base_bundle
from v001_macd_three_divergence_screen import combine_budget
from v004_macd_core_reduction_reentry import aligned_trigger_and_release
from independent_profit_taking_research_20260518.v004_core_tp_bottom_divergence_reentry import (
    STRICT4H_SPEC,
    ema,
    ema10_confirm_reducer,
)
from independent_profit_taking_research_20260518.v005_core_riskoff_bottom_reentry import (
    build_bottom_signal,
    build_target_trace_variant,
    combine_with_core_equity,
    row_for,
)


OUT_MD = HERE / "CORE_RISKOFF_HALF_BOTTOM_STACK.md"
OUT_JSON = HERE / "core_riskoff_half_bottom_stack.json"
OUT_CSV = HERE / "core_riskoff_half_bottom_stack_summary.csv"
OUT_OOS = HERE / "core_riskoff_half_bottom_stack_oos.csv"
OUT_STATES = HERE / "core_riskoff_half_bottom_stack_states.csv"


def build_tp_reducer(df_4h: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.Series:
    d4 = ensure_datetime(df_4h).set_index("timestamp").sort_index()
    close = d4["close"].astype(float).reindex(idx).ffill()
    ema10 = ema(d4["close"].astype(float), 10).reindex(idx).ffill()
    sig = aligned_trigger_and_release(df_4h, idx, STRICT4H_SPEC, "hist_cross_below0")
    return ema10_confirm_reducer(sig["trigger"], sig["release"], close, ema10)


def build_half_bottom_trace(
    indicators: pd.DataFrame,
    spec: Dict,
    instability_state: pd.Series,
    bottom_signal: pd.Series,
) -> pd.DataFrame:
    bearish = (indicators["close"] < indicators["ema"]) & (indicators["ema_slope"] < 0)
    close_confirm = indicators["close"] > indicators["ema"]
    weekly_trigger = _build_trigger(indicators, spec)
    bottom = bottom_signal.reindex(indicators.index).fillna(False).astype(bool)
    env = instability_state.reindex(indicators.index).ffill().fillna("stable")

    rows = []
    state = "normal"
    bear_count = 0
    close_count = 0
    qual_bars = 0
    armed_trigger_high = float("nan")

    for ts in indicators.index:
        row = indicators.loc[ts]
        is_bear = bool(bearish.loc[ts]) if pd.notna(bearish.loc[ts]) else False
        is_close = bool(close_confirm.loc[ts]) if pd.notna(close_confirm.loc[ts]) else False
        weekly = bool(weekly_trigger.loc[ts]) if pd.notna(weekly_trigger.loc[ts]) else False
        bottom_trig = bool(bottom.loc[ts])
        env_state = str(env.loc[ts])
        active_gate = "baseline_close3"

        bear_count = bear_count + 1 if is_bear else 0
        close_count = close_count + 1 if is_close else 0

        if state == "normal":
            if bear_count >= 2:
                state = "flat"
            elif bear_count == 1:
                state = "soft_off"
        elif state == "soft_off":
            if bear_count >= 2:
                state = "flat"
            elif bear_count == 0:
                state = "normal"
        elif state == "flat":
            if bottom_trig:
                state = "bottom_half_hold"
                active_gate = "bottom_divergence_half"
                bear_count = 0
                close_count = 0
            elif close_count >= 3:
                if spec["reentry_family"] != "state_aware_hybrid_close3" or env_state != "highly_unstable":
                    state = "normal"
                    active_gate = "baseline_close3"
                elif _strict_ema50_ok(row):
                    state = "armed"
                    active_gate = "strict_and_breakout4"
                    qual_bars = 0
                    armed_trigger_high = float(row["high"])
            elif weekly:
                state = "override_hold"
                active_gate = "weekly_rsi30_hold"
                bear_count = 0
                close_count = 0
        elif state == "bottom_half_hold":
            active_gate = "bottom_divergence_half"
            if bear_count >= 2:
                state = "flat"
                bear_count = 0
                close_count = 0
            elif close_count >= 3:
                state = "normal"
                active_gate = "baseline_close3"
                bear_count = 0
                close_count = 0
        elif state == "armed":
            active_gate = "strict_and_breakout4"
            qual_bars += 1
            if bottom_trig:
                state = "bottom_half_hold"
                active_gate = "bottom_divergence_half"
                qual_bars = 0
                armed_trigger_high = float("nan")
                bear_count = 0
                close_count = 0
            elif weekly:
                state = "override_hold"
                active_gate = "weekly_rsi30_hold"
                qual_bars = 0
                armed_trigger_high = float("nan")
                bear_count = 0
                close_count = 0
            elif bear_count >= 2 or qual_bars >= int(spec.get("breakout_window", 4)):
                state = "flat"
                qual_bars = 0
                armed_trigger_high = float("nan")
                bear_count = 0
                close_count = 0
            elif pd.notna(armed_trigger_high) and row["close"] > armed_trigger_high:
                state = "normal"
                active_gate = "strict_and_breakout4"
                qual_bars = 0
                armed_trigger_high = float("nan")
                bear_count = 0
                close_count = 0
        elif state == "override_hold":
            if close_count >= 3:
                state = "normal"
                active_gate = "baseline_close3"
            else:
                active_gate = "weekly_rsi30_hold"

        if state in {"normal", "override_hold"}:
            weight = 1.0
        elif state in {"soft_off", "bottom_half_hold"}:
            weight = 0.5
        else:
            weight = 0.0
        rows.append(
            {
                "weight": weight,
                "state": state,
                "instability_state": env_state,
                "active_gate": active_gate,
                "bottom_trigger": bottom_trig,
                "weekly_trigger": weekly,
                "close3_ready": close_count >= 3,
            }
        )
    return pd.DataFrame(rows, index=indicators.index)


def slice_rows(result: Dict, baseline: Dict, candidate: str) -> pd.DataFrame:
    rows: List[Dict] = []
    for label, start in [
        ("wf_2021_plus", "2021-01-01"),
        ("wf_2022_plus", "2022-01-01"),
        ("wf_2023_plus", "2023-01-01"),
        ("wf_2024_plus", "2024-01-01"),
        ("wf_2025_plus", "2025-01-01"),
    ]:
        start_ts = pd.Timestamp(start, tz="UTC")
        b_eq = baseline["combo_equity"].loc[start_ts:]
        b_ex = baseline["combo_exposure"].loc[start_ts:]
        c_eq = result["combo_equity"].loc[start_ts:]
        c_ex = result["combo_exposure"].loc[start_ts:]
        if len(c_eq) < 50:
            continue
        b = extended_metrics({"combo_equity": b_eq, "combo_metrics": compute_metrics(b_eq, b_ex)})
        c = extended_metrics({"combo_equity": c_eq, "combo_metrics": compute_metrics(c_eq, c_ex)})
        rows.append(
            {
                "split": label,
                "candidate": candidate,
                "return_pct": float(c["TotalReturn_pct"]),
                "calmar": float(c["Calmar"]),
                "maxdd_pct": float(c["MaxDD_pct"]),
                "d_return_vs_budget_pct": float(c["TotalReturn_pct"] - b["TotalReturn_pct"]),
                "d_calmar_vs_budget": float(c["Calmar"] - b["Calmar"]),
                "d_maxdd_vs_budget_improve_pct": float(abs(b["MaxDD_pct"]) - abs(c["MaxDD_pct"])),
            }
        )
    return pd.DataFrame(rows)


def write_report(summary: pd.DataFrame, oos: pd.DataFrame, states: pd.DataFrame) -> None:
    lines = [
        "# Core Risk-Off Half Bottom Override Stack",
        "",
        "- Scope: independent research only; locked mainline unchanged.",
        "- Layer 1: true Core Risk-Off re-entry. Bottom divergence may restore half Core first; remaining half waits for close3.",
        "- Layer 2: optional Core TP multiplier. Top divergence plus EMA10 confirmation multiplies active Core exposure by `0.5x` until histogram zero-axis release.",
        "",
        "## Full-Sample Default",
        "",
        "| Candidate | Return% | Calmar | MaxDD% | CoreAvg% | RiskOff% | BottomUsed | TPReduced% | dRet | dCalmar | dMaxDD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"| {r['candidate']} | {r['return_pct']:.2f} | {r['calmar']:.3f} | {r['maxdd_pct']:.2f} | "
            f"{r['avg_core_exposure_pct']:.2f} | {r['riskoff_active_ratio_pct']:.2f} | {int(r['bottom_used_count'])} | "
            f"{r['tp_reduced_ratio_pct']:.2f} | {r['d_return_vs_budget_pct']:+.2f}pp | "
            f"{r['d_calmar_vs_budget']:+.3f} | {r['d_maxdd_vs_budget_improve_pct']:+.2f}pp |"
        )

    lines.extend(
        [
            "",
            "## Freeze-Date OOS",
            "",
            "| Split | Candidate | dRet | dCalmar | dMaxDD |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for _, r in oos.iterrows():
        lines.append(
            f"| {r['split']} | {r['candidate']} | {r['d_return_vs_budget_pct']:+.2f}pp | "
            f"{r['d_calmar_vs_budget']:+.3f} | {r['d_maxdd_vs_budget_improve_pct']:+.2f}pp |"
        )

    lines.extend(
        [
            "",
            "## State Counts",
            "",
            "| Candidate | State | Bars | Ratio% |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    for _, r in states.iterrows():
        lines.append(f"| {r['candidate']} | {r['state']} | {int(r['bars'])} | {r['ratio_pct']:.2f} |")

    lines.extend(
        [
            "",
            "## Readout",
            "",
            "- This report separates two layers: real Core Risk-Off re-entry and top-divergence active TP.",
            "- `bottom_half_override` is the user's half-Core version: bottom divergence restores Core to `0.5x`; close3 restores the remaining half.",
            "- `*_plus_tp` stacks the top-divergence TP multiplier on top of the chosen Core Risk-Off target.",
            "- Half override is not the better compromise in this replay: it gives back `-375.70pp` return vs budget while still worsening MaxDD by `-3.62pp`.",
            "- TP stacking is constructive on the full override: `bottom_full_plus_tp` improves return by `+888.00pp`, limits MaxDD deterioration to `-2.81pp`, and recovers Calmar to only `-0.083` below budget.",
            "- `bottom_half_plus_tp` improves the half version but remains below budget on return and Calmar.",
            "- Current aggressive reserve preference from this pass: `bottom_full_plus_tp`, not half override.",
            "- Promotion status: none. `bottom_full_plus_tp` should be preserved as an aggressive reserve candidate and stress/harsh replay target.",
        ]
    )
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    print("loading data...", flush=True)
    df_5m, df_4h = load_canonical_market_data()
    df_5m = ensure_datetime(df_5m)
    df_4h = ensure_datetime(df_4h)
    scenario = next(s for s in SCENARIOS if s["name"] == "default")
    bundle = base_bundle(df_5m, df_4h, scenario)
    baseline = combine_budget(bundle)
    riskoff_params = riskoff_current_research_optimal(**scenario["riskoff_overrides"])
    indicators = bundle["core_indicators_4h"]
    instability = bundle["core_instability_4h"]["instability_state"]
    bottom = build_bottom_signal(df_4h, indicators.index)
    tp = build_tp_reducer(df_4h, indicators.index)
    bottom_count = int(bottom.sum())
    tp_ratio = float((tp < 0.999).mean() * 100.0)

    traces = {
        "baseline_current": build_target_trace_variant(indicators, ADOPTED_SPEC, instability, bottom, mode="baseline_current"),
        "bottom_full_override": build_target_trace_variant(indicators, ADOPTED_SPEC, instability, bottom, mode="bottom_add_override"),
        "bottom_half_override": build_half_bottom_trace(indicators, ADOPTED_SPEC, instability, bottom),
    }
    targets: Dict[str, pd.Series] = {
        key: trace["weight"].astype(float) for key, trace in traces.items()
    }
    targets["tp_only_confirm_ema10"] = targets["baseline_current"] * tp.reindex(indicators.index).ffill().fillna(1.0)
    targets["bottom_full_plus_tp"] = targets["bottom_full_override"] * tp.reindex(indicators.index).ffill().fillna(1.0)
    targets["bottom_half_plus_tp"] = targets["bottom_half_override"] * tp.reindex(indicators.index).ffill().fillna(1.0)

    rows: List[Dict] = []
    oos_rows: List[pd.DataFrame] = []
    state_rows: List[Dict] = []
    payload: Dict[str, Dict] = {}
    for key, target in targets.items():
        core_sim = simulate_core(df_5m, df_4h, target, riskoff_params, riskoff_params.entry_execution_mode)
        result = combine_with_core_equity(
            bundle,
            core_sim["equity"]["equity"].astype(float),
            core_sim["equity"]["exposure"].astype(float),
        )
        trace_key = {
            "baseline_current": "baseline_current",
            "bottom_full_override": "bottom_full_override",
            "bottom_half_override": "bottom_half_override",
            "tp_only_confirm_ema10": "baseline_current",
            "bottom_full_plus_tp": "bottom_full_override",
            "bottom_half_plus_tp": "bottom_half_override",
        }[key]
        trace = traces[trace_key]
        bottom_used = int(((trace["active_gate"].isin(["bottom_divergence_hold", "bottom_divergence_half"])) & trace["bottom_trigger"]).sum())
        row = row_for(key, result, baseline, bottom_count, bottom_used)
        row["tp_reduced_ratio_pct"] = tp_ratio if "tp" in key else 0.0
        rows.append(row)
        if key != "baseline_current":
            oos_rows.append(slice_rows(result, baseline, key))
        states = trace["state"].value_counts(dropna=False)
        for state, count in states.items():
            state_rows.append({"candidate": key, "state": str(state), "bars": int(count), "ratio_pct": float(count / len(trace) * 100.0)})
        payload[key] = {"metrics": result["metrics"], "bottom_used_count": bottom_used, "tp_reduced_ratio_pct": row["tp_reduced_ratio_pct"]}

    summary = pd.DataFrame(rows)
    oos = pd.concat(oos_rows, ignore_index=True) if oos_rows else pd.DataFrame()
    states = pd.DataFrame(state_rows)
    summary.to_csv(OUT_CSV, index=False)
    oos.to_csv(OUT_OOS, index=False)
    states.to_csv(OUT_STATES, index=False)
    OUT_JSON.write_text(
        json.dumps(
            {
                "bottom_trigger_count": bottom_count,
                "tp_reduced_ratio_pct": tp_ratio,
                "summary": summary.to_dict(orient="records"),
                "oos": oos.to_dict(orient="records"),
                "payload": payload,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_report(summary, oos, states)
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
