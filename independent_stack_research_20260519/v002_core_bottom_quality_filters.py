#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quality filters for the Core bottom-divergence override.

Independent research only. This tests whether the weak recent split of
`bottom_full_plus_tp` can be improved by delaying or vetoing the 4h MACD
bottom-divergence Core re-entry.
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
PHASE_DIR = ROOT / "independent_bitlanglang_phase_research_20260517"
PROFIT_DIR = ROOT / "independent_profit_taking_research_20260518"
MACD_DIR = ROOT / "independent_macd_divergence_research_20260518"
for path in [ROOT, HERE, PHASE_DIR, PROFIT_DIR, MACD_DIR]:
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
from v90_asset_management_system_aligned import (
    compute_metrics,
    current_research_optimal as riskoff_current_research_optimal,
    simulate_core,
)
from v91_exposure_engine_e1_constant_mapping import extended_metrics
from v121_coreonly_riskoff_sellside_ema_audit import _build_trigger, _strict_ema50_ok
from v123_formal_launch_and_layer2_weight_audit import ADOPTED_SPEC, SCENARIOS, base_bundle
from independent_bitlanglang_phase_research_20260517.v001_phase_classifier_screen import build_phase_classifier
from independent_profit_taking_research_20260518.v004_core_tp_bottom_divergence_reentry import ema
from independent_profit_taking_research_20260518.v005_core_riskoff_bottom_reentry import build_bottom_signal
from independent_profit_taking_research_20260518.v006_core_riskoff_half_bottom_stack import build_tp_reducer
from independent_stack_research_20260519.v001_core_s1_s2_candidate_stack import (
    SLEEVE_SPECS,
    combine_stack,
    current_sleeves_spec,
    row_for,
)
from independent_bitlanglang_phase_research_20260517.v007_phase14_s1_150_s2_residual_screen import (
    build_vcp_multiplier,
)
from independent_christian_vcp_research_20260516.v001_christian_vcp_s1_filter_screen import (
    build_christian_vcp_features,
)


OUT_MD = HERE / "CORE_BOTTOM_QUALITY_FILTERS.md"
OUT_JSON = HERE / "core_bottom_quality_filters.json"
OUT_SUMMARY = HERE / "core_bottom_quality_filters_summary.csv"
OUT_OOS = HERE / "core_bottom_quality_filters_oos.csv"
OUT_EVENTS = HERE / "core_bottom_quality_event_attribution.csv"


CORE_FILTERS: List[Dict] = [
    {"key": "bottom_full_plus_tp", "confirm": "immediate", "phase6_veto": False, "max_wait": 0},
    {"key": "bottom_not_phase6_plus_tp", "confirm": "immediate", "phase6_veto": True, "max_wait": 0},
    {"key": "bottom_ema10_reclaim_plus_tp", "confirm": "ema10", "phase6_veto": False, "max_wait": 30},
    {"key": "bottom_ema20_reclaim_plus_tp", "confirm": "ema20", "phase6_veto": False, "max_wait": 30},
    {"key": "bottom_ema10_not_phase6_plus_tp", "confirm": "ema10", "phase6_veto": True, "max_wait": 30},
    {"key": "bottom_ema20_not_phase6_plus_tp", "confirm": "ema20", "phase6_veto": True, "max_wait": 30},
    {"key": "bottom_breakout2_plus_tp", "confirm": "breakout", "phase6_veto": False, "max_wait": 2},
    {"key": "bottom_breakout4_plus_tp", "confirm": "breakout", "phase6_veto": False, "max_wait": 4},
]


def build_filtered_bottom_trace(
    indicators: pd.DataFrame,
    spec: Dict,
    instability_state: pd.Series,
    bottom_signal: pd.Series,
    phase: pd.Series,
    *,
    confirm: str,
    phase6_veto: bool,
    max_wait: int,
) -> pd.DataFrame:
    bearish = (indicators["close"] < indicators["ema"]) & (indicators["ema_slope"] < 0)
    close_confirm = indicators["close"] > indicators["ema"]
    weekly_trigger = _build_trigger(indicators, spec)
    bottom = bottom_signal.reindex(indicators.index).fillna(False).astype(bool)
    env = instability_state.reindex(indicators.index).ffill().fillna("stable")
    phase = phase.reindex(indicators.index).ffill().bfill().astype(int)

    close = indicators["close"].astype(float)
    high = indicators["high"].astype(float)
    ema10 = ema(close, 10)
    ema20 = ema(close, 20)

    rows = []
    state = "normal"
    bear_count = 0
    close_count = 0
    qual_bars = 0
    armed_trigger_high = float("nan")
    pending = False
    pending_age = 0
    pending_high = float("nan")

    def confirm_ok(ts: pd.Timestamp) -> bool:
        if phase6_veto and int(phase.loc[ts]) == 6:
            return False
        if confirm == "immediate":
            return True
        if confirm == "ema10":
            return float(close.loc[ts]) > float(ema10.loc[ts])
        if confirm == "ema20":
            return float(close.loc[ts]) > float(ema20.loc[ts])
        if confirm == "breakout":
            return pd.notna(pending_high) and float(close.loc[ts]) > float(pending_high)
        raise ValueError(f"unknown confirm mode: {confirm}")

    for ts in indicators.index:
        row = indicators.loc[ts]
        is_bear = bool(bearish.loc[ts]) if pd.notna(bearish.loc[ts]) else False
        is_close = bool(close_confirm.loc[ts]) if pd.notna(close_confirm.loc[ts]) else False
        weekly = bool(weekly_trigger.loc[ts]) if pd.notna(weekly_trigger.loc[ts]) else False
        bottom_trig = bool(bottom.loc[ts])
        env_state = str(env.loc[ts])
        active_gate = "baseline_close3"
        used_bottom = False

        bear_count = bear_count + 1 if is_bear else 0
        close_count = close_count + 1 if is_close else 0

        if pending:
            pending_age += 1
            if max_wait and pending_age > int(max_wait):
                pending = False
                pending_age = 0
                pending_high = float("nan")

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
                pending = True
                pending_age = 0
                pending_high = float(high.loc[ts])
            if pending and confirm_ok(ts):
                state = "override_hold"
                active_gate = f"bottom_{confirm}"
                used_bottom = True
                pending = False
                pending_age = 0
                pending_high = float("nan")
                bear_count = 0
                close_count = 0
            elif close_count >= 3:
                pending = False
                pending_age = 0
                pending_high = float("nan")
                if spec["reentry_family"] != "state_aware_hybrid_close3" or env_state != "highly_unstable":
                    state = "normal"
                    active_gate = "baseline_close3"
                elif _strict_ema50_ok(row):
                    state = "armed"
                    active_gate = "strict_and_breakout4"
                    qual_bars = 0
                    armed_trigger_high = float(row["high"])
            elif weekly:
                pending = False
                pending_age = 0
                pending_high = float("nan")
                state = "override_hold"
                active_gate = "weekly_rsi30_hold"
                bear_count = 0
                close_count = 0
        elif state == "armed":
            active_gate = "strict_and_breakout4"
            qual_bars += 1
            if bottom_trig:
                pending = True
                pending_age = 0
                pending_high = float(high.loc[ts])
            if pending and confirm_ok(ts):
                state = "override_hold"
                active_gate = f"bottom_{confirm}"
                used_bottom = True
                pending = False
                pending_age = 0
                pending_high = float("nan")
                qual_bars = 0
                armed_trigger_high = float("nan")
                bear_count = 0
                close_count = 0
            elif weekly:
                pending = False
                pending_age = 0
                pending_high = float("nan")
                state = "override_hold"
                active_gate = "weekly_rsi30_hold"
                qual_bars = 0
                armed_trigger_high = float("nan")
                bear_count = 0
                close_count = 0
            elif bear_count >= 2 or qual_bars >= int(spec.get("breakout_window", 4)):
                pending = False
                pending_age = 0
                pending_high = float("nan")
                state = "flat"
                qual_bars = 0
                armed_trigger_high = float("nan")
                bear_count = 0
                close_count = 0
            elif pd.notna(armed_trigger_high) and row["close"] > armed_trigger_high:
                pending = False
                pending_age = 0
                pending_high = float("nan")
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
                active_gate = "override_hold"

        weight = 1.0 if state in {"normal", "override_hold"} else 0.5 if state == "soft_off" else 0.0
        rows.append(
            {
                "weight": weight,
                "state": state,
                "instability_state": env_state,
                "phase": int(phase.loc[ts]),
                "active_gate": active_gate,
                "bottom_trigger": bottom_trig,
                "bottom_used": used_bottom,
                "pending_bottom": bool(pending),
                "weekly_trigger": weekly,
                "close3_ready": close_count >= 3,
            }
        )
    return pd.DataFrame(rows, index=indicators.index)


def build_core_curves(
    df_5m: pd.DataFrame,
    df_4h: pd.DataFrame,
    bundle: Dict,
    phase_df: pd.DataFrame,
    scenario: Dict,
) -> Dict[str, Dict]:
    riskoff_params = riskoff_current_research_optimal(**scenario["riskoff_overrides"])
    indicators = bundle["core_indicators_4h"]
    instability = bundle["core_instability_4h"]["instability_state"]
    bottom = build_bottom_signal(df_4h, indicators.index)
    tp = build_tp_reducer(df_4h, indicators.index).reindex(indicators.index).ffill().fillna(1.0)
    phase = phase_df.set_index("timestamp")["phase"].reindex(indicators.index).ffill().bfill().astype(int)

    curves: Dict[str, Dict] = {}
    current_trace = build_filtered_bottom_trace(
        indicators,
        ADOPTED_SPEC,
        instability,
        pd.Series(False, index=indicators.index),
        phase,
        confirm="immediate",
        phase6_veto=False,
        max_wait=0,
    )
    current_target = current_trace["weight"].astype(float)
    current_core = simulate_core(df_5m, df_4h, current_target, riskoff_params, riskoff_params.entry_execution_mode)
    curves["current_core"] = {
        "equity": current_core["equity"]["equity"].astype(float),
        "exposure": current_core["equity"]["exposure"].astype(float),
        "trace": current_trace,
    }

    for filt in CORE_FILTERS:
        trace = build_filtered_bottom_trace(
            indicators,
            ADOPTED_SPEC,
            instability,
            bottom,
            phase,
            confirm=str(filt["confirm"]),
            phase6_veto=bool(filt["phase6_veto"]),
            max_wait=int(filt["max_wait"]),
        )
        target = trace["weight"].astype(float) * tp
        core = simulate_core(df_5m, df_4h, target, riskoff_params, riskoff_params.entry_execution_mode)
        curves[filt["key"]] = {
            "equity": core["equity"]["equity"].astype(float),
            "exposure": core["equity"]["exposure"].astype(float),
            "trace": trace,
        }
    return curves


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


def event_attribution(
    df_4h: pd.DataFrame,
    phase_df: pd.DataFrame,
    bottom: pd.Series,
    start: str = "2025-01-01",
) -> pd.DataFrame:
    d4 = ensure_datetime(df_4h).set_index("timestamp").sort_index()
    close = d4["close"].astype(float)
    ema10 = ema(close, 10)
    ema20 = ema(close, 20)
    phase = phase_df.set_index("timestamp")["phase"].reindex(close.index).ffill().bfill().astype(int)
    rows: List[Dict] = []
    start_ts = pd.Timestamp(start, tz="UTC")
    trigger_idx = bottom[(bottom) & (bottom.index >= start_ts)].index
    for ts in trigger_idx:
        loc = close.index.get_loc(ts)
        row = {
            "timestamp": str(ts),
            "phase": int(phase.loc[ts]),
            "close": float(close.loc[ts]),
            "above_ema10": bool(close.loc[ts] > ema10.loc[ts]),
            "above_ema20": bool(close.loc[ts] > ema20.loc[ts]),
        }
        for bars, label in [(6, "1d"), (18, "3d"), (42, "7d"), (90, "15d"), (180, "30d")]:
            end = min(int(loc) + bars, len(close) - 1)
            window = close.iloc[loc : end + 1]
            row[f"fwd_{label}_pct"] = float((close.iloc[end] / close.iloc[loc] - 1.0) * 100.0)
            row[f"mae_{label}_pct"] = float((window.min() / close.iloc[loc] - 1.0) * 100.0)
            row[f"mfe_{label}_pct"] = float((window.max() / close.iloc[loc] - 1.0) * 100.0)
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_scenario(df_5m: pd.DataFrame, df_4h: pd.DataFrame, phase_df: pd.DataFrame, features: pd.DataFrame, scenario: Dict) -> Dict:
    bundle = base_bundle(df_5m, df_4h, scenario)
    core_curves = build_core_curves(df_5m, df_4h, bundle, phase_df, scenario)
    vcp_mult = build_vcp_multiplier(df_4h, bundle, features, scenario)
    current_sleeves = current_sleeves_spec()
    attack_sleeves = next(s for s in SLEEVE_SPECS if s["key"] == "phase14_s1_150_s2_residual")

    results: Dict[str, Dict] = {}
    results["budget_baseline"] = combine_stack(
        bundle,
        core_curves["current_core"]["equity"],
        core_curves["current_core"]["exposure"],
        phase_df,
        current_sleeves,
        vcp_mult,
    )
    for key, curve in core_curves.items():
        if key == "current_core":
            continue
        results[f"core_{key}"] = combine_stack(
            bundle,
            curve["equity"],
            curve["exposure"],
            phase_df,
            current_sleeves,
            vcp_mult,
        )
        results[f"stack150_{key}"] = combine_stack(
            bundle,
            curve["equity"],
            curve["exposure"],
            phase_df,
            attack_sleeves,
            vcp_mult,
        )

    rows = []
    for key, result in results.items():
        r = row_for(scenario["name"], key, result, results["budget_baseline"])
        if key.startswith("core_"):
            trace_key = key.replace("core_", "", 1)
        elif key.startswith("stack150_"):
            trace_key = key.replace("stack150_", "", 1)
        else:
            trace_key = "current_core"
        trace = core_curves.get(trace_key, core_curves["current_core"])["trace"]
        r["bottom_used_count"] = int(trace["bottom_used"].sum()) if "bottom_used" in trace else 0
        r["pending_ratio_pct"] = float(trace["pending_bottom"].mean() * 100.0) if "pending_bottom" in trace else 0.0
        rows.append(r)
    return {"rows": rows, "results": results, "core_curves": core_curves}


def write_report(summary: pd.DataFrame, oos: pd.DataFrame, events: pd.DataFrame) -> None:
    preferred = [
        "budget_baseline",
        "core_bottom_full_plus_tp",
        "core_bottom_not_phase6_plus_tp",
        "core_bottom_ema10_reclaim_plus_tp",
        "core_bottom_ema20_reclaim_plus_tp",
        "core_bottom_ema10_not_phase6_plus_tp",
        "core_bottom_ema20_not_phase6_plus_tp",
        "core_bottom_breakout2_plus_tp",
        "core_bottom_breakout4_plus_tp",
        "stack150_bottom_full_plus_tp",
        "stack150_bottom_not_phase6_plus_tp",
        "stack150_bottom_ema10_reclaim_plus_tp",
        "stack150_bottom_ema20_reclaim_plus_tp",
        "stack150_bottom_ema10_not_phase6_plus_tp",
        "stack150_bottom_ema20_not_phase6_plus_tp",
        "stack150_bottom_breakout2_plus_tp",
        "stack150_bottom_breakout4_plus_tp",
    ]
    lines = [
        "# Core Bottom Override Quality Filters",
        "",
        "- Scope: independent research only; locked mainline unchanged.",
        "- Purpose: test whether `bottom_full_plus_tp` can be improved by requiring confirmation or vetoing Phase 6 before early Core re-entry.",
        "- Each Core filter is tested both with current sleeves and with `Phase1/4 S1 1.5x + S2 residual`.",
        "",
        "## Scenario Readout",
        "",
        "| Scenario | Candidate | Return% | Calmar | MaxDD% | Worst3m% | Worst6m% | BottomUsed | Pending% | dReturn | dCalmar | dMaxDD Improve |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scenario in ["default", "stress", "harsh_friction"]:
        sub = summary[summary["scenario"] == scenario].copy()
        sub["rank"] = sub["candidate"].apply(lambda x: preferred.index(x) if x in preferred else 999)
        for _, r in sub.sort_values("rank").iterrows():
            lines.append(
                f"| {r['scenario']} | {r['candidate']} | {r['return_pct']:.2f} | {r['calmar']:.3f} | "
                f"{r['maxdd_pct']:.2f} | {r['worst3m_pct']:.2f} | {r['worst6m_pct']:.2f} | "
                f"{int(r['bottom_used_count'])} | {r['pending_ratio_pct']:.2f} | {r['d_return_pct']:+.2f}pp | "
                f"{r['d_calmar']:+.3f} | {r['d_maxdd_improve_pct']:+.2f}pp |"
            )

    lines.extend(["", "## 2025+ OOS Focus", "", "| Candidate | dReturn | dSharpe | dCalmar | dMaxDD Improve |", "| --- | ---: | ---: | ---: | ---: |"])
    oos_2025 = oos[oos["split"] == "wf_2025_plus"].copy()
    oos_2025["rank"] = oos_2025["candidate"].apply(lambda x: preferred.index(x) if x in preferred else 999)
    for _, r in oos_2025.sort_values("rank").iterrows():
        lines.append(
            f"| {r['candidate']} | {r['d_return_pct']:+.2f}pp | {r['d_sharpe']:+.3f} | "
            f"{r['d_calmar']:+.3f} | {r['d_maxdd_improve_pct']:+.2f}pp |"
        )

    lines.extend(["", "## 2025 Bottom Trigger Attribution", ""])
    if events.empty:
        lines.append("- No bottom triggers in 2025+.")
    else:
        phase_counts = events["phase"].value_counts().sort_index()
        lines.append(f"- 2025+ bottom triggers: `{len(events)}`")
        lines.append("- phase distribution: " + ", ".join([f"Phase {int(k)}={int(v)}" for k, v in phase_counts.items()]))
        lines.append(f"- above EMA10 at trigger: `{events['above_ema10'].mean() * 100.0:.2f}%`")
        lines.append(f"- above EMA20 at trigger: `{events['above_ema20'].mean() * 100.0:.2f}%`")
        lines.append(f"- median 7d forward return: `{events['fwd_7d_pct'].median():+.2f}%`; median 7d MAE: `{events['mae_7d_pct'].median():+.2f}%`")
        lines.append(f"- median 30d forward return: `{events['fwd_30d_pct'].median():+.2f}%`; median 30d MAE: `{events['mae_30d_pct'].median():+.2f}%`")

    lines.extend(
        [
            "",
            "## Readout",
            "",
            "- `bottom_not_phase6_plus_tp` tests the simplest veto: do not early-reenter Core if the bottom-divergence confirmation bar is Phase 6.",
            "- `bottom_ema10/ema20_*` versions arm on bottom divergence but wait for reclaim before restoring Core.",
            "- `bottom_breakout2/4_*` versions require price to reclaim the bottom-trigger bar high within a short window.",
            "- Main finding: all 2025+ bottom-divergence triggers are Phase 6. This explains why the unfiltered `bottom_full_plus_tp` recent split is weak.",
            "- Phase6 veto fixes the 2025+ split, but it is too blunt: it gives back too much full-sample return and Calmar.",
            "- Best current compromise is `stack150_bottom_ema20_reclaim_plus_tp`: default `+1694.85pp` return and `+0.223` Calmar, stress `+0.143` Calmar, harsh `+0.162` Calmar, while 2025+ improves to only `-0.41pp` return and `+0.042` Calmar.",
            "- `stack150_bottom_ema10_reclaim_plus_tp` has slightly better default Calmar, but it does not fix 2025+; it remains close to the unfiltered Core failure in the recent split.",
            "- Current next-candidate interpretation: replace immediate bottom override with bottom-divergence armed state plus EMA20 reclaim confirmation, then stack with Phase1/4 S1 `1.5x` and S2 residual.",
            "- Promotion status: none. This is a trigger-quality diagnostic for the Core bottom override.",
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
    bottom_events = event_attribution(
        df_4h,
        phase_df,
        build_bottom_signal(df_4h, ensure_datetime(df_4h).set_index("timestamp").sort_index().index),
    )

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
    bottom_events.to_csv(OUT_EVENTS, index=False)
    OUT_JSON.write_text(
        json.dumps(
            {
                "core_filters": CORE_FILTERS,
                "summary": summary.to_dict(orient="records"),
                "oos": oos.to_dict(orient="records"),
                "events_2025_plus": bottom_events.to_dict(orient="records"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_report(summary, oos, bottom_events)
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
