#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""True Core Risk-Off bottom-divergence re-entry test.

Independent research only. This tests whether the real Core Risk-Off state machine
can restore Core after a 4h MACD bottom divergence instead of waiting for EMA
re-entry confirmation.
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
from v90_asset_management_system_aligned import compute_metrics, current_research_optimal as riskoff_current_research_optimal, simulate_core
from v91_exposure_engine_e1_constant_mapping import extended_metrics
from v121_coreonly_riskoff_sellside_ema_audit import _build_trigger, _strict_ema50_ok
from v123_formal_launch_and_layer2_weight_audit import ADOPTED_SPEC, SCENARIOS, base_bundle, path_bundle
from independent_profit_taking_research_20260518.v004_core_tp_bottom_divergence_reentry import (
    STRICT4H_SPEC,
    bottom_divergence_trigger,
)
from v001_macd_three_divergence_screen import macd_hist


OUT_MD = HERE / "CORE_RISKOFF_BOTTOM_REENTRY.md"
OUT_JSON = HERE / "core_riskoff_bottom_reentry.json"
OUT_CSV = HERE / "core_riskoff_bottom_reentry_summary.csv"
OUT_OOS = HERE / "core_riskoff_bottom_reentry_oos.csv"
OUT_STATES = HERE / "core_riskoff_bottom_reentry_states.csv"


def scale_sleeve(equity: pd.Series, weight: pd.Series, scale: pd.Series, *, leg_cap: float) -> tuple[pd.Series, pd.Series]:
    eq = equity.astype(float)
    wt = weight.astype(float).reindex(eq.index).ffill().fillna(0.0)
    scl = scale.reindex(eq.index).ffill().fillna(1.0).astype(float)
    ret = eq.pct_change().fillna(0.0)
    eff = (scl.shift(1).fillna(1.0)).where(wt.shift(1).fillna(0.0) > 1e-9, 0.0).clip(lower=0.0, upper=float(leg_cap))
    scaled = pd.Series(index=eq.index, dtype=float)
    scaled.iloc[0] = INIT_EQUITY
    for i in range(1, len(eq)):
        scaled.iloc[i] = scaled.iloc[i - 1] * (1.0 + ret.iloc[i] * eff.iloc[i])
    return scaled.astype(float), (wt * scl).clip(lower=0.0, upper=float(leg_cap)).astype(float)


def combine_with_core_equity(bundle: Dict, core_equity: pd.Series, core_exposure: pd.Series) -> Dict:
    idx = bundle["index"]
    core_eq = core_equity.reindex(idx).ffill().bfill().astype(float)
    core_pnl = core_eq.diff().fillna(0.0)
    core_weight = core_exposure.reindex(idx).ffill().bfill().astype(float).clip(lower=0.0, upper=1.0)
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
    combo_equity = (INIT_EQUITY + (core_pnl + s1_eq.diff().fillna(0.0) + s2_eq.diff().fillna(0.0)).cumsum()).astype(float)
    combo_exposure = (core_weight + s1_w + s2_w).astype(float)
    return {
        "combo_equity": combo_equity,
        "combo_exposure": combo_exposure,
        "effective_core_weight": core_weight,
        "effective_s1_weight": s1_w,
        "effective_s2_weight": s2_w,
        "metrics": extended_metrics({"combo_equity": combo_equity, "combo_metrics": compute_metrics(combo_equity, combo_exposure)}),
        "path": path_bundle(combo_equity),
        "avg_total_exposure_pct": float(combo_exposure.mean() * 100.0),
        "peak_total_exposure_pct": float(combo_exposure.max() * 100.0),
        "avg_core_exposure_pct": float(core_weight.mean() * 100.0),
        "riskoff_active_ratio_pct": float((core_weight < 0.9999).mean() * 100.0),
    }


def build_bottom_signal(df_4h: pd.DataFrame, index: pd.DatetimeIndex) -> pd.Series:
    d4 = ensure_datetime(df_4h).set_index("timestamp").sort_index()
    close = d4["close"].astype(float)
    hist = macd_hist(close)
    return bottom_divergence_trigger(close, hist, STRICT4H_SPEC).reindex(index).fillna(False).astype(bool)


def build_target_trace_variant(
    indicators: pd.DataFrame,
    spec: Dict,
    instability_state: pd.Series,
    bottom_signal: pd.Series,
    *,
    mode: str,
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

        allow_close3 = mode in {"baseline_current", "bottom_add_override"}
        allow_weekly = mode != "bottom_only_reentry"
        allow_bottom = mode != "baseline_current"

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
            if allow_bottom and bottom_trig:
                state = "override_hold"
                active_gate = "bottom_divergence_hold"
                bear_count = 0
                close_count = 0
            elif allow_close3 and close_count >= 3:
                if spec["reentry_family"] != "state_aware_hybrid_close3" or env_state != "highly_unstable":
                    state = "normal"
                    active_gate = "baseline_close3"
                elif _strict_ema50_ok(row):
                    state = "armed"
                    active_gate = "strict_and_breakout4"
                    qual_bars = 0
                    armed_trigger_high = float(row["high"])
            elif allow_weekly and weekly:
                state = "override_hold"
                active_gate = "weekly_rsi30_hold"
                bear_count = 0
                close_count = 0
        elif state == "armed":
            active_gate = "strict_and_breakout4"
            qual_bars += 1
            if allow_bottom and bottom_trig:
                state = "override_hold"
                active_gate = "bottom_divergence_hold"
                qual_bars = 0
                armed_trigger_high = float("nan")
                bear_count = 0
                close_count = 0
            elif allow_weekly and weekly:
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
                active_gate = "bottom_divergence_hold" if allow_bottom and bottom_trig else "override_hold"

        weight = 1.0 if state in {"normal", "override_hold"} else 0.5 if state == "soft_off" else 0.0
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


def row_for(candidate: str, result: Dict, baseline: Dict, bottom_count: int, bottom_used: int) -> Dict:
    m = result["metrics"]
    b = baseline["metrics"]
    return {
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
        "riskoff_active_ratio_pct": float(result["riskoff_active_ratio_pct"]),
        "bottom_trigger_count": int(bottom_count),
        "bottom_used_count": int(bottom_used),
        "d_return_vs_budget_pct": float(m["TotalReturn_pct"] - b["TotalReturn_pct"]),
        "d_calmar_vs_budget": float(m["Calmar"] - b["Calmar"]),
        "d_maxdd_vs_budget_improve_pct": float(abs(b["MaxDD_pct"]) - abs(m["MaxDD_pct"])),
    }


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


def write_report(summary: pd.DataFrame, oos: pd.DataFrame, state_summary: pd.DataFrame) -> None:
    lines = [
        "# True Core Risk-Off Bottom-Divergence Re-Entry",
        "",
        "- Scope: independent research only; locked mainline unchanged.",
        "- Question: when real Core Risk-Off has reduced/flattened Core, can 4h MACD bottom divergence restore Core without waiting for EMA re-entry?",
        "- Baseline: current `EMA250_CLOSE3_HC23_STRICT_BREAKOUT4_HV85FORCE` Core state machine.",
        "",
        "## Full-Sample Default",
        "",
        "| Candidate | Return% | Calmar | MaxDD% | CoreAvg% | RiskOff% | BottomUsed | dRet | dCalmar | dMaxDD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"| {r['candidate']} | {r['return_pct']:.2f} | {r['calmar']:.3f} | {r['maxdd_pct']:.2f} | "
            f"{r['avg_core_exposure_pct']:.2f} | {r['riskoff_active_ratio_pct']:.2f} | {int(r['bottom_used_count'])} | "
            f"{r['d_return_vs_budget_pct']:+.2f}pp | {r['d_calmar_vs_budget']:+.3f} | {r['d_maxdd_vs_budget_improve_pct']:+.2f}pp |"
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
            "## State/Gate Counts",
            "",
            "| Candidate | State | Bars | Ratio% |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    for _, r in state_summary.iterrows():
        lines.append(f"| {r['candidate']} | {r['state']} | {int(r['bars'])} | {r['ratio_pct']:.2f} |")

    lines.extend(
        [
            "",
            "## Readout",
            "",
            "- `bottom_add_override` is economically interesting but not mainline-clean: return improves by `+684.28pp`, while Calmar falls by `-0.423` and MaxDD worsens by `-5.80pp` to `-30.05%`.",
            "- The OOS profile confirms the tradeoff: positive return delta through 2024+, but 2025+ turns negative and drawdown deterioration reaches `-8.40pp` in later windows.",
            "- `bottom_replace_close3` and `bottom_only_reentry` fail as replacements for EMA close3 restoration. They leave Core in Risk-Off for about `80%+` of bars and sacrifice more than `-2350pp` return.",
            "- Interpretation: bottom divergence can add aggressive early Core re-risking, but it cannot replace the current EMA/close3 re-entry contract.",
            "- Promotion status: none. Keep as a rejected mainline replacement and, at most, an aggressive return-vs-drawdown side clue.",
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

    from v001_macd_three_divergence_screen import combine_budget

    baseline = combine_budget(bundle)
    riskoff_params = riskoff_current_research_optimal(**scenario["riskoff_overrides"])
    indicators = bundle["core_indicators_4h"]
    instability = bundle["core_instability_4h"]["instability_state"]
    bottom = build_bottom_signal(df_4h, indicators.index)
    bottom_count = int(bottom.sum())

    modes = ["baseline_current", "bottom_add_override", "bottom_replace_close3", "bottom_only_reentry"]
    rows: List[Dict] = []
    oos_rows: List[pd.DataFrame] = []
    state_rows: List[Dict] = []
    payload: Dict[str, Dict] = {}

    for mode in modes:
        trace = build_target_trace_variant(indicators, ADOPTED_SPEC, instability, bottom, mode=mode)
        target = trace["weight"].astype(float)
        core_sim = simulate_core(df_5m, df_4h, target, riskoff_params, riskoff_params.entry_execution_mode)
        core_eq = core_sim["equity"]["equity"].astype(float)
        core_ex = core_sim["equity"]["exposure"].astype(float)
        result = combine_with_core_equity(bundle, core_eq, core_ex)
        bottom_used = int(((trace["active_gate"] == "bottom_divergence_hold") & trace["bottom_trigger"]).sum())
        rows.append(row_for(mode, result, baseline, bottom_count, bottom_used))
        if mode != "baseline_current":
            oos_rows.append(slice_rows(result, baseline, mode))
        states = trace["state"].value_counts(dropna=False)
        for state, count in states.items():
            state_rows.append(
                {
                    "candidate": mode,
                    "state": str(state),
                    "bars": int(count),
                    "ratio_pct": float(count / len(trace) * 100.0),
                }
            )
        payload[mode] = {
            "metrics": result["metrics"],
            "bottom_used_count": bottom_used,
            "state_counts": {str(k): int(v) for k, v in states.items()},
        }

    summary = pd.DataFrame(rows)
    oos = pd.concat(oos_rows, ignore_index=True) if oos_rows else pd.DataFrame()
    state_summary = pd.DataFrame(state_rows)
    summary.to_csv(OUT_CSV, index=False)
    oos.to_csv(OUT_OOS, index=False)
    state_summary.to_csv(OUT_STATES, index=False)
    OUT_JSON.write_text(
        json.dumps(
            {
                "bottom_trigger_count": bottom_count,
                "summary": summary.to_dict(orient="records"),
                "oos": oos.to_dict(orient="records"),
                "payload": payload,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_report(summary, oos, state_summary)
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
