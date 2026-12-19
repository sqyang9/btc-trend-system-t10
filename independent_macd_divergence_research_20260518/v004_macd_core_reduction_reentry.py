#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MACD divergence Core reduction and zero-axis re-entry test.

Independent research only.

Hypothesis:
- after corrected three-swing MACD top divergence, reduce Core exposure
- restore the reduced Core after MACD releases below the zero axis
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
from v123_formal_launch_and_layer2_weight_audit import SCENARIOS, base_bundle
from v90_addon_grading_study import INIT_EQUITY
from v001_macd_three_divergence_screen import (
    combine_budget,
    daily_from_4h,
    macd_hist,
    package_combo,
    row_for,
)
from v002_macd_threshold_diagnostic import top_divergence_trigger
from v007_phase14_s1_150_s2_residual_screen import scale_sleeve


OUT_MD = HERE / "MACD_CORE_REDUCTION_REENTRY.md"
OUT_CSV = HERE / "macd_core_reduction_reentry.csv"
OUT_PERIODS = HERE / "macd_core_reduction_reentry_periods.csv"
OUT_JSON = HERE / "macd_core_reduction_reentry.json"


TRIGGER_SPECS: List[Dict] = [
    {
        "key": "cw4h_step05_shrink95",
        "timeframe": "4h",
        "left": 4,
        "right": 4,
        "lookback": 120,
        "price_step": 0.005,
        "hist_shrink": 0.95,
        "require_positive_peaks": True,
        "require_complete_wave": True,
    },
    {
        "key": "cw4h_step20_shrink85",
        "timeframe": "4h",
        "left": 6,
        "right": 6,
        "lookback": 180,
        "price_step": 0.020,
        "hist_shrink": 0.85,
        "require_positive_peaks": True,
        "require_complete_wave": True,
    },
    {
        "key": "strict4h_no_complete_wave",
        "timeframe": "4h",
        "left": 4,
        "right": 4,
        "lookback": 120,
        "price_step": 0.005,
        "hist_shrink": 1.00,
        "require_positive_peaks": True,
        "require_complete_wave": False,
    },
    {
        "key": "cw1d_step20_shrink85",
        "timeframe": "1d",
        "left": 3,
        "right": 3,
        "lookback": 240,
        "price_step": 0.020,
        "hist_shrink": 0.85,
        "require_positive_peaks": True,
        "require_complete_wave": True,
    },
]


def macd_line(close: pd.Series, fast: int = 12, slow: int = 26) -> pd.Series:
    return close.ewm(span=fast, adjust=False, min_periods=slow).mean() - close.ewm(
        span=slow, adjust=False, min_periods=slow
    ).mean()


def frame_for_spec(df_4h: pd.DataFrame, spec: Dict) -> pd.DataFrame:
    if spec["timeframe"] == "4h":
        return ensure_datetime(df_4h).set_index("timestamp").sort_index()
    return daily_from_4h(df_4h)


def aligned_trigger_and_release(df_4h: pd.DataFrame, idx: pd.DatetimeIndex, spec: Dict, release_kind: str) -> Dict:
    frame = frame_for_spec(df_4h, spec)
    close = frame["close"].astype(float)
    hist = macd_hist(close)
    line = macd_line(close)
    trigger_raw = top_divergence_trigger(close, hist, spec)

    if release_kind == "hist_below0":
        release_raw = hist < 0.0
    elif release_kind == "hist_cross_below0":
        release_raw = (hist < 0.0) & (hist.shift(1) >= 0.0)
    elif release_kind == "macd_line_below0":
        release_raw = line < 0.0
    elif release_kind == "macd_line_cross_below0":
        release_raw = (line < 0.0) & (line.shift(1) >= 0.0)
    else:
        raise ValueError(release_kind)

    if spec["timeframe"] == "4h":
        trigger = trigger_raw.reindex(idx).fillna(False).astype(bool)
        release = release_raw.reindex(idx).ffill().fillna(False).astype(bool)
    else:
        idx_series = pd.Series(idx, index=idx)
        trigger = pd.Series(False, index=idx)
        release = pd.Series(False, index=idx)
        for day in trigger_raw[trigger_raw].index:
            start = day + pd.Timedelta(days=1)
            mask = (idx_series >= start) & (idx_series < start + pd.Timedelta(hours=4))
            trigger.loc[mask] = True
        for day in release_raw[release_raw].index:
            start = day + pd.Timedelta(days=1)
            mask = (idx_series >= start) & (idx_series < start + pd.Timedelta(days=1))
            release.loc[mask] = True
    return {
        "trigger": trigger,
        "release": release,
        "trigger_ratio_pct": float(trigger.mean() * 100.0),
        "release_ratio_pct": float(release.mean() * 100.0),
    }


def reducer_until_release(trigger: pd.Series, release: pd.Series, *, reduced_core: float) -> pd.Series:
    idx = trigger.index
    out = pd.Series(1.0, index=idx, dtype=float)
    active = False
    for ts in idx:
        if bool(trigger.loc[ts]):
            active = True
        if active:
            out.loc[ts] = float(reduced_core)
        if active and bool(release.loc[ts]):
            active = False
    return out


def combine_core_reducer(bundle: Dict, reducer: pd.Series, *, commission_pct: float) -> Dict:
    idx = bundle["index"]
    mult = reducer.reindex(idx).ffill().fillna(1.0).astype(float)
    base_core_weight = bundle["base_core_exposure"].reindex(idx).fillna(0.0).astype(float).clip(upper=1.0)
    core_weight = base_core_weight * mult
    turnover_cost = core_weight.diff().abs().fillna(0.0) * (float(commission_pct) / 100.0) * INIT_EQUITY
    core_pnl = bundle["base_core_pnl"].reindex(idx).fillna(0.0).astype(float) * mult.shift(1).fillna(1.0) - turnover_cost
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


def period_return(result: Dict, start: str, end: str) -> float:
    eq = result["combo_equity"].loc[pd.Timestamp(start, tz="UTC") : pd.Timestamp(end, tz="UTC")]
    if len(eq) < 2:
        return float("nan")
    return float((eq.iloc[-1] / eq.iloc[0] - 1.0) * 100.0)


def main() -> None:
    df_5m, df_4h = load_canonical_market_data()
    df_5m = ensure_datetime(df_5m)
    df_4h = ensure_datetime(df_4h)

    default_bundle = base_bundle(df_5m, df_4h, next(s for s in SCENARIOS if s["name"] == "default"))
    signal_cache: Dict[str, Dict] = {}
    for spec in TRIGGER_SPECS:
        for release_kind in ["hist_below0", "hist_cross_below0", "macd_line_below0", "macd_line_cross_below0"]:
            key = f"{spec['key']}__{release_kind}"
            signal_cache[key] = aligned_trigger_and_release(df_4h, default_bundle["index"], spec, release_kind)

    rows: List[Dict] = []
    period_rows: List[Dict] = []
    result_snapshots: Dict[str, Dict] = {}
    for scenario in SCENARIOS:
        bundle = base_bundle(df_5m, df_4h, scenario)
        budget = combine_budget(bundle)
        commission_pct = float(scenario.get("formal_overrides", {}).get("commission_pct", 0.06))
        rows.append(row_for(scenario["name"], "budget_baseline", budget, budget, budget))
        if scenario == SCENARIOS[0]:
            result_snapshots["budget_baseline"] = budget
        for sig_key, sig in signal_cache.items():
            for reduced_core in [0.50, 0.75]:
                reducer = reducer_until_release(
                    sig["trigger"].reindex(bundle["index"]).ffill().fillna(False).astype(bool),
                    sig["release"].reindex(bundle["index"]).ffill().fillna(False).astype(bool),
                    reduced_core=reduced_core,
                )
                candidate = f"{sig_key}__core{int(reduced_core * 100):03d}_until_release"
                result = combine_core_reducer(bundle, reducer, commission_pct=commission_pct)
                row = row_for(scenario["name"], candidate, result, budget, budget, float((reducer < 0.999).mean()))
                row["signal_key"] = sig_key
                row["reduced_core"] = reduced_core
                row["core_reduced_ratio_pct"] = float((reducer < 0.999).mean() * 100.0)
                row["trigger_ratio_pct"] = sig["trigger_ratio_pct"]
                row["release_ratio_pct"] = sig["release_ratio_pct"]
                rows.append(row)
                if scenario == SCENARIOS[0]:
                    result_snapshots[candidate] = result

    windows = [
        ("2024_climax_to_trough", "2024-03-13 16:00:00", "2024-10-10 16:00:00"),
        ("2024_recovery_window", "2024-10-10 16:00:00", "2024-11-11 20:00:00"),
        ("2025_plus", "2025-01-01 00:00:00", str(default_bundle["index"][-1])),
    ]
    budget_ref = result_snapshots["budget_baseline"]
    for label, start, end in windows:
        bret = period_return(budget_ref, start, end)
        for key, result in result_snapshots.items():
            ret = period_return(result, start, end)
            period_rows.append(
                {
                    "period": label,
                    "candidate": key,
                    "return_pct": ret,
                    "d_return_vs_budget_pct": ret - bret,
                }
            )

    summary = pd.DataFrame(rows)
    periods = pd.DataFrame(period_rows)
    summary.to_csv(OUT_CSV, index=False)
    periods.to_csv(OUT_PERIODS, index=False)
    OUT_JSON.write_text(
        json.dumps({"summary": summary.to_dict("records"), "periods": periods.to_dict("records")}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    valid = summary[(summary["scenario"] == "default") & (summary["candidate"] != "budget_baseline")].copy()
    best_return = valid.sort_values("d_return_vs_budget_pct", ascending=False).head(12)
    best_calmar = valid.sort_values("d_calmar_vs_budget", ascending=False).head(12)
    best_maxdd = valid.sort_values("d_maxdd_vs_budget_improve_pct", ascending=False).head(12)

    lines = [
        "# MACD Core Reduction Re-Entry",
        "",
        "- Scope: independent test only; locked mainline unchanged.",
        "- Hypothesis: reduce Core after corrected MACD three-swing top divergence, restore after MACD falls below zero axis.",
        "- S1/S2 are unchanged in this test.",
        "",
        "## Best By Return",
        "",
        "| Candidate | Return% | Calmar | MaxDD% | dRet | dCalmar | dMaxDD | CoreReduced% |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def append_rows(frame: pd.DataFrame) -> None:
        for _, r in frame.iterrows():
            lines.append(
                f"| {r['candidate']} | {r['return_pct']:.2f} | {r['calmar']:.3f} | {r['maxdd_pct']:.2f} | "
                f"{r['d_return_vs_budget_pct']:+.2f}pp | {r['d_calmar_vs_budget']:+.3f} | "
                f"{r['d_maxdd_vs_budget_improve_pct']:+.2f}pp | {r['core_reduced_ratio_pct']:.2f} |"
            )

    append_rows(best_return)
    lines.extend(
        [
            "",
            "## Best By Calmar",
            "",
            "| Candidate | Return% | Calmar | MaxDD% | dRet | dCalmar | dMaxDD | CoreReduced% |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    append_rows(best_calmar)
    lines.extend(
        [
            "",
            "## Best By MaxDD",
            "",
            "| Candidate | Return% | Calmar | MaxDD% | dRet | dCalmar | dMaxDD | CoreReduced% |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    append_rows(best_maxdd)

    lines.extend(
        [
            "",
            "## Robustness Of Top Candidate",
            "",
            "| Scenario | Candidate | Return% | Calmar | MaxDD% | dRet | dCalmar | dMaxDD | CoreReduced% |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    top_candidate = str(best_calmar.iloc[0]["candidate"])
    for scenario in ["default", "stress", "harsh_friction"]:
        for candidate in ["budget_baseline", top_candidate]:
            r = summary[(summary["scenario"] == scenario) & (summary["candidate"] == candidate)].iloc[0]
            reduced = 0.0 if candidate == "budget_baseline" else float(r["core_reduced_ratio_pct"])
            lines.append(
                f"| {scenario} | {candidate} | {r['return_pct']:.2f} | {r['calmar']:.3f} | "
                f"{r['maxdd_pct']:.2f} | {r['d_return_vs_budget_pct']:+.2f}pp | "
                f"{r['d_calmar_vs_budget']:+.3f} | {r['d_maxdd_vs_budget_improve_pct']:+.2f}pp | {reduced:.2f} |"
            )

    lines.extend(
        [
            "",
            "## Period Checks",
            "",
            "| Period | Candidate | Return% | dRet vs Budget |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    show_periods = periods[periods["candidate"].isin(["budget_baseline", top_candidate])]
    for _, r in show_periods.iterrows():
        lines.append(
            f"| {r['period']} | {r['candidate']} | {r['return_pct']:.2f} | {r['d_return_vs_budget_pct']:+.2f}pp |"
        )

    lines.extend(
        [
            "",
            "## Readout",
            "",
            "- `hist_*` variants restore after MACD histogram drops below zero.",
            "- `macd_line_*` variants restore after the MACD line drops below zero.",
            "- The test changes Core only; S1/S2 stay on the budget baseline.",
        ]
    )
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
