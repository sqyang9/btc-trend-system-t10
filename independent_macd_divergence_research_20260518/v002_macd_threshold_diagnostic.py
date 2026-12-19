#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MACD top-divergence threshold diagnostic.

Independent research only.

This checks whether the weak v001 reducer result was caused by loose thresholds:
- v001 portfolio tests used loose MACD signals
- complete-wave separation between MACD peaks was not required
- active hold length may have been too long
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
for path in [ROOT, HERE]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

if "plotly" not in sys.modules:
    import types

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
from v001_macd_three_divergence_screen import (
    combine_budget,
    combine_budget_reducer,
    daily_from_4h,
    macd_hist,
    row_for,
)


OUT_MD = HERE / "MACD_THRESHOLD_DIAGNOSTIC.md"
OUT_JSON = HERE / "macd_threshold_diagnostic.json"
OUT_CSV = HERE / "macd_threshold_diagnostic_summary.csv"
OUT_PERIODS = HERE / "macd_threshold_diagnostic_periods.csv"


VARIANTS: List[Dict] = [
    {
        "key": "v001_4h_loose_h24",
        "timeframe": "4h",
        "left": 3,
        "right": 3,
        "lookback": 90,
        "price_step": 0.002,
        "hist_shrink": 1.00,
        "require_positive_peaks": False,
        "require_complete_wave": False,
        "hold": 24,
    },
    {
        "key": "v001_4h_strict_h36",
        "timeframe": "4h",
        "left": 4,
        "right": 4,
        "lookback": 120,
        "price_step": 0.005,
        "hist_shrink": 1.00,
        "require_positive_peaks": True,
        "require_complete_wave": False,
        "hold": 36,
    },
    {
        "key": "cw_4h_h12_step05_shrink95",
        "timeframe": "4h",
        "left": 4,
        "right": 4,
        "lookback": 120,
        "price_step": 0.005,
        "hist_shrink": 0.95,
        "require_positive_peaks": True,
        "require_complete_wave": True,
        "hold": 12,
    },
    {
        "key": "cw_4h_h24_step05_shrink95",
        "timeframe": "4h",
        "left": 4,
        "right": 4,
        "lookback": 120,
        "price_step": 0.005,
        "hist_shrink": 0.95,
        "require_positive_peaks": True,
        "require_complete_wave": True,
        "hold": 24,
    },
    {
        "key": "cw_4h_h12_step10_shrink90",
        "timeframe": "4h",
        "left": 5,
        "right": 5,
        "lookback": 150,
        "price_step": 0.010,
        "hist_shrink": 0.90,
        "require_positive_peaks": True,
        "require_complete_wave": True,
        "hold": 12,
    },
    {
        "key": "cw_4h_h24_step10_shrink90",
        "timeframe": "4h",
        "left": 5,
        "right": 5,
        "lookback": 150,
        "price_step": 0.010,
        "hist_shrink": 0.90,
        "require_positive_peaks": True,
        "require_complete_wave": True,
        "hold": 24,
    },
    {
        "key": "cw_4h_h12_step20_shrink85",
        "timeframe": "4h",
        "left": 6,
        "right": 6,
        "lookback": 180,
        "price_step": 0.020,
        "hist_shrink": 0.85,
        "require_positive_peaks": True,
        "require_complete_wave": True,
        "hold": 12,
    },
    {
        "key": "cw_1d_h5_step05_shrink95",
        "timeframe": "1d",
        "left": 2,
        "right": 2,
        "lookback": 150,
        "price_step": 0.005,
        "hist_shrink": 0.95,
        "require_positive_peaks": True,
        "require_complete_wave": True,
        "hold": 5,
    },
    {
        "key": "cw_1d_h7_step10_shrink90",
        "timeframe": "1d",
        "left": 2,
        "right": 2,
        "lookback": 180,
        "price_step": 0.010,
        "hist_shrink": 0.90,
        "require_positive_peaks": True,
        "require_complete_wave": True,
        "hold": 7,
    },
    {
        "key": "cw_1d_h10_step20_shrink85",
        "timeframe": "1d",
        "left": 3,
        "right": 3,
        "lookback": 240,
        "price_step": 0.020,
        "hist_shrink": 0.85,
        "require_positive_peaks": True,
        "require_complete_wave": True,
        "hold": 10,
    },
]


def pivot_high_events(close: pd.Series, hist: pd.Series, *, left: int, right: int) -> List[Dict]:
    events: List[Dict] = []
    values = close.to_numpy(dtype=float)
    hist_values = hist.to_numpy(dtype=float)
    idx = close.index
    window = int(left + right + 1)
    for confirm_pos in range(window - 1, len(close)):
        pivot_pos = confirm_pos - right
        segment = values[confirm_pos - window + 1 : confirm_pos + 1]
        if not np.isfinite(values[pivot_pos]) or not np.isfinite(hist_values[pivot_pos]):
            continue
        if values[pivot_pos] >= np.nanmax(segment):
            events.append(
                {
                    "confirm_ts": idx[confirm_pos],
                    "pivot_ts": idx[pivot_pos],
                    "price": float(values[pivot_pos]),
                    "hist": float(hist_values[pivot_pos]),
                    "pivot_pos": pivot_pos,
                    "confirm_pos": confirm_pos,
                }
            )
    return events


def has_complete_wave(hist: pd.Series, a_pos: int, b_pos: int) -> bool:
    if b_pos <= a_pos + 1:
        return False
    trough = hist.iloc[a_pos + 1 : b_pos].min()
    return bool(pd.notna(trough) and trough < 0.0)


def top_divergence_trigger(close: pd.Series, hist: pd.Series, spec: Dict) -> pd.Series:
    events = pivot_high_events(close, hist, left=int(spec["left"]), right=int(spec["right"]))
    trigger = pd.Series(False, index=close.index)
    active_events: List[Dict] = []
    for event in events:
        active_events.append(event)
        active_events = [
            e
            for e in active_events
            if (event["confirm_pos"] - e["confirm_pos"]) <= int(spec["lookback"])
        ]
        if len(active_events) < 3:
            continue
        a, b, c = active_events[-3:]
        prices = [a["price"], b["price"], c["price"]]
        hist_peaks = [a["hist"], b["hist"], c["hist"]]
        higher_highs = (
            prices[1] > prices[0] * (1.0 + float(spec["price_step"]))
            and prices[2] > prices[1] * (1.0 + float(spec["price_step"]))
        )
        shrink = float(spec["hist_shrink"])
        weaker_hist = hist_peaks[1] < hist_peaks[0] * shrink and hist_peaks[2] < hist_peaks[1] * shrink
        positive_ok = min(hist_peaks) > 0.0 if bool(spec["require_positive_peaks"]) else True
        wave_ok = True
        if bool(spec["require_complete_wave"]):
            wave_ok = has_complete_wave(hist, int(a["pivot_pos"]), int(b["pivot_pos"])) and has_complete_wave(
                hist, int(b["pivot_pos"]), int(c["pivot_pos"])
            )
        if higher_highs and weaker_hist and positive_ok and wave_ok:
            trigger.loc[event["confirm_ts"]] = True
    return trigger


def active_from_trigger(trigger: pd.Series, index_4h: pd.DatetimeIndex, spec: Dict) -> pd.Series:
    if spec["timeframe"] == "4h":
        trig = trigger.reindex(index_4h).fillna(False).astype(bool)
        return trig.astype(float).rolling(int(spec["hold"]), min_periods=1).max().astype(bool)
    active = pd.Series(False, index=index_4h)
    idx_series = pd.Series(index_4h, index=index_4h)
    for day in trigger[trigger].index:
        start = day + pd.Timedelta(days=1)
        end = start + pd.Timedelta(days=int(spec["hold"]))
        active.loc[(idx_series >= start) & (idx_series < end)] = True
    return active


def build_variant_signals(df_4h: pd.DataFrame, index_4h: pd.DatetimeIndex) -> Dict[str, Dict]:
    d4 = ensure_datetime(df_4h).set_index("timestamp").sort_index()
    d1 = daily_from_4h(df_4h)
    out: Dict[str, Dict] = {}
    for spec in VARIANTS:
        frame = d4 if spec["timeframe"] == "4h" else d1
        close = frame["close"].astype(float)
        hist = macd_hist(close)
        trigger = top_divergence_trigger(close, hist, spec)
        active = active_from_trigger(trigger, index_4h, spec)
        out[spec["key"]] = {
            "trigger": trigger,
            "active": active,
            "trigger_ratio_pct": float(trigger.mean() * 100.0),
            "active_ratio_pct": float(active.mean() * 100.0),
        }
    return out


def slice_return(result: Dict, start: str, end: str) -> float:
    eq = result["combo_equity"].loc[pd.Timestamp(start, tz="UTC") : pd.Timestamp(end, tz="UTC")]
    if len(eq) < 2:
        return float("nan")
    return float((eq.iloc[-1] / eq.iloc[0] - 1.0) * 100.0)


def reducer_period_rows(results: Dict[str, Dict]) -> pd.DataFrame:
    windows = [
        ("2024_climax_to_trough", "2024-03-13 16:00:00", "2024-10-10 16:00:00"),
        ("2024_recovery_window", "2024-10-10 16:00:00", "2024-11-11 20:00:00"),
    ]
    rows: List[Dict] = []
    for label, start, end in windows:
        budget_ret = slice_return(results["budget_baseline"], start, end)
        for key, result in results.items():
            ret = slice_return(result, start, end)
            rows.append(
                {
                    "period": label,
                    "candidate": key,
                    "return_pct": ret,
                    "d_return_vs_budget_pct": ret - budget_ret,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    df_5m, df_4h = load_canonical_market_data()
    df_5m = ensure_datetime(df_5m)
    df_4h = ensure_datetime(df_4h)
    scenario = next(s for s in SCENARIOS if s["name"] == "default")
    bundle = base_bundle(df_5m, df_4h, scenario)
    budget = combine_budget(bundle)
    idx = bundle["index"]
    signals = build_variant_signals(df_4h, idx)

    rows: List[Dict] = [row_for("default", "budget_baseline", budget, budget, budget)]
    results: Dict[str, Dict] = {"budget_baseline": budget}
    for key, signal in signals.items():
        active = signal["active"]
        for label, s1_mult, s2_mult in [
            ("s1_080", 0.80, 1.00),
            ("s1_070", 0.70, 1.00),
            ("s1s2_080", 0.80, 0.80),
        ]:
            candidate = f"{key}_{label}"
            result = combine_budget_reducer(bundle, active, s1_mult=s1_mult, s2_mult=s2_mult)
            result["trigger_ratio_pct"] = signal["trigger_ratio_pct"]
            result["active_ratio_pct"] = signal["active_ratio_pct"]
            results[candidate] = result
            row = row_for("default", candidate, result, budget, budget, float(active.mean()))
            row["trigger_ratio_pct"] = signal["trigger_ratio_pct"]
            row["active_ratio_pct"] = signal["active_ratio_pct"]
            row["signal"] = key
            row["reducer"] = label
            row["ret_2023_plus_pct"] = slice_return(result, "2023-01-01 00:00:00", str(idx[-1]))
            row["ret_2024_climax_to_trough_pct"] = slice_return(result, "2024-03-13 16:00:00", "2024-10-10 16:00:00")
            rows.append(row)

    summary = pd.DataFrame(rows)
    periods = reducer_period_rows(results)
    summary.to_csv(OUT_CSV, index=False)
    periods.to_csv(OUT_PERIODS, index=False)

    valid = summary[summary["candidate"] != "budget_baseline"].copy()
    best_return = valid.sort_values("d_return_vs_budget_pct", ascending=False).head(10)
    best_calmar = valid.sort_values("d_calmar_vs_budget", ascending=False).head(10)
    best_maxdd = valid.sort_values("d_maxdd_vs_budget_improve_pct", ascending=False).head(10)

    lines = [
        "# MACD Threshold Diagnostic",
        "",
        "- Scope: independent threshold/shape diagnostic only.",
        "- Purpose: check whether v001 failed because thresholds were too loose.",
        "- Baseline: budget-capped Core/S1/S2 `1.0x` each, total cap `3.0x`.",
        "",
        "## Signal Coverage",
        "",
        "| Signal | Trigger% | Active% |",
        "| --- | ---: | ---: |",
    ]
    for spec in VARIANTS:
        info = signals[spec["key"]]
        lines.append(f"| {spec['key']} | {info['trigger_ratio_pct']:.2f} | {info['active_ratio_pct']:.2f} |")

    def add_table(title: str, frame: pd.DataFrame) -> None:
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Candidate | Signal | Reducer | Return% | Calmar | MaxDD% | dRet | dCalmar | dMaxDD | Active% |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for _, r in frame.iterrows():
            lines.append(
                f"| {r['candidate']} | {r['signal']} | {r['reducer']} | {r['return_pct']:.2f} | "
                f"{r['calmar']:.3f} | {r['maxdd_pct']:.2f} | {r['d_return_vs_budget_pct']:+.2f}pp | "
                f"{r['d_calmar_vs_budget']:+.3f} | {r['d_maxdd_vs_budget_improve_pct']:+.2f}pp | {r['active_ratio_pct']:.2f} |"
            )

    add_table("Top By Return", best_return)
    add_table("Top By Calmar", best_calmar)
    add_table("Top By MaxDD Improvement", best_maxdd)

    lines.extend(
        [
            "",
            "## Readout",
            "",
            "- `cw_*` variants require positive MACD peaks and complete-wave separation.",
            "- If strict complete-wave variants still fail, the issue is less likely to be only threshold looseness.",
            "- Reducer rows are judged against `budget_baseline`.",
        ]
    )
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    OUT_JSON.write_text(
        json.dumps(
            {
                "summary": summary.to_dict("records"),
                "periods": periods.to_dict("records"),
                "coverage": {key: {k: v for k, v in info.items() if k.endswith("_pct")} for key, info in signals.items()},
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
