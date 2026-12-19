#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core TP bottom-divergence re-entry test.

Independent research only. This tests whether Core reduced after a strict 4h
MACD top divergence should be restored by a mirrored 4h MACD bottom divergence
instead of the current histogram-zero release.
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
from v123_formal_launch_and_layer2_weight_audit import SCENARIOS, base_bundle
from v001_macd_three_divergence_screen import combine_budget, confirmed_pivot, macd_hist, row_for
from v002_macd_threshold_diagnostic import top_divergence_trigger
from v004_macd_core_reduction_reentry import aligned_trigger_and_release, combine_core_reducer, reducer_until_release


OUT_MD = HERE / "CORE_TP_BOTTOM_DIVERGENCE_REENTRY.md"
OUT_JSON = HERE / "core_tp_bottom_divergence_reentry.json"
OUT_CSV = HERE / "core_tp_bottom_divergence_reentry_summary.csv"
OUT_OOS = HERE / "core_tp_bottom_divergence_reentry_oos.csv"
OUT_MONTHLY = HERE / "core_tp_bottom_divergence_reentry_monthly.csv"
OUT_EVENTS = HERE / "core_tp_bottom_divergence_events.csv"

STRICT4H_SPEC: Dict = {
    "key": "strict4h_no_complete_wave",
    "timeframe": "4h",
    "left": 4,
    "right": 4,
    "lookback": 120,
    "price_step": 0.005,
    "hist_shrink": 1.00,
    "require_positive_peaks": True,
    "require_complete_wave": False,
}


def ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False, min_periods=span).mean()


def bottom_divergence_trigger(close: pd.Series, hist: pd.Series, spec: Dict) -> pd.Series:
    """Mirror of the strict top-divergence trigger: lower lows, less-negative histogram."""
    pivot_price = confirmed_pivot(close, left=int(spec["left"]), right=int(spec["right"]), kind="low")
    pivot_hist = hist.shift(int(spec["right"])).where(pivot_price.notna())
    trigger = pd.Series(False, index=close.index)
    pivot_rows: List[tuple[pd.Timestamp, float, float]] = []
    step = close.index[1] - close.index[0] if len(close.index) > 1 else pd.Timedelta(hours=4)

    for ts in close.index:
        if pd.notna(pivot_price.loc[ts]) and pd.notna(pivot_hist.loc[ts]):
            pivot_rows.append((ts, float(pivot_price.loc[ts]), float(pivot_hist.loc[ts])))
        cutoff = ts - step * int(spec["lookback"])
        pivot_rows = [row for row in pivot_rows if row[0] >= cutoff]
        if len(pivot_rows) < 3:
            continue
        a, b, c = pivot_rows[-3:]
        prices = [a[1], b[1], c[1]]
        hist_lows = [a[2], b[2], c[2]]
        lower_lows = (
            prices[1] < prices[0] * (1.0 - float(spec["price_step"]))
            and prices[2] < prices[1] * (1.0 - float(spec["price_step"]))
        )
        less_negative_hist = hist_lows[1] > hist_lows[0] and hist_lows[2] > hist_lows[1]
        negative_ok = max(hist_lows) < 0.0
        if lower_lows and less_negative_hist and negative_ok:
            trigger.loc[ts] = True
    return trigger


def release_signals(df_4h: pd.DataFrame, idx: pd.DatetimeIndex) -> Dict[str, pd.Series]:
    d4 = ensure_datetime(df_4h).set_index("timestamp").sort_index()
    close = d4["close"].astype(float)
    hist = macd_hist(close)
    hist_cross = ((hist < 0.0) & (hist.shift(1) >= 0.0)).reindex(idx).fillna(False).astype(bool)
    bottom = bottom_divergence_trigger(close, hist, STRICT4H_SPEC).reindex(idx).fillna(False).astype(bool)
    return {
        "hist_cross": hist_cross,
        "bottom_divergence": bottom,
        "bottom_or_hist_cross": (bottom | hist_cross).astype(bool),
    }


def ema10_confirm_reducer(trigger: pd.Series, release: pd.Series, close: pd.Series, ema10: pd.Series) -> pd.Series:
    idx = trigger.index
    out = pd.Series(1.0, index=idx, dtype=float)
    armed = False
    active = False
    for ts in idx:
        if bool(trigger.loc[ts]):
            armed = True
        if armed and not active and float(close.loc[ts]) < float(ema10.loc[ts]):
            active = True
        if active:
            out.loc[ts] = 0.50
        if bool(release.loc[ts]):
            armed = False
            active = False
    return out


def slice_metrics(result: Dict, budget: Dict) -> pd.DataFrame:
    from v90_asset_management_system_aligned import compute_metrics
    from v91_exposure_engine_e1_constant_mapping import extended_metrics

    rows: List[Dict] = []
    for label, start in [
        ("wf_2021_plus", "2021-01-01"),
        ("wf_2022_plus", "2022-01-01"),
        ("wf_2023_plus", "2023-01-01"),
        ("wf_2024_plus", "2024-01-01"),
        ("wf_2025_plus", "2025-01-01"),
    ]:
        start_ts = pd.Timestamp(start, tz="UTC")
        b_eq = budget["combo_equity"].loc[start_ts:]
        b_ex = budget["combo_exposure"].loc[start_ts:]
        c_eq = result["combo_equity"].loc[start_ts:]
        c_ex = result["combo_exposure"].loc[start_ts:]
        if len(c_eq) < 50:
            continue
        b = extended_metrics({"combo_equity": b_eq, "combo_metrics": compute_metrics(b_eq, b_ex)})
        c = extended_metrics({"combo_equity": c_eq, "combo_metrics": compute_metrics(c_eq, c_ex)})
        rows.append(
            {
                "split": label,
                "return_pct": float(c["TotalReturn_pct"]),
                "calmar": float(c["Calmar"]),
                "maxdd_pct": float(c["MaxDD_pct"]),
                "d_return_vs_budget_pct": float(c["TotalReturn_pct"] - b["TotalReturn_pct"]),
                "d_calmar_vs_budget": float(c["Calmar"] - b["Calmar"]),
                "d_maxdd_vs_budget_improve_pct": float(abs(b["MaxDD_pct"]) - abs(c["MaxDD_pct"])),
            }
        )
    return pd.DataFrame(rows)


def monthly_delta(result: Dict, budget: Dict, candidate: str) -> pd.DataFrame:
    b = budget["combo_equity"].resample("ME").last().pct_change().dropna()
    c = result["combo_equity"].resample("ME").last().pct_change().dropna()
    frame = pd.concat([b.rename("budget"), c.rename("candidate")], axis=1).dropna()
    return pd.DataFrame(
        {
            "month": [str(ts.date())[:7] for ts in frame.index],
            "candidate": candidate,
            "budget_return_pct": frame["budget"].to_numpy() * 100.0,
            "candidate_return_pct": frame["candidate"].to_numpy() * 100.0,
            "d_return_pct": (frame["candidate"] - frame["budget"]).to_numpy() * 100.0,
        }
    )


def reduced_episodes(candidate: str, reducer: pd.Series, result: Dict, budget: Dict) -> pd.DataFrame:
    active = reducer < 0.999
    if not active.any():
        return pd.DataFrame()
    groups = (active != active.shift(1, fill_value=False)).cumsum()
    rows: List[Dict] = []
    for _, mask in active.groupby(groups):
        if not bool(mask.iloc[0]):
            continue
        idx = mask[mask].index
        start = idx[0]
        end = idx[-1]
        full_idx = result["combo_equity"].index
        end_pos = full_idx.get_loc(end)
        effect_end = full_idx[min(int(end_pos) + 1, len(full_idx) - 1)]
        b_eq = budget["combo_equity"].loc[start:effect_end]
        c_eq = result["combo_equity"].loc[start:effect_end]
        rows.append(
            {
                "candidate": candidate,
                "start": str(start),
                "end": str(end),
                "effect_end": str(effect_end),
                "bars": int(len(idx)),
                "days": float(len(idx) * 4.0 / 24.0),
                "budget_return_pct": float((b_eq.iloc[-1] / b_eq.iloc[0] - 1.0) * 100.0) if len(b_eq) > 1 else 0.0,
                "candidate_return_pct": float((c_eq.iloc[-1] / c_eq.iloc[0] - 1.0) * 100.0) if len(c_eq) > 1 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def write_report(summary: pd.DataFrame, oos: pd.DataFrame, monthly: pd.DataFrame, events: pd.DataFrame) -> None:
    top = summary[summary["candidate"] != "budget_baseline"].sort_values("d_calmar_vs_budget", ascending=False)
    lines = [
        "# Core TP Bottom-Divergence Re-Entry",
        "",
        "- Scope: independent research only; locked mainline unchanged.",
        "- Question: after Core is reduced by 4h MACD top divergence, should a mirrored 4h MACD bottom divergence restore Core?",
        "- Bottom divergence definition: three confirmed lower 4h price swing lows with less-negative MACD histogram lows.",
        "",
        "## Full-Sample Default",
        "",
        "| Candidate | Return% | Calmar | MaxDD% | Active% | dRet | dCalmar | dMaxDD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in top.iterrows():
        lines.append(
            f"| {r['candidate']} | {r['return_pct']:.2f} | {r['calmar']:.3f} | {r['maxdd_pct']:.2f} | "
            f"{r['core_reduced_ratio_pct']:.2f} | {r['d_return_vs_budget_pct']:+.2f}pp | "
            f"{r['d_calmar_vs_budget']:+.3f} | {r['d_maxdd_vs_budget_improve_pct']:+.2f}pp |"
        )

    watch = [
        "immediate_release_hist_cross",
        "immediate_release_bottom_divergence",
        "immediate_release_bottom_or_hist_cross",
        "ema10_release_hist_cross",
        "ema10_release_bottom_divergence",
        "ema10_release_bottom_or_hist_cross",
    ]
    lines.extend(
        [
            "",
            "## Freeze-Date OOS",
            "",
            "| Split | Candidate | dRet | dCalmar | dMaxDD |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for _, r in oos[oos["candidate"].isin(watch)].iterrows():
        lines.append(
            f"| {r['split']} | {r['candidate']} | {r['d_return_vs_budget_pct']:+.2f}pp | "
            f"{r['d_calmar_vs_budget']:+.3f} | {r['d_maxdd_vs_budget_improve_pct']:+.2f}pp |"
        )

    lines.extend(
        [
            "",
            "## Key Months",
            "",
            "| Candidate | 2024-02 dRet | 2022-07 dRet | 2026-04 dRet | 2025-10 dRet |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for candidate in watch:
        sub = monthly[monthly["candidate"] == candidate].set_index("month")
        vals = []
        for month in ["2024-02", "2022-07", "2026-04", "2025-10"]:
            vals.append(float(sub.loc[month, "d_return_pct"]) if month in sub.index else float("nan"))
        lines.append(
            f"| {candidate} | {vals[0]:+.2f}pp | {vals[1]:+.2f}pp | {vals[2]:+.2f}pp | {vals[3]:+.2f}pp |"
        )

    lines.extend(
        [
            "",
            "## Event Burden",
            "",
            "| Candidate | Episodes | MedianDays | MaxDays |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for candidate in watch:
        sub = events[events["candidate"] == candidate]
        if sub.empty:
            continue
        lines.append(
            f"| {candidate} | {len(sub)} | {sub['days'].median():.2f} | {sub['days'].max():.2f} |"
        )

    lines.extend(
        [
            "",
            "## Readout",
            "",
            "- Bottom-divergence-only re-entry fails as the primary Core restoration rule. It keeps Core reduced for months, cutting return by more than `-660pp` vs budget despite improving headline MaxDD.",
            "- The event burden explains the failure: median reduced-Core duration expands from about `3.3-3.5` days to about `125` days, with a max near `295` days.",
            "- `bottom_or_hist_cross` is identical to the histogram-cross release in this sample, so bottom divergence adds no earlier useful restoration on top of the existing zero-axis rule.",
            "- Keep `ema10_release_hist_cross` as the best current Core TP refinement. Reject bottom-divergence-only re-entry for this branch.",
            "- Promotion status: none. This is a rejected release-rule diagnostic for the Core active profit-taking branch.",
        ]
    )
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    print("loading data...", flush=True)
    df_5m, df_4h = load_canonical_market_data()
    df_5m = ensure_datetime(df_5m)
    df_4h = ensure_datetime(df_4h)
    scenario = next(s for s in SCENARIOS if s["name"] == "default")
    commission_pct = float(scenario.get("formal_overrides", {}).get("commission_pct", 0.06))
    bundle = base_bundle(df_5m, df_4h, scenario)
    budget = combine_budget(bundle)
    idx = bundle["index"]

    d4 = ensure_datetime(df_4h).set_index("timestamp").sort_index()
    close = d4["close"].astype(float).reindex(idx).ffill()
    ema10 = ema(d4["close"].astype(float), 10).reindex(idx).ffill()

    top_sig = aligned_trigger_and_release(df_4h, idx, STRICT4H_SPEC, "hist_cross_below0")
    releases = release_signals(df_4h, idx)
    bottom_count = int(releases["bottom_divergence"].sum())

    candidate_reducers: Dict[str, pd.Series] = {}
    for release_name, release in releases.items():
        candidate_reducers[f"immediate_release_{release_name}"] = reducer_until_release(
            top_sig["trigger"], release, reduced_core=0.50
        )
        candidate_reducers[f"ema10_release_{release_name}"] = ema10_confirm_reducer(
            top_sig["trigger"], release, close, ema10
        )

    rows: List[Dict] = [row_for("default", "budget_baseline", budget, budget, budget)]
    results: Dict[str, Dict] = {"budget_baseline": budget}
    oos_rows: List[pd.DataFrame] = []
    monthly_rows: List[pd.DataFrame] = []
    event_rows: List[pd.DataFrame] = []

    for key, reducer in candidate_reducers.items():
        result = combine_core_reducer(bundle, reducer, commission_pct=commission_pct)
        result["combo_exposure"] = result["combo_exposure"].clip(upper=3.0)
        results[key] = result
        row = row_for("default", key, result, budget, budget, float((reducer < 0.999).mean()))
        row["core_reduced_ratio_pct"] = float((reducer < 0.999).mean() * 100.0)
        row["bottom_trigger_count"] = bottom_count
        rows.append(row)
        o = slice_metrics(result, budget)
        o["candidate"] = key
        oos_rows.append(o)
        monthly_rows.append(monthly_delta(result, budget, key))
        event_rows.append(reduced_episodes(key, reducer, result, budget))

    summary = pd.DataFrame(rows)
    oos = pd.concat(oos_rows, ignore_index=True)
    monthly = pd.concat(monthly_rows, ignore_index=True)
    events = pd.concat([x for x in event_rows if not x.empty], ignore_index=True)

    summary.to_csv(OUT_CSV, index=False)
    oos.to_csv(OUT_OOS, index=False)
    monthly.to_csv(OUT_MONTHLY, index=False)
    events.to_csv(OUT_EVENTS, index=False)
    OUT_JSON.write_text(
        json.dumps(
            {
                "bottom_trigger_count": bottom_count,
                "summary": summary.to_dict(orient="records"),
                "oos": oos.to_dict(orient="records"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_report(summary, oos, monthly, events)
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
