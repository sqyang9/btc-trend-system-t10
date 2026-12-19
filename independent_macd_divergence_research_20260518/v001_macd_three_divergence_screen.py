#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MACD three-swing divergence first-pass screen.

Independent research only.

Tests whether MACD three-point bearish divergence can:
- de-risk S1/S2 inside the budget-capped mainline
- protect the Phase 1/4 S1 1.5x attack
- support a Core hedge short without naked shorting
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
ALEX_DIR = ROOT / "independent_alex_buy_climax_research_20260518"
for path in [ROOT, HERE, PHASE_DIR, VCP_DIR, ALEX_DIR]:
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
from v001_phase_classifier_screen import build_phase_classifier
from v85_research_suite_v2 import ensure_datetime
from v123_formal_launch_and_layer2_weight_audit import SCENARIOS, base_bundle
from v007_phase14_s1_150_s2_residual_screen import build_vcp_multiplier, scale_sleeve
from v001_alex_buy_climax_screen import (
    add_core_hedge,
    combine_attack,
    combine_budget,
    oos_rows,
    package_combo,
    period_rows,
    row_for,
    simulate_core_hedge,
)


OUT_MD = HERE / "MACD_THREE_DIVERGENCE_SCREEN.md"
OUT_JSON = HERE / "macd_three_divergence_screen.json"
SUMMARY_CSV = HERE / "macd_three_divergence_summary.csv"
OOS_CSV = HERE / "macd_three_divergence_oos.csv"
PERIOD_CSV = HERE / "macd_three_divergence_periods.csv"


SIGNAL_SPECS: List[Dict] = [
    {
        "key": "macd4h_loose_h24",
        "timeframe": "4h",
        "left": 3,
        "right": 3,
        "lookback": 90,
        "hold_bars": 24,
        "price_step": 0.002,
        "require_hist_positive": False,
    },
    {
        "key": "macd4h_strict_h36",
        "timeframe": "4h",
        "left": 4,
        "right": 4,
        "lookback": 120,
        "hold_bars": 36,
        "price_step": 0.005,
        "require_hist_positive": True,
    },
    {
        "key": "macd1d_loose_h7d",
        "timeframe": "1d",
        "left": 2,
        "right": 2,
        "lookback": 120,
        "hold_days": 7,
        "price_step": 0.003,
        "require_hist_positive": False,
    },
    {
        "key": "macd1d_strict_h10d",
        "timeframe": "1d",
        "left": 2,
        "right": 2,
        "lookback": 180,
        "hold_days": 10,
        "price_step": 0.006,
        "require_hist_positive": True,
    },
]


CANDIDATES: List[Dict] = [
    {"key": "phase14_s1_150_residual", "kind": "attack_base", "signal": None},
    {"key": "macd4h_s1_080", "kind": "budget_reducer", "signal": "macd4h_loose_h24", "s1_mult": 0.80, "s2_mult": 1.00},
    {"key": "macd4h_s1s2_080", "kind": "budget_reducer", "signal": "macd4h_loose_h24", "s1_mult": 0.80, "s2_mult": 0.80},
    {"key": "macd1d_s1_080", "kind": "budget_reducer", "signal": "macd1d_loose_h7d", "s1_mult": 0.80, "s2_mult": 1.00},
    {"key": "macd1d_s1s2_080", "kind": "budget_reducer", "signal": "macd1d_loose_h7d", "s1_mult": 0.80, "s2_mult": 0.80},
    {"key": "macd4h_attack_guard100", "kind": "attack_guard", "signal": "macd4h_loose_h24", "guard_attack_cap": 1.00},
    {"key": "macd4h_attack_guard125", "kind": "attack_guard", "signal": "macd4h_loose_h24", "guard_attack_cap": 1.25},
    {"key": "macd1d_attack_guard100", "kind": "attack_guard", "signal": "macd1d_loose_h7d", "guard_attack_cap": 1.00},
    {"key": "macd1d_attack_guard125", "kind": "attack_guard", "signal": "macd1d_loose_h7d", "guard_attack_cap": 1.25},
    {"key": "macd4h_corehedge025", "kind": "core_hedge_budget", "signal": "macd4h_loose_h24", "hedge_ratio": 0.25},
    {"key": "macd4h_corehedge050", "kind": "core_hedge_budget", "signal": "macd4h_loose_h24", "hedge_ratio": 0.50},
    {"key": "macd1d_corehedge025", "kind": "core_hedge_budget", "signal": "macd1d_loose_h7d", "hedge_ratio": 0.25},
    {"key": "macd1d_corehedge050", "kind": "core_hedge_budget", "signal": "macd1d_loose_h7d", "hedge_ratio": 0.50},
    {"key": "macd4h_attack_guard100_corehedge025", "kind": "attack_guard_hedge", "signal": "macd4h_loose_h24", "guard_attack_cap": 1.00, "hedge_ratio": 0.25},
    {"key": "macd1d_attack_guard100_corehedge025", "kind": "attack_guard_hedge", "signal": "macd1d_loose_h7d", "guard_attack_cap": 1.00, "hedge_ratio": 0.25},
]


def macd_hist(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    macd = close.ewm(span=fast, adjust=False, min_periods=slow).mean() - close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    sig = macd.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return macd - sig


def daily_from_4h(df_4h: pd.DataFrame) -> pd.DataFrame:
    d4 = ensure_datetime(df_4h).set_index("timestamp").sort_index()
    return pd.DataFrame(
        {
            "open": d4["open"].resample("1D").first(),
            "high": d4["high"].resample("1D").max(),
            "low": d4["low"].resample("1D").min(),
            "close": d4["close"].resample("1D").last(),
        }
    ).dropna()


def confirmed_pivot(series: pd.Series, *, left: int, right: int, kind: str) -> pd.Series:
    window = int(left + right + 1)
    center = series.shift(right)
    if kind == "high":
        extreme = series.rolling(window, min_periods=window).max()
        return center.where(center >= extreme)
    if kind == "low":
        extreme = series.rolling(window, min_periods=window).min()
        return center.where(center <= extreme)
    raise ValueError(kind)


def three_top_divergence(
    close: pd.Series,
    hist: pd.Series,
    *,
    left: int,
    right: int,
    lookback: int,
    price_step: float,
    require_hist_positive: bool,
) -> pd.Series:
    pivot_price = confirmed_pivot(close, left=left, right=right, kind="high")
    pivot_hist = hist.shift(right).where(pivot_price.notna())
    trigger = pd.Series(False, index=close.index)
    pivot_rows: List[tuple[pd.Timestamp, float, float]] = []
    for ts in close.index:
        if pd.notna(pivot_price.loc[ts]) and pd.notna(pivot_hist.loc[ts]):
            pivot_rows.append((ts, float(pivot_price.loc[ts]), float(pivot_hist.loc[ts])))
        cutoff = ts - (close.index[1] - close.index[0]) * int(lookback) if len(close.index) > 1 else ts
        pivot_rows = [row for row in pivot_rows if row[0] >= cutoff]
        if len(pivot_rows) < 3:
            continue
        last3 = pivot_rows[-3:]
        p = [x[1] for x in last3]
        h = [x[2] for x in last3]
        higher_highs = (p[1] > p[0] * (1.0 + price_step)) and (p[2] > p[1] * (1.0 + price_step))
        weaker_hist = (h[1] < h[0]) and (h[2] < h[1])
        hist_ok = h[2] > 0.0 if require_hist_positive else True
        if higher_highs and weaker_hist and hist_ok:
            trigger.loc[ts] = True
    return trigger


def active_from_triggers(trigger: pd.Series, *, hold_bars: int) -> pd.Series:
    return trigger.astype(float).rolling(int(hold_bars), min_periods=1).max().astype(bool)


def build_macd_signals(df_4h: pd.DataFrame, idx_4h: pd.DatetimeIndex) -> pd.DataFrame:
    d4 = ensure_datetime(df_4h).set_index("timestamp").sort_index()
    out = pd.DataFrame({"timestamp": idx_4h})
    for spec in SIGNAL_SPECS:
        if spec["timeframe"] == "4h":
            frame = d4
            close = frame["close"].astype(float)
            hist = macd_hist(close)
            trigger = three_top_divergence(
                close,
                hist,
                left=int(spec["left"]),
                right=int(spec["right"]),
                lookback=int(spec["lookback"]),
                price_step=float(spec["price_step"]),
                require_hist_positive=bool(spec["require_hist_positive"]),
            )
            active = active_from_triggers(trigger.reindex(idx_4h).fillna(False), hold_bars=int(spec["hold_bars"]))
            out[f"{spec['key']}_trigger"] = trigger.reindex(idx_4h).fillna(False).astype(bool).to_numpy()
            out[f"{spec['key']}_active"] = active.to_numpy()
        else:
            frame = daily_from_4h(df_4h)
            close = frame["close"].astype(float)
            hist = macd_hist(close)
            trigger_d = three_top_divergence(
                close,
                hist,
                left=int(spec["left"]),
                right=int(spec["right"]),
                lookback=int(spec["lookback"]),
                price_step=float(spec["price_step"]),
                require_hist_positive=bool(spec["require_hist_positive"]),
            )
            active = pd.Series(False, index=idx_4h)
            idx_series = pd.Series(idx_4h, index=idx_4h)
            for day in trigger_d[trigger_d].index:
                start = day + pd.Timedelta(days=1)
                end = start + pd.Timedelta(days=int(spec["hold_days"]))
                active.loc[(idx_series >= start) & (idx_series < end)] = True
            out[f"{spec['key']}_trigger"] = idx_4h.normalize().isin(trigger_d[trigger_d].index).astype(bool)
            out[f"{spec['key']}_active"] = active.to_numpy()
    return out


def combine_budget_reducer(bundle: Dict, active: pd.Series, *, s1_mult: float, s2_mult: float) -> Dict:
    idx = bundle["index"]
    guard = active.reindex(idx).ffill().fillna(False).astype(bool)
    core_pnl = bundle["base_core_pnl"].reindex(idx).fillna(0.0).astype(float)
    core_weight = bundle["base_core_exposure"].reindex(idx).fillna(0.0).astype(float).clip(upper=1.0)
    s1_reducer = pd.Series(np.where(guard, float(s1_mult), 1.0), index=idx)
    s2_reducer = pd.Series(np.where(guard, float(s2_mult), 1.0), index=idx)
    s1_eq, s1_w = scale_sleeve(
        bundle["base_s1_equity"].reindex(idx).ffill().bfill().astype(float),
        bundle["base_s1_weight"].reindex(idx).fillna(0.0).astype(float),
        bundle["atr_scale_s1"].reindex(idx).ffill().fillna(1.0).astype(float) * s1_reducer,
        leg_cap=1.0,
    )
    s2_eq, s2_w = scale_sleeve(
        bundle["base_s2_equity"].reindex(idx).ffill().bfill().astype(float),
        bundle["base_s2_weight"].reindex(idx).fillna(0.0).astype(float),
        bundle["atr_scale_s2"].reindex(idx).ffill().fillna(1.0).astype(float) * s2_reducer,
        leg_cap=1.0,
    )
    return package_combo(bundle, core_pnl, core_weight, s1_eq, s1_w, s2_eq, s2_w)


def evaluate_scenario(
    df_5m: pd.DataFrame,
    df_4h: pd.DataFrame,
    phase_df: pd.DataFrame,
    features: pd.DataFrame,
    macd_df: pd.DataFrame,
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
    signals = {
        spec["key"]: macd_df.set_index("timestamp")[f"{spec['key']}_active"].reindex(idx).ffill().fillna(False).astype(bool)
        for spec in SIGNAL_SPECS
    }
    diagnostics = {
        spec["key"]: {
            "trigger_ratio_pct": float(
                macd_df.set_index("timestamp")[f"{spec['key']}_trigger"].reindex(idx).ffill().fillna(False).mean() * 100.0
            ),
            "active_ratio_pct": float(signals[spec["key"]].mean() * 100.0),
        }
        for spec in SIGNAL_SPECS
    }
    for spec in CANDIDATES[1:]:
        active = signals[spec["signal"]]
        if spec["kind"] == "budget_reducer":
            result = combine_budget_reducer(bundle, active, s1_mult=float(spec["s1_mult"]), s2_mult=float(spec["s2_mult"]))
            ref = budget
        elif spec["kind"] == "attack_guard":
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
        "# MACD Three-Swing Divergence Screen",
        "",
        "- Scope: independent research only; locked mainline is unchanged.",
        "- Signal: three confirmed higher price swing highs with weakening MACD histogram.",
        "- Top divergence is tested as S1/S2 de-risk, S1 1.5x attack guard, and Core hedge.",
        "",
        "## Signal Coverage",
        "",
        "| Signal | Trigger% | Active% |",
        "| --- | ---: | ---: |",
    ]
    for key, info in diagnostics.items():
        lines.append(f"| {key} | {info['trigger_ratio_pct']:.2f} | {info['active_ratio_pct']:.2f} |")
    order = ["budget_baseline"] + [c["key"] for c in CANDIDATES]
    lines.extend(["", "## Scenario Readout", "", "| Scenario | Candidate | Return% | Calmar | MaxDD% | PeakGross% | PeakNet% | HedgeActive% | dRet vs Budget | dCalmar vs Ref | dMaxDD vs Ref |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for scenario in ["default", "stress", "harsh_friction"]:
        for key in order:
            row = summary[(summary["scenario"] == scenario) & (summary["candidate"] == key)]
            if row.empty:
                continue
            r = row.iloc[0]
            lines.append(
                f"| {scenario} | {key} | {r['return_pct']:.2f} | {r['calmar']:.3f} | {r['maxdd_pct']:.2f} | "
                f"{r['peak_gross_exp_pct']:.2f} | {r['peak_net_exp_pct']:.2f} | {r['hedge_active_ratio_pct']:.2f} | "
                f"{r['d_return_vs_budget_pct']:+.2f}pp | {r['d_calmar_vs_ref']:+.3f} | {r['d_maxdd_vs_ref_improve_pct']:+.2f}pp |"
            )
    lines.extend(["", "## Freeze-Date OOS", "", "| Split | Candidate | dRet vs Budget | dCalmar vs Budget | dMaxDD vs Budget | dRet vs Ref | dCalmar vs Ref | dMaxDD vs Ref |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for _, r in oos.iterrows():
        lines.append(
            f"| {r['split']} | {r['candidate']} | {r['d_return_vs_budget_pct']:+.2f}pp | "
            f"{r['d_calmar_vs_budget']:+.3f} | {r['d_maxdd_vs_budget_improve_pct']:+.2f}pp | "
            f"{r['d_return_vs_reference_pct']:+.2f}pp | {r['d_calmar_vs_reference']:+.3f} | {r['d_maxdd_vs_reference_improve_pct']:+.2f}pp |"
        )
    lines.extend(["", "## Focus Period Returns", "", "| Period | Candidate | Return% | dRet vs Budget | dRet vs Attack |", "| --- | --- | ---: | ---: | ---: |"])
    show = periods[periods["candidate"].isin(["budget_baseline", "phase14_s1_150_residual", "macd4h_attack_guard100", "macd1d_attack_guard100", "macd4h_corehedge025", "macd1d_corehedge025"])]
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
            "- Budget reducer rows should be judged against `budget_baseline`.",
            "- Attack guard rows should be judged against `phase14_s1_150_residual`.",
            "- Core hedge rows are hedge-only, never naked short.",
        ]
    )
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    df_5m, df_4h = load_canonical_market_data()
    df_5m = ensure_datetime(df_5m)
    df_4h = ensure_datetime(df_4h)
    phase_df = build_phase_classifier(df_4h)
    features = build_christian_vcp_features(df_4h)
    idx = base_bundle(df_5m, df_4h, next(s for s in SCENARIOS if s["name"] == "default"))["index"]
    macd_df = build_macd_signals(df_4h, idx)

    all_rows: List[Dict] = []
    scenario_results: Dict[str, Dict] = {}
    diagnostics_default: Dict = {}
    for scenario in SCENARIOS:
        evaluated = evaluate_scenario(df_5m, df_4h, phase_df, features, macd_df, scenario)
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
