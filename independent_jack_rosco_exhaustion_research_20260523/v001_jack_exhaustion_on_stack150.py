#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Jack Rosco four-stochastic exhaustion signals on stack150.

Independent research only. This tests the untested Jack Rosco "four stochastic
exhaustion + fast divergence turn" idea as a Core quality overlay:

- bottom exhaustion can arm early Core re-entry, still requiring EMA20 reclaim
- top exhaustion can temporarily reduce the already-staged Core leg

No naked reversal sleeve is created.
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
OUT_MD = HERE / "JACK_EXHAUSTION_ON_STACK150.md"
OUT_SUMMARY = HERE / "jack_exhaustion_summary.csv"
OUT_OOS = HERE / "jack_exhaustion_oos.csv"
OUT_EVENTS = HERE / "jack_exhaustion_events.csv"
OUT_JSON = HERE / "jack_exhaustion.json"

for path in [
    ROOT,
    ROOT / "independent_stack_research_20260519",
    ROOT / "independent_bitlanglang_phase_research_20260517",
    ROOT / "independent_christian_vcp_research_20260516",
    ROOT / "independent_profit_taking_research_20260518",
]:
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
from independent_bitlanglang_phase_research_20260517.v001_phase_classifier_screen import build_phase_classifier
from independent_bitlanglang_phase_research_20260517.v007_phase14_s1_150_s2_residual_screen import build_vcp_multiplier
from independent_christian_vcp_research_20260516.v001_christian_vcp_s1_filter_screen import build_christian_vcp_features
from independent_profit_taking_research_20260518.v005_core_riskoff_bottom_reentry import build_bottom_signal
from independent_profit_taking_research_20260518.v006_core_riskoff_half_bottom_stack import build_tp_reducer
from independent_stack_research_20260519.v001_core_s1_s2_candidate_stack import SLEEVE_SPECS, combine_stack
from independent_stack_research_20260519.v002_core_bottom_quality_filters import build_filtered_bottom_trace
from v85_research_suite_v2 import ensure_datetime
from v90_addon_grading_study import INIT_EQUITY
from v90_asset_management_system_aligned import compute_metrics
from v90_asset_management_system_aligned import current_research_optimal as riskoff_current_research_optimal
from v90_asset_management_system_aligned import simulate_core
from v91_exposure_engine_e1_constant_mapping import extended_metrics
from v123_formal_launch_and_layer2_weight_audit import ADOPTED_SPEC, SCENARIOS, base_bundle


def stochastic_k(close: pd.Series, high: pd.Series, low: pd.Series, period: int, smooth: int) -> pd.Series:
    lowest = low.rolling(period, min_periods=max(3, period // 2)).min()
    highest = high.rolling(period, min_periods=max(3, period // 2)).max()
    raw = 100.0 * (close - lowest) / (highest - lowest).replace(0.0, np.nan)
    return raw.rolling(smooth, min_periods=max(1, smooth // 2)).mean().clip(lower=0.0, upper=100.0)


def build_jack_exhaustion_features(df_4h: pd.DataFrame) -> pd.DataFrame:
    d4 = ensure_datetime(df_4h).set_index("timestamp").sort_index()
    close = d4["close"].astype(float)
    high = d4["high"].astype(float)
    low = d4["low"].astype(float)
    out = pd.DataFrame(index=d4.index)
    out["close"] = close
    out["high"] = high
    out["low"] = low
    out["k9"] = stochastic_k(close, high, low, 9, 3)
    out["k14"] = stochastic_k(close, high, low, 14, 3)
    out["k44"] = stochastic_k(close, high, low, 44, 1)
    out["k60"] = stochastic_k(close, high, low, 60, 11)
    return out


def jack_bottom_signal(features: pd.DataFrame, *, threshold: float, lookback: int, delta: float) -> pd.Series:
    all_os = (features[["k9", "k14", "k44", "k60"]] <= float(threshold)).all(axis=1)
    os_recent = all_os.rolling(6, min_periods=1).max().fillna(False).astype(bool)
    price_new_low = features["low"] <= features["low"].shift(1).rolling(int(lookback), min_periods=20).min()
    fast_higher_low = features["k9"] >= features["k9"].shift(1).rolling(int(lookback), min_periods=20).min() + float(delta)
    fast_turn_up = features["k9"] > features["k9"].shift(1)
    return (os_recent & price_new_low & fast_higher_low & fast_turn_up).fillna(False).astype(bool)


def jack_top_signal(features: pd.DataFrame, *, threshold: float, lookback: int, delta: float) -> pd.Series:
    all_ob = (features[["k9", "k14", "k44", "k60"]] >= float(threshold)).all(axis=1)
    ob_recent = all_ob.rolling(6, min_periods=1).max().fillna(False).astype(bool)
    price_new_high = features["high"] >= features["high"].shift(1).rolling(int(lookback), min_periods=20).max()
    fast_lower_high = features["k9"] <= features["k9"].shift(1).rolling(int(lookback), min_periods=20).max() - float(delta)
    fast_turn_down = features["k9"] < features["k9"].shift(1)
    return (ob_recent & price_new_high & fast_lower_high & fast_turn_down).fillna(False).astype(bool)


def reducer_until_release(features: pd.DataFrame, top: pd.Series, *, reduced_core: float, release_k: float, max_hold: int) -> pd.Series:
    idx = features.index
    top = top.reindex(idx).fillna(False).astype(bool)
    out = pd.Series(1.0, index=idx, dtype=float)
    active = False
    age = 0
    for ts in idx:
        if bool(top.loc[ts]):
            active = True
            age = 0
        if active:
            out.loc[ts] = float(reduced_core)
            age += 1
            if float(features.loc[ts, "k9"]) <= float(release_k) or age > int(max_hold):
                active = False
                age = 0
    return out


def simulate_core_for_bottom(df_5m: pd.DataFrame, df_4h: pd.DataFrame, bundle: Dict, phase_df: pd.DataFrame, scenario: Dict, bottom: pd.Series) -> Dict:
    riskoff_params = riskoff_current_research_optimal(**scenario["riskoff_overrides"])
    indicators = bundle["core_indicators_4h"]
    instability = bundle["core_instability_4h"]["instability_state"]
    phase = phase_df.set_index("timestamp")["phase"].reindex(indicators.index).ffill().bfill().astype(int)
    tp = build_tp_reducer(df_4h, indicators.index).reindex(indicators.index).ffill().fillna(1.0)
    trace = build_filtered_bottom_trace(
        indicators,
        ADOPTED_SPEC,
        instability,
        bottom.reindex(indicators.index).fillna(False).astype(bool),
        phase,
        confirm="ema20",
        phase6_veto=False,
        max_wait=30,
    )
    target = trace["weight"].astype(float) * tp
    core = simulate_core(df_5m, df_4h, target, riskoff_params, riskoff_params.entry_execution_mode)
    return {
        "equity": core["equity"]["equity"].astype(float),
        "exposure": core["equity"]["exposure"].astype(float),
        "trace": trace,
    }


def apply_core_reducer(core: Dict, reducer: pd.Series) -> Dict:
    idx = core["equity"].index
    mult = reducer.reindex(idx).ffill().fillna(1.0).astype(float)
    pnl = core["equity"].astype(float).diff().fillna(0.0) * mult.shift(1).fillna(1.0)
    equity = (INIT_EQUITY + pnl.cumsum()).astype(float)
    exposure = core["exposure"].astype(float).reindex(idx).ffill().fillna(0.0) * mult
    return {"equity": equity, "exposure": exposure.clip(lower=0.0, upper=1.0)}


def metrics_row(scenario: str, candidate: str, result: Dict, baseline: Dict, extra: Dict | None = None) -> Dict:
    m = result["metrics"]
    b = baseline["metrics"]
    row = {
        "scenario": scenario,
        "candidate": candidate,
        "return_pct": float(m["TotalReturn_pct"]),
        "sharpe": float(m["Sharpe"]),
        "calmar": float(m["Calmar"]),
        "maxdd_pct": float(m["MaxDD_pct"]),
        "d_return_pp": float(m["TotalReturn_pct"] - b["TotalReturn_pct"]),
        "d_sharpe": float(m["Sharpe"] - b["Sharpe"]),
        "d_calmar": float(m["Calmar"] - b["Calmar"]),
        "d_maxdd_improve_pp": float(abs(b["MaxDD_pct"]) - abs(m["MaxDD_pct"])),
    }
    if extra:
        row.update(extra)
    return row


def slice_metrics(result: Dict, start: pd.Timestamp) -> Dict:
    eq = result["combo_equity"].loc[start:]
    ex = result["combo_exposure"].loc[start:]
    if len(eq) < 50:
        return {}
    return extended_metrics({"combo_equity": eq, "combo_metrics": compute_metrics(eq, ex)})


def build_stack(bundle: Dict, core: Dict, phase_df: pd.DataFrame, vcp_mult: pd.Series) -> Dict:
    stack_spec = next(s for s in SLEEVE_SPECS if s["key"] == "phase14_s1_150_s2_residual")
    return combine_stack(bundle, core["equity"], core["exposure"], phase_df, stack_spec, vcp_mult)


def evaluate_scenario(df_5m: pd.DataFrame, df_4h: pd.DataFrame, phase_df: pd.DataFrame, vcp_features: pd.DataFrame, jack_features: pd.DataFrame, scenario: Dict) -> Dict:
    print(f"evaluating {scenario['name']}...", flush=True)
    bundle = base_bundle(df_5m, df_4h, scenario)
    idx4 = bundle["core_indicators_4h"].index
    vcp_mult = build_vcp_multiplier(df_4h, bundle, vcp_features, scenario)

    macd_bottom = build_bottom_signal(df_4h, idx4)
    jack_bottom = jack_bottom_signal(jack_features, threshold=25, lookback=60, delta=5).reindex(idx4).fillna(False).astype(bool)
    jack_bottom_recent = jack_bottom.rolling(18, min_periods=1).max().fillna(False).astype(bool)
    jack_top = jack_top_signal(jack_features, threshold=75, lookback=60, delta=5).reindex(idx4).fillna(False).astype(bool)

    core_base = simulate_core_for_bottom(df_5m, df_4h, bundle, phase_df, scenario, macd_bottom)
    baseline = build_stack(bundle, core_base, phase_df, vcp_mult)
    rows = [metrics_row(scenario["name"], "stack150_bottom_ema20_baseline", baseline, baseline)]
    results = {"stack150_bottom_ema20_baseline": baseline}

    bottom_specs = {
        "bottom_macd_and_jack_recent_ema20": macd_bottom & jack_bottom_recent,
        "bottom_macd_or_jack_ema20": macd_bottom | jack_bottom,
        "bottom_jack_only_ema20": jack_bottom,
    }
    for key, bottom in bottom_specs.items():
        print(f"  bottom variant {key}", flush=True)
        core = simulate_core_for_bottom(df_5m, df_4h, bundle, phase_df, scenario, bottom)
        result = build_stack(bundle, core, phase_df, vcp_mult)
        extra = {
            "jack_bottom_count": int(jack_bottom.sum()),
            "macd_bottom_count": int(macd_bottom.sum()),
            "bottom_used_count": int(core["trace"]["bottom_used"].sum()),
            "top_used_count": 0,
            "core_reduced_ratio_pct": 0.0,
        }
        rows.append(metrics_row(scenario["name"], key, result, baseline, extra))
        results[key] = result

    for reduced_core in [0.75, 0.50]:
        reducer = reducer_until_release(jack_features.reindex(idx4).ffill(), jack_top, reduced_core=reduced_core, release_k=50, max_hold=18)
        core = apply_core_reducer(core_base, reducer)
        key = f"top_jack_reduce_core{int(reduced_core * 100)}_until_k50_or18"
        result = build_stack(bundle, core, phase_df, vcp_mult)
        extra = {
            "jack_bottom_count": int(jack_bottom.sum()),
            "macd_bottom_count": int(macd_bottom.sum()),
            "bottom_used_count": int(core_base["trace"]["bottom_used"].sum()),
            "top_used_count": int(jack_top.sum()),
            "core_reduced_ratio_pct": float((reducer < 0.999).mean() * 100.0),
        }
        rows.append(metrics_row(scenario["name"], key, result, baseline, extra))
        results[key] = result
    return {"rows": rows, "results": results, "signals": {"jack_bottom": jack_bottom, "jack_top": jack_top, "macd_bottom": macd_bottom}}


def oos_rows(default_results: Dict[str, Dict]) -> pd.DataFrame:
    baseline = default_results["stack150_bottom_ema20_baseline"]
    rows: List[Dict] = []
    for label, start in [
        ("wf_2021_plus", pd.Timestamp("2021-01-01", tz="UTC")),
        ("wf_2022_plus", pd.Timestamp("2022-01-01", tz="UTC")),
        ("wf_2023_plus", pd.Timestamp("2023-01-01", tz="UTC")),
        ("wf_2024_plus", pd.Timestamp("2024-01-01", tz="UTC")),
        ("wf_2025_plus", pd.Timestamp("2025-01-01", tz="UTC")),
    ]:
        b = slice_metrics(baseline, start)
        if not b:
            continue
        for key, result in default_results.items():
            if key == "stack150_bottom_ema20_baseline":
                continue
            c = slice_metrics(result, start)
            if not c:
                continue
            rows.append(
                {
                    "split": label,
                    "candidate": key,
                    "d_return_pp": float(c["TotalReturn_pct"] - b["TotalReturn_pct"]),
                    "d_sharpe": float(c["Sharpe"] - b["Sharpe"]),
                    "d_calmar": float(c["Calmar"] - b["Calmar"]),
                    "d_maxdd_improve_pp": float(abs(b["MaxDD_pct"]) - abs(c["MaxDD_pct"])),
                }
            )
    return pd.DataFrame(rows)


def event_table(signals: Dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for name, sig in signals.items():
        for ts in sig[sig].index:
            rows.append({"timestamp": ts, "signal": name})
    return pd.DataFrame(rows)


def write_report(summary: pd.DataFrame, oos: pd.DataFrame) -> None:
    default = summary[summary["scenario"] == "default"]
    ranked = default[default["candidate"] != "stack150_bottom_ema20_baseline"].sort_values(
        ["d_calmar", "d_return_pp", "d_maxdd_improve_pp"], ascending=[False, False, False]
    )
    best = ranked.iloc[0]
    oos_best = oos[oos["candidate"] == best["candidate"]]
    scenario_best = summary[summary["candidate"] == best["candidate"]]
    robust = bool((scenario_best["d_calmar"] > 0).all())
    recent = oos_best[oos_best["split"] == "wf_2025_plus"]
    recent_ok = bool(not recent.empty and recent.iloc[0]["d_calmar"] > 0 and recent.iloc[0]["d_return_pp"] >= 0)
    if best["d_calmar"] > 0 and best["d_return_pp"] > 0 and robust and recent_ok:
        verdict = "RESEARCH_FOLLOW_UP"
    elif best["d_calmar"] > 0 and best["d_return_pp"] > 0:
        verdict = "WEAK_RESEARCH_FOLLOW_UP_NOT_MAINLINE"
    else:
        verdict = "NO_MAINLINE_HOMEWORK_YET"

    lines = [
        "# Jack Exhaustion On Stack150",
        "",
        "- Scope: independent research only; staged and locked mainlines are unchanged.",
        "- Base: `stack150_bottom_ema20_reclaim_plus_tp`.",
        "- Signal: four stochastic exhaustion using K(9,3), K(14,3), K(44,1), K(60,11), plus fast-K divergence turn.",
        "- Bottom usage: replace or augment MACD bottom arm, still requiring EMA20 reclaim.",
        "- Top usage: reduce Core only; no naked short/reversal sleeve.",
        "",
        "## Default Ranking",
        "",
        "| Candidate | dReturn | dSharpe | dCalmar | dMaxDD | Bottom used | Top used | Core reduced |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in ranked.iterrows():
        lines.append(
            f"| `{r['candidate']}` | {r['d_return_pp']:+.2f}pp | {r['d_sharpe']:+.3f} | "
            f"{r['d_calmar']:+.3f} | {r['d_maxdd_improve_pp']:+.2f}pp | "
            f"{int(r.get('bottom_used_count', 0))} | {int(r.get('top_used_count', 0))} | {r.get('core_reduced_ratio_pct', 0.0):.2f}% |"
        )
    lines.extend(
        [
            "",
            "## Best Candidate OOS",
            "",
            f"- Best default candidate: `{best['candidate']}`.",
            "",
            "| Split | dReturn | dSharpe | dCalmar | dMaxDD |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in oos_best.iterrows():
        lines.append(
            f"| {r['split']} | {r['d_return_pp']:+.2f}pp | {r['d_sharpe']:+.3f} | "
            f"{r['d_calmar']:+.3f} | {r['d_maxdd_improve_pp']:+.2f}pp |"
        )
    lines.extend(
        [
            "",
            "## Readout",
            "",
            f"- Verdict: `{verdict}`.",
            "- Interpretation: Jack exhaustion is allowed only as an overlay if it improves recent splits and stress/harsh Calmar; otherwise it is considered overlapping with existing MACD bottom/top logic.",
        ]
    )
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    print("loading canonical data...", flush=True)
    df_5m, df_4h = load_canonical_market_data()
    df_5m = ensure_datetime(df_5m)
    df_4h = ensure_datetime(df_4h)
    phase_df = build_phase_classifier(df_4h)
    vcp_features = build_christian_vcp_features(df_4h)
    jack_features = build_jack_exhaustion_features(df_4h)

    all_rows: List[Dict] = []
    default_results: Dict[str, Dict] = {}
    default_signals: Dict[str, pd.Series] = {}
    for scenario in SCENARIOS:
        evaluated = evaluate_scenario(df_5m, df_4h, phase_df, vcp_features, jack_features, scenario)
        all_rows.extend(evaluated["rows"])
        if scenario["name"] == "default":
            default_results = evaluated["results"]
            default_signals = evaluated["signals"]

    summary = pd.DataFrame(all_rows)
    oos = oos_rows(default_results)
    events = event_table(default_signals)
    summary.to_csv(OUT_SUMMARY, index=False)
    oos.to_csv(OUT_OOS, index=False)
    events.to_csv(OUT_EVENTS, index=False)
    OUT_JSON.write_text(
        json.dumps({"summary": summary.to_dict("records"), "oos": oos.to_dict("records")}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_report(summary, oos)
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
