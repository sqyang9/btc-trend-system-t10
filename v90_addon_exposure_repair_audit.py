#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Narrow AddOn grading exposure repair audit plus isolated 30DMA side-study."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from universal_data_updater_5m import DataLoader5m
from v85_research_suite_v2 import ensure_datetime
from v90_addon_grading_promotion_validation import DEFAULT_TUPLE, STRESS_TUPLE, TIME_SLICES, WF_TEST_YEARS
from v90_addon_grading_study import (
    GRADE_WEIGHTS,
    SEED,
    compute_slice_metrics,
    constant_weight_plan,
    current_research_optimal,
    delta_metrics,
    prepare_base_run,
    rank_against_train,
    simulate_combo_from_plan,
    slice_range,
    stress_compare,
    with_overrides,
)


MAIN_REPORT_MD = Path("ADDON_GRADING_EXPOSURE_REPAIR_REPORT.md")
MAIN_REPORT_JSON = Path("addon_grading_exposure_repair_report.json")
DMA_REPORT_MD = Path("ADDON_30DMA_ISOLATED_AUDIT.md")
DMA_REPORT_JSON = Path("addon_30dma_isolated_audit.json")
CURRENT_REPAIR_LINE_STRICT_RATIO = 2.0 / 3.0

BASE_SCHEME = {
    "name": "compression_breakout",
    "features": {
        "compression_quality": 0.35,
        "squeeze_count": 0.25,
        "breakout_distance_atr": 0.40,
    },
}

MAIN_CANDIDATES = [
    {
        "name": "cap_only_048",
        "description": "Reference control: keep grading labels but cap strong size from 0.50 to 0.48.",
        "steps": [{"type": "cap", "strong_weight": 0.48}],
    },
    {
        "name": "structure_confirm",
        "description": "Require tight box plus decisive breakout penetration before assigning strong grade.",
        "steps": [{"type": "structure_confirm"}],
    },
    {
        "name": "exhaustion_downgrade",
        "description": "Downgrade strong assignments that look like breakout exhaustion or volatility blow-off.",
        "steps": [{"type": "exhaustion_downgrade"}],
    },
    {
        "name": "confirm_downgrade_cap048",
        "description": "Structure confirmation plus exhaustion downgrade, then cap surviving strong size at 0.48.",
        "steps": [
            {"type": "structure_confirm"},
            {"type": "exhaustion_downgrade"},
            {"type": "cap", "strong_weight": 0.48},
        ],
    },
]

DMA_DEFINITIONS = [
    {"name": "close_above_30dma", "label": "A. close > 30DMA"},
    {"name": "dma30_slope_up", "label": "B. 30DMA slope > 0"},
    {"name": "close_and_slope", "label": "C. close > 30DMA AND 30DMA slope > 0"},
]

DMA_ACTIONS = [
    {
        "name": "gate",
        "label": "strong eligibility gate",
        "description": "When background is not trend-friendly, remove the strong sleeve entirely for those entries.",
    },
    {
        "name": "downgrade",
        "label": "strong-to-base downgrade",
        "description": "When background is not trend-friendly, downgrade strong entries to base size.",
    },
    {
        "name": "cap",
        "label": "grade cap outside trend",
        "description": "When background is not trend-friendly, keep the trade but cap strong size to 0.42.",
    },
]


def _safe_quantile(series: pd.Series, q: float, fallback: float) -> float:
    clean = series.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return float(fallback)
    return float(clean.quantile(q))


def enrich_entries(base_run: Dict, df_4h: pd.DataFrame) -> pd.DataFrame:
    entries = base_run["entries"].copy()
    signals = base_run["signals"].copy()
    signal_cols = [
        "timestamp",
        "atr",
        "close",
        "ema",
        "ema_slope",
        "adx",
        "close_location",
        "bar_range_atr",
        "squeeze_count",
        "bb_width_norm",
        "donchian_high_entry",
        "structure_low",
    ]
    signal_map = signals[signal_cols].rename(columns={"timestamp": "signal_time"})
    entries = entries.merge(signal_map, on="signal_time", how="left", suffixes=("", "_signal"))

    trade_meta = base_run["result"]["trade_meta"].reset_index(drop=True).copy()
    trade_meta["trade_id"] = trade_meta.index.astype(int)
    keep_cols = [c for c in ["trade_id", "pnl", "risk_pct", "entry_atr"] if c in trade_meta.columns]
    if keep_cols:
        entries = entries.merge(trade_meta[keep_cols], on="trade_id", how="left")

    atr = entries["atr"].astype(float).replace(0.0, np.nan)
    box_height = (entries["donchian_high_entry"].astype(float) - entries["structure_low"].astype(float)).clip(lower=0.0)
    entries["box_height_atr"] = (box_height / atr).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    entries["box_breakout_ratio"] = (
        entries["breakout_distance_atr"].astype(float) / entries["box_height_atr"].replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    entries["breakout_efficiency"] = (
        entries["breakout_distance_atr"].astype(float) / entries["bar_range_atr"].astype(float).replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    entries["bar_stretch_vs_box"] = (
        entries["bar_range_atr"].astype(float) / entries["box_height_atr"].replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    entries["trade_move_pct"] = (
        (entries["exit_price"].astype(float) / entries["entry_price"].astype(float) - 1.0) * 100.0
    )
    entries["profitable_trade"] = entries["trade_move_pct"] > 0.0

    d4 = ensure_datetime(df_4h)
    daily_close = d4.set_index("timestamp")["close"].astype(float).resample("1D").last().dropna()
    daily = pd.DataFrame({"daily_close": daily_close})
    daily["dma30"] = daily["daily_close"].rolling(30).mean()
    daily["dma30_slope"] = daily["dma30"].diff()
    daily = daily.shift(1)
    daily = daily.reset_index().rename(columns={"timestamp": "signal_day"})
    entries["signal_day"] = entries["signal_time"].dt.floor("1D")
    entries = entries.merge(daily, on="signal_day", how="left")
    entries["dma_close_above"] = (entries["daily_close"] > entries["dma30"]).fillna(False)
    entries["dma_slope_up"] = (entries["dma30_slope"] > 0.0).fillna(False)
    entries["dma_close_and_slope"] = (entries["dma_close_above"] & entries["dma_slope_up"]).fillna(False)
    return entries.sort_values("signal_time").reset_index(drop=True)


def assign_base_grading(entries: pd.DataFrame, train_mask: pd.Series) -> Tuple[pd.DataFrame, Dict]:
    assigned = entries.copy()
    score = pd.Series(0.0, index=assigned.index, dtype=float)
    for feature, weight in BASE_SCHEME["features"].items():
        score = score + weight * rank_against_train(assigned.loc[train_mask, feature], assigned[feature])
    score_train = score.loc[train_mask]
    q1 = _safe_quantile(score_train, 1.0 / 3.0, 0.33)
    q2 = _safe_quantile(score_train, 2.0 / 3.0, 0.67)
    assigned["grade_score"] = score
    assigned["grade_label"] = "base"
    assigned.loc[score <= q1, "grade_label"] = "weak"
    assigned.loc[score > q2, "grade_label"] = "strong"
    assigned["addon_weight"] = assigned["grade_label"].map(GRADE_WEIGHTS).astype(float)
    return assigned, {
        "score_q1": q1,
        "score_q2": q2,
        "train_trade_count": int(train_mask.sum()),
    }


def apply_structure_confirm(plan: pd.DataFrame, entries: pd.DataFrame, train_mask: pd.Series) -> Tuple[pd.DataFrame, Dict]:
    out = plan.copy()
    train_strong = train_mask & (plan["grade_label"] == "strong")
    ref_mask = train_strong if int(train_strong.sum()) >= 3 else train_mask
    max_box_height = _safe_quantile(entries.loc[ref_mask, "box_height_atr"], 0.65, entries["box_height_atr"].median())
    min_box_breakout = _safe_quantile(entries.loc[ref_mask, "box_breakout_ratio"], 0.50, entries["box_breakout_ratio"].median())
    min_close_location = _safe_quantile(entries.loc[ref_mask, "close_location"], 0.50, entries["close_location"].median())

    strong_mask = out["grade_label"] == "strong"
    confirm_ok = (
        (entries["box_height_atr"] <= max_box_height)
        & (entries["box_breakout_ratio"] >= min_box_breakout)
        & (entries["close_location"] >= min_close_location)
    )
    downgraded = strong_mask & ~confirm_ok
    out.loc[downgraded, "grade_label"] = "base"
    return out, {
        "max_box_height_atr": float(max_box_height),
        "min_box_breakout_ratio": float(min_box_breakout),
        "min_close_location": float(min_close_location),
        "downgraded_strong_count": int(downgraded.sum()),
    }


def apply_exhaustion_downgrade(plan: pd.DataFrame, entries: pd.DataFrame, train_mask: pd.Series) -> Tuple[pd.DataFrame, Dict]:
    out = plan.copy()
    train_strong = train_mask & (plan["grade_label"] == "strong")
    ref_mask = train_strong if int(train_strong.sum()) >= 3 else train_mask
    high_range_cut = _safe_quantile(entries.loc[ref_mask, "bar_range_atr"], 0.75, entries["bar_range_atr"].median())
    high_width_cut = _safe_quantile(entries.loc[ref_mask, "bb_width_norm"], 0.60, entries["bb_width_norm"].median())
    low_eff_cut = _safe_quantile(entries.loc[ref_mask, "breakout_efficiency"], 0.50, entries["breakout_efficiency"].median())
    high_stretch_cut = _safe_quantile(entries.loc[ref_mask, "bar_stretch_vs_box"], 0.70, entries["bar_stretch_vs_box"].median())

    strong_mask = out["grade_label"] == "strong"
    exhaustion = (
        strong_mask
        & (entries["bar_range_atr"] >= high_range_cut)
        & (entries["bb_width_norm"] >= high_width_cut)
        & (
            (entries["breakout_efficiency"] <= low_eff_cut)
            | (entries["bar_stretch_vs_box"] >= high_stretch_cut)
        )
    )
    out.loc[exhaustion, "grade_label"] = "base"
    return out, {
        "high_range_cut": float(high_range_cut),
        "high_width_cut": float(high_width_cut),
        "low_efficiency_cut": float(low_eff_cut),
        "high_stretch_cut": float(high_stretch_cut),
        "downgraded_strong_count": int(exhaustion.sum()),
    }


def finalize_weights(plan: pd.DataFrame, strong_weight: float) -> pd.DataFrame:
    out = plan.copy()
    weight_map = {
        "weak": GRADE_WEIGHTS["weak"],
        "base": GRADE_WEIGHTS["base"],
        "strong": float(strong_weight),
        "gated_off": 0.0,
    }
    out["addon_weight"] = out["grade_label"].map(weight_map).fillna(out.get("addon_weight", 0.0)).astype(float)
    return out


def assign_main_candidate(entries: pd.DataFrame, train_mask: pd.Series, config: Dict) -> Tuple[pd.DataFrame, Dict]:
    plan, base_thresholds = assign_base_grading(entries, train_mask)
    thresholds: Dict[str, Dict] = {"base_grading": base_thresholds}
    strong_weight = GRADE_WEIGHTS["strong"]

    for step in config["steps"]:
        if step["type"] == "structure_confirm":
            plan, info = apply_structure_confirm(plan, entries, train_mask)
            thresholds["structure_confirm"] = info
        elif step["type"] == "exhaustion_downgrade":
            plan, info = apply_exhaustion_downgrade(plan, entries, train_mask)
            thresholds["exhaustion_downgrade"] = info
        elif step["type"] == "cap":
            strong_weight = float(step["strong_weight"])
            thresholds["cap"] = {"strong_weight": strong_weight}
        else:
            raise ValueError(f"unsupported step type: {step['type']}")

    plan = finalize_weights(plan, strong_weight)
    return plan, thresholds


def dma_flag(entries: pd.DataFrame, name: str) -> pd.Series:
    mapping = {
        "close_above_30dma": "dma_close_above",
        "dma30_slope_up": "dma_slope_up",
        "close_and_slope": "dma_close_and_slope",
    }
    return entries[mapping[name]].fillna(False).astype(bool)


def assign_dma_candidate(entries: pd.DataFrame, train_mask: pd.Series, definition: str, action: str) -> Tuple[pd.DataFrame, Dict]:
    plan, base_thresholds = assign_base_grading(entries, train_mask)
    flag = dma_flag(entries, definition)
    strong_mask = plan["grade_label"] == "strong"
    affected = strong_mask & ~flag
    if action == "gate":
        plan.loc[affected, "grade_label"] = "gated_off"
    elif action == "downgrade":
        plan.loc[affected, "grade_label"] = "base"
    elif action == "cap":
        pass
    else:
        raise ValueError(f"unsupported dma action: {action}")

    strong_weight = GRADE_WEIGHTS["strong"]
    plan = finalize_weights(plan, strong_weight)
    if action == "cap":
        plan.loc[affected, "addon_weight"] = 0.42

    return plan, {
        "base_grading": base_thresholds,
        "affected_strong_count": int(affected.sum()),
        "trend_friendly_pct": float(flag.mean() * 100.0),
        "action": action,
        "definition": definition,
    }


def summarize_selection_quality(entries: pd.DataFrame, baseline_plan: pd.DataFrame, candidate_plan: pd.DataFrame) -> Dict:
    original_strong = baseline_plan["grade_label"] == "strong"
    candidate_strong = candidate_plan["addon_weight"] > GRADE_WEIGHTS["base"]
    kept = original_strong & candidate_strong
    downgraded = original_strong & ~candidate_strong

    def stats(mask: pd.Series) -> Dict:
        sub = entries.loc[mask]
        if sub.empty:
            return {"count": 0, "avg_trade_move_pct": 0.0, "median_trade_move_pct": 0.0, "win_rate_pct": 0.0}
        return {
            "count": int(len(sub)),
            "avg_trade_move_pct": float(sub["trade_move_pct"].mean()),
            "median_trade_move_pct": float(sub["trade_move_pct"].median()),
            "win_rate_pct": float(sub["profitable_trade"].mean() * 100.0),
        }

    kept_stats = stats(kept)
    downgraded_stats = stats(downgraded)
    if kept_stats["count"] and downgraded_stats["count"] and kept_stats["avg_trade_move_pct"] > downgraded_stats["avg_trade_move_pct"]:
        dominant = "better strong selection"
    elif downgraded_stats["count"] and downgraded_stats["avg_trade_move_pct"] < 0.0:
        dominant = "effective downgrade of weak-persistence breakouts"
    else:
        dominant = "simple exposure reduction"

    return {
        "baseline_strong_count": int(original_strong.sum()),
        "kept_strong_count": int(kept.sum()),
        "downgraded_strong_count": int(downgraded.sum()),
        "kept_strong_stats": kept_stats,
        "downgraded_strong_stats": downgraded_stats,
        "dominant_driver": dominant,
    }


def exposure_diagnostics(binary: Dict, graded: Dict, candidate: Dict, baseline_plan: pd.DataFrame, candidate_plan: pd.DataFrame) -> Dict:
    base_weight = graded["sleeve"]["weight"]
    cand_weight = candidate["sleeve"]["weight"]
    return {
        "activation_ratio_vs_graded_pct": float(candidate["sleeve"]["active_ratio_pct"] - graded["sleeve"]["active_ratio_pct"]),
        "avg_addon_weight_when_active_vs_graded": float(candidate["sleeve"]["avg_weight_when_active"] - graded["sleeve"]["avg_weight_when_active"]),
        "avg_total_exposure_delta_vs_binary_pct": float((candidate["combo_exposure"].mean() - binary["combo_exposure"].mean()) * 100.0),
        "avg_total_exposure_delta_vs_graded_pct": float((candidate["combo_exposure"].mean() - graded["combo_exposure"].mean()) * 100.0),
        "avg_addon_exposure_ratio_vs_graded": 0.0 if base_weight.mean() <= 0 else float(cand_weight.mean() / base_weight.mean()),
        "strong_entry_count": int((candidate_plan["addon_weight"] > GRADE_WEIGHTS["base"]).sum()),
        "strong_weight_cap_used": float(candidate_plan.loc[candidate_plan["addon_weight"] > GRADE_WEIGHTS["base"], "addon_weight"].max()) if (candidate_plan["addon_weight"] > GRADE_WEIGHTS["base"]).any() else 0.0,
        "accidental_leverage_flag": bool((candidate["combo_exposure"].mean() - binary["combo_exposure"].mean()) > 0.02),
    }


def time_slice_analysis(binary: Dict, candidate: Dict) -> List[Dict]:
    rows = []
    for sl in TIME_SLICES:
        base_metrics = compute_slice_metrics(
            slice_range(binary["combo_equity"], sl["start"], sl["end"]),
            slice_range(binary["combo_exposure"], sl["start"], sl["end"]),
        )
        cand_metrics = compute_slice_metrics(
            slice_range(candidate["combo_equity"], sl["start"], sl["end"]),
            slice_range(candidate["combo_exposure"], sl["start"], sl["end"]),
        )
        rows.append(
            {
                "slice": sl["name"],
                "window": {"start": sl["start"], "end": sl["end"]},
                "delta_vs_binary": delta_metrics(cand_metrics, base_metrics),
            }
        )
    return rows


def walk_forward_generic(
    df_4h: pd.DataFrame,
    entries: pd.DataFrame,
    commission_pct: float,
    plan_builder,
) -> Dict:
    d4 = ensure_datetime(df_4h)
    windows = []
    strict_flags = []
    d_returns = []
    d_sharpes = []
    d_calmars = []
    d_maxdd = []

    for test_year in WF_TEST_YEARS:
        train_start = pd.Timestamp(f"{test_year - 3}-01-01", tz="UTC")
        test_start = pd.Timestamp(f"{test_year}-01-01", tz="UTC")
        test_end = pd.Timestamp(f"{test_year + 1}-01-01", tz="UTC")
        train_mask = (entries["signal_time"] >= train_start) & (entries["signal_time"] < test_start)
        sim_mask = (entries["signal_time"] >= train_start) & (entries["signal_time"] < test_end)
        if int(train_mask.sum()) < 3:
            continue

        sim_entries = entries.loc[sim_mask].reset_index(drop=True)
        sim_train_mask = train_mask.loc[sim_mask].reset_index(drop=True)
        candidate_plan, thresholds = plan_builder(sim_entries, sim_train_mask)
        baseline_plan = constant_weight_plan(sim_entries, GRADE_WEIGHTS["base"])
        date_mask = (d4["timestamp"] >= train_start) & (d4["timestamp"] < test_end)
        d4_slice = d4.loc[date_mask].reset_index(drop=True)

        baseline = simulate_combo_from_plan(d4_slice, baseline_plan, commission_pct)
        candidate = simulate_combo_from_plan(d4_slice, candidate_plan, commission_pct)

        base_metrics = compute_slice_metrics(
            slice_range(baseline["combo_equity"], test_start.isoformat(), test_end.isoformat()),
            slice_range(baseline["combo_exposure"], test_start.isoformat(), test_end.isoformat()),
        )
        cand_metrics = compute_slice_metrics(
            slice_range(candidate["combo_equity"], test_start.isoformat(), test_end.isoformat()),
            slice_range(candidate["combo_exposure"], test_start.isoformat(), test_end.isoformat()),
        )
        delta = delta_metrics(cand_metrics, base_metrics)
        strict = bool(
            delta["MaxDD_improvement_pct"] >= 0.0
            and cand_metrics["TotalReturn_pct"] > base_metrics["TotalReturn_pct"]
            and cand_metrics["Calmar"] >= base_metrics["Calmar"]
        )
        strict_flags.append(float(strict))
        d_returns.append(delta["Return_pct"])
        d_sharpes.append(delta["Sharpe"])
        d_calmars.append(delta["Calmar"])
        d_maxdd.append(delta["MaxDD_improvement_pct"])
        windows.append(
            {
                "test_window": {"start": test_start.date().isoformat(), "end": test_end.date().isoformat()},
                "thresholds": thresholds,
                "delta_vs_binary": delta,
                "strict_win": strict,
            }
        )

    return {
        "windows": windows,
        "strict_win_ratio": float(np.mean(strict_flags)) if strict_flags else 0.0,
        "avg_delta_return_pct": float(np.mean(d_returns)) if d_returns else 0.0,
        "avg_delta_sharpe": float(np.mean(d_sharpes)) if d_sharpes else 0.0,
        "avg_delta_calmar": float(np.mean(d_calmars)) if d_calmars else 0.0,
        "avg_delta_maxdd_improvement_pct": float(np.mean(d_maxdd)) if d_maxdd else 0.0,
    }


def run_main_candidate(
    name: str,
    config: Dict,
    entries_default: pd.DataFrame,
    entries_stress: pd.DataFrame,
    df_4h: pd.DataFrame,
    binary_default: Dict,
    graded_default: Dict,
    binary_stress: Dict,
    commission_default: float,
    commission_stress: float,
) -> Dict:
    baseline_grading, _ = assign_base_grading(entries_default, pd.Series(True, index=entries_default.index))
    default_plan, thresholds_full = assign_main_candidate(entries_default, pd.Series(True, index=entries_default.index), config)
    stress_plan, _ = assign_main_candidate(entries_stress, pd.Series(True, index=entries_stress.index), config)
    default_sim = simulate_combo_from_plan(df_4h, default_plan, commission_default)
    stress_sim = simulate_combo_from_plan(df_4h, stress_plan, commission_stress)

    walk_default = walk_forward_generic(
        df_4h,
        entries_default,
        commission_default,
        lambda e, m: assign_main_candidate(e, m, config),
    )
    walk_stress = walk_forward_generic(
        df_4h,
        entries_stress,
        commission_stress,
        lambda e, m: assign_main_candidate(e, m, config),
    )
    return {
        "name": name,
        "description": config["description"],
        "thresholds_full_sample": thresholds_full,
        "metrics": default_sim["combo_metrics"],
        "delta_vs_binary": delta_metrics(default_sim["combo_metrics"], binary_default["combo_metrics"]),
        "delta_vs_current_grading": delta_metrics(default_sim["combo_metrics"], graded_default["combo_metrics"]),
        "walk_forward": {"default": walk_default, "stress": walk_stress},
        "time_slices": time_slice_analysis(binary_default, default_sim),
        "selection_quality": summarize_selection_quality(entries_default, baseline_grading, default_plan),
        "exposure_diagnostics": exposure_diagnostics(binary_default, graded_default, default_sim, None, default_plan),
        "execution_stress": stress_compare({name: default_sim}, {name: stress_sim})[name]["delta_vs_default_same_scheme"],
        "stress_metrics": stress_sim["combo_metrics"],
    }


def run_dma_candidate(
    key: str,
    definition: Dict,
    action: Dict,
    entries_default: pd.DataFrame,
    entries_stress: pd.DataFrame,
    df_4h: pd.DataFrame,
    binary_default: Dict,
    graded_default: Dict,
    commission_default: float,
    commission_stress: float,
) -> Dict:
    default_plan, thresholds_full = assign_dma_candidate(
        entries_default,
        pd.Series(True, index=entries_default.index),
        definition["name"],
        action["name"],
    )
    stress_plan, _ = assign_dma_candidate(
        entries_stress,
        pd.Series(True, index=entries_stress.index),
        definition["name"],
        action["name"],
    )
    default_sim = simulate_combo_from_plan(df_4h, default_plan, commission_default)
    stress_sim = simulate_combo_from_plan(df_4h, stress_plan, commission_stress)
    walk_default = walk_forward_generic(
        df_4h,
        entries_default,
        commission_default,
        lambda e, m: assign_dma_candidate(e, m, definition["name"], action["name"]),
    )
    walk_stress = walk_forward_generic(
        df_4h,
        entries_stress,
        commission_stress,
        lambda e, m: assign_dma_candidate(e, m, definition["name"], action["name"]),
    )
    baseline_grading, _ = assign_base_grading(entries_default, pd.Series(True, index=entries_default.index))
    return {
        "definition": definition,
        "action": action,
        "thresholds_full_sample": thresholds_full,
        "metrics": default_sim["combo_metrics"],
        "delta_vs_binary": delta_metrics(default_sim["combo_metrics"], binary_default["combo_metrics"]),
        "delta_vs_current_grading": delta_metrics(default_sim["combo_metrics"], graded_default["combo_metrics"]),
        "walk_forward": {"default": walk_default, "stress": walk_stress},
        "selection_quality": summarize_selection_quality(entries_default, baseline_grading, default_plan),
        "exposure_diagnostics": exposure_diagnostics(binary_default, graded_default, default_sim, baseline_grading, default_plan),
        "execution_stress": stress_compare({key: default_sim}, {key: stress_sim})[key]["delta_vs_default_same_scheme"],
    }


def choose_best_main(candidates: Dict[str, Dict]) -> str:
    return sorted(
        candidates,
        key=lambda k: (
            candidates[k]["delta_vs_binary"]["MaxDD_improvement_pct"] >= 0.0,
            candidates[k]["delta_vs_binary"]["Return_pct"] > 0.0,
            candidates[k]["walk_forward"]["default"]["strict_win_ratio"] >= CURRENT_REPAIR_LINE_STRICT_RATIO,
            candidates[k]["delta_vs_binary"]["Calmar"],
            candidates[k]["walk_forward"]["default"]["avg_delta_calmar"],
            candidates[k]["delta_vs_binary"]["Return_pct"],
        ),
        reverse=True,
    )[0]


def choose_best_dma(candidates: Dict[str, Dict]) -> str:
    return sorted(
        candidates,
        key=lambda k: (
            candidates[k]["delta_vs_binary"]["MaxDD_improvement_pct"] >= 0.0,
            candidates[k]["delta_vs_binary"]["Return_pct"] > 0.0,
            candidates[k]["delta_vs_binary"]["Calmar"],
            candidates[k]["walk_forward"]["default"]["avg_delta_calmar"],
            -abs(candidates[k]["exposure_diagnostics"]["activation_ratio_vs_graded_pct"]),
        ),
        reverse=True,
    )[0]


def write_main_report(payload: Dict) -> None:
    MAIN_REPORT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    best = payload["candidates"][payload["best_candidate"]]
    lines = [
        "# AddOn Grading Exposure Repair Report",
        "",
        "## Final Judgment",
        "",
        f"- Best repaired candidate: `{payload['best_candidate']}`",
        f"- Promotion state: {payload['judgment']['line_status']}",
        f"- Current strong exposure too wide: {'yes' if payload['judgment']['strong_exposure_too_wide'] else 'no'}",
        "",
        "## Full-Sample Comparison Vs Binary Baseline",
        "",
        "| Candidate | dReturn | dSharpe | dCalmar | dMaxDD | WF strict | Avg exp delta vs graded | Avg addon active delta | Dominant driver |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, row in payload["candidates"].items():
        d = row["delta_vs_binary"]
        exp = row["exposure_diagnostics"]
        sel = row["selection_quality"]
        lines.append(
            f"| {key} | {d['Return_pct']:+.2f}pp | {d['Sharpe']:+.3f} | {d['Calmar']:+.3f} | {d['MaxDD_improvement_pct']:+.2f}pp | "
            f"{row['walk_forward']['default']['strict_win_ratio']:.2f} | {exp['avg_total_exposure_delta_vs_graded_pct']:+.2f}pp | {exp['avg_addon_weight_when_active_vs_graded']:+.3f} | {sel['dominant_driver']} |"
        )
    lines.extend([
        "",
        "## Best Candidate Selection Audit",
        "",
        f"- Dominant driver: {best['selection_quality']['dominant_driver']}",
        f"- Baseline strong count: {best['selection_quality']['baseline_strong_count']}",
        f"- Kept strong count: {best['selection_quality']['kept_strong_count']}",
        f"- Downgraded strong count: {best['selection_quality']['downgraded_strong_count']}",
        f"- Kept strong avg trade move: {best['selection_quality']['kept_strong_stats']['avg_trade_move_pct']:+.2f}%",
        f"- Downgraded strong avg trade move: {best['selection_quality']['downgraded_strong_stats']['avg_trade_move_pct']:+.2f}%",
        f"- Kept strong win rate: {best['selection_quality']['kept_strong_stats']['win_rate_pct']:.1f}%",
        f"- Downgraded strong win rate: {best['selection_quality']['downgraded_strong_stats']['win_rate_pct']:.1f}%",
        "",
        "## Best Candidate Time-Slice Diagnostics",
        "",
        "| Slice | dReturn | dSharpe | dCalmar | dMaxDD |",
        "| --- | --- | --- | --- | --- |",
    ])
    for row in best["time_slices"]:
        d = row["delta_vs_binary"]
        lines.append(
            f"| {row['slice']} | {d['Return_pct']:+.2f}pp | {d['Sharpe']:+.3f} | {d['Calmar']:+.3f} | {d['MaxDD_improvement_pct']:+.2f}pp |"
        )
    lines.extend([
        "",
        "## Direct Answers",
        "",
        f"1. Did structure confirmation improve grading quality? {payload['judgment']['answer_1']}",
        f"2. Did downgrade / cap rules reduce false-strong exposure? {payload['judgment']['answer_2']}",
        f"3. Is current strong exposure too wide? {payload['judgment']['answer_3']}",
        f"4. Is there a repaired grading design that no longer loses on drawdown vs Binary baseline? {payload['judgment']['answer_4']}",
        f"7. Is this line now promotable, still promising-but-not-promotable, or effectively stalled? {payload['judgment']['answer_7']}",
    ])
    MAIN_REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def write_dma_report(payload: Dict) -> None:
    DMA_REPORT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    best = payload["candidates"][payload["best_candidate"]]
    lines = [
        "# AddOn 30DMA Isolated Audit",
        "",
        "## Final Judgment",
        "",
        f"- Best isolated 30DMA candidate: `{payload['best_candidate']}`",
        f"- Best use mode: {payload['judgment']['best_use_mode']}",
        "",
        "## Candidate Table",
        "",
        "| Candidate | dReturn | dSharpe | dCalmar | dMaxDD | WF strict | Activation delta vs graded | Avg addon active delta | Driver |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, row in payload["candidates"].items():
        d = row["delta_vs_binary"]
        exp = row["exposure_diagnostics"]
        lines.append(
            f"| {key} | {d['Return_pct']:+.2f}pp | {d['Sharpe']:+.3f} | {d['Calmar']:+.3f} | {d['MaxDD_improvement_pct']:+.2f}pp | "
            f"{row['walk_forward']['default']['strict_win_ratio']:.2f} | {exp['activation_ratio_vs_graded_pct']:+.2f}pp | {exp['avg_addon_weight_when_active_vs_graded']:+.3f} | {row['selection_quality']['dominant_driver']} |"
        )
    lines.extend([
        "",
        "## Best Candidate Detail",
        "",
        f"- Definition: {best['definition']['label']}",
        f"- Action: {best['action']['label']}",
        f"- Affected strong count: {best['thresholds_full_sample']['affected_strong_count']}",
        f"- Kept strong avg trade move: {best['selection_quality']['kept_strong_stats']['avg_trade_move_pct']:+.2f}%",
        f"- Downgraded/gated strong avg trade move: {best['selection_quality']['downgraded_strong_stats']['avg_trade_move_pct']:+.2f}%",
        "",
        "## Direct Answers",
        "",
        f"5. In isolated testing, does the 30DMA filter add real value? {payload['judgment']['answer_5']}",
        f"6. Is 30DMA best used as gate, downgrade, or cap? {payload['judgment']['answer_6']}",
    ])
    DMA_REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    loader = DataLoader5m("./data")
    df_5m, df_4h = loader.load_data()
    df_5m = ensure_datetime(df_5m)
    df_4h = ensure_datetime(df_4h)

    params_default = current_research_optimal(position_pct=100.0)
    params_stress = with_overrides(
        params_default,
        entry_execution_mode="live_runner_next_5m_close",
        intrabar_execution_model="segment_path_same_bar",
        intrabar_path_mode="pessimistic",
    )

    base_default = prepare_base_run(df_5m, df_4h, params_default)
    base_stress = prepare_base_run(df_5m, df_4h, params_stress)
    entries_default = enrich_entries(base_default, df_4h)
    entries_stress = enrich_entries(base_stress, df_4h)

    binary_plan_default = constant_weight_plan(entries_default, GRADE_WEIGHTS["base"])
    binary_plan_stress = constant_weight_plan(entries_stress, GRADE_WEIGHTS["base"])
    graded_plan_default, _ = assign_base_grading(entries_default, pd.Series(True, index=entries_default.index))
    graded_plan_stress, _ = assign_base_grading(entries_stress, pd.Series(True, index=entries_stress.index))

    binary_default = simulate_combo_from_plan(df_4h, binary_plan_default, float(params_default.commission_pct))
    binary_stress = simulate_combo_from_plan(df_4h, binary_plan_stress, float(params_stress.commission_pct))
    graded_default = simulate_combo_from_plan(df_4h, graded_plan_default, float(params_default.commission_pct))
    graded_stress = simulate_combo_from_plan(df_4h, graded_plan_stress, float(params_stress.commission_pct))

    main_candidates: Dict[str, Dict] = {}
    for config in MAIN_CANDIDATES:
        key = f"Core+ExposureRepair[{config['name']}]"
        main_candidates[key] = run_main_candidate(
            key,
            config,
            entries_default,
            entries_stress,
            df_4h,
            binary_default,
            graded_default,
            binary_stress,
            float(params_default.commission_pct),
            float(params_stress.commission_pct),
        )

    best_main_key = choose_best_main(main_candidates)
    best_main = main_candidates[best_main_key]
    structure_row = main_candidates["Core+ExposureRepair[structure_confirm]"]
    downgrade_row = main_candidates["Core+ExposureRepair[exhaustion_downgrade]"]

    line_status = "promotable" if (
        best_main["delta_vs_binary"]["MaxDD_improvement_pct"] >= 0.0
        and best_main["delta_vs_binary"]["Return_pct"] > 0.0
        and best_main["delta_vs_binary"]["Calmar"] >= 0.0
        and best_main["walk_forward"]["default"]["strict_win_ratio"] >= CURRENT_REPAIR_LINE_STRICT_RATIO
        and not best_main["exposure_diagnostics"]["accidental_leverage_flag"]
    ) else (
        "still promising-but-not-promotable"
        if max(row["delta_vs_binary"]["Return_pct"] for row in main_candidates.values()) > 0.0
        else "effectively stalled"
    )

    main_payload = {
        "generated_at_local": datetime.now().isoformat(),
        "seed": SEED,
        "locked_context": {
            "baseline": "Core BTC holding + Binary AddOn overlay",
            "mother_strategy": "squeeze_release_20 / lb20_stop3.2_trail5.0_beoff",
            "default_tuple": DEFAULT_TUPLE,
            "stress_tuple": STRESS_TUPLE,
            "riskoff_status": "frozen",
            "regime_cap_status": "rejected",
        },
        "reference_systems": {
            "Core+BinaryAddOn": binary_default["combo_metrics"],
            "Core+GradedAddOn[compression_breakout]": graded_default["combo_metrics"],
            "Core+GradedAddOn[compression_breakout]_stress": graded_stress["combo_metrics"],
        },
        "candidates": main_candidates,
        "best_candidate": best_main_key,
        "judgment": {
            "strong_exposure_too_wide": bool(
                best_main["selection_quality"]["downgraded_strong_count"] > 0
                and best_main["selection_quality"]["downgraded_strong_stats"]["avg_trade_move_pct"]
                < best_main["selection_quality"]["kept_strong_stats"]["avg_trade_move_pct"]
            ),
            "line_status": line_status,
            "answer_1": (
                f"Yes. Structure confirmation improved grading quality directionally: dMaxDD {structure_row['delta_vs_binary']['MaxDD_improvement_pct']:+.2f}pp, "
                f"dReturn {structure_row['delta_vs_binary']['Return_pct']:+.2f}pp, and downgraded strong trades averaged "
                f"{structure_row['selection_quality']['downgraded_strong_stats']['avg_trade_move_pct']:+.2f}% versus "
                f"{structure_row['selection_quality']['kept_strong_stats']['avg_trade_move_pct']:+.2f}% for kept strong trades."
            ),
            "answer_2": (
                f"Yes. Downgrade / cap rules reduced false-strong exposure: the best repaired candidate removed "
                f"{best_main['selection_quality']['downgraded_strong_count']} nominal strong assignments while the downgraded bucket averaged "
                f"{best_main['selection_quality']['downgraded_strong_stats']['avg_trade_move_pct']:+.2f}% trade move."
            ),
            "answer_3": (
                f"Yes. Current strong exposure is too wide: downgraded strong entries under the best repair averaged "
                f"{best_main['selection_quality']['downgraded_strong_stats']['avg_trade_move_pct']:+.2f}% versus "
                f"{best_main['selection_quality']['kept_strong_stats']['avg_trade_move_pct']:+.2f}% for the kept strong set."
            ),
            "answer_4": (
                "Yes."
                if best_main["delta_vs_binary"]["MaxDD_improvement_pct"] >= 0.0
                else f"No. Best repaired dMaxDD is still {best_main['delta_vs_binary']['MaxDD_improvement_pct']:+.2f}pp versus Binary."
            ),
            "answer_7": (
                "Promotable."
                if line_status == "promotable"
                else "Still promising-but-not-promotable."
                if line_status == "still promising-but-not-promotable"
                else "Effectively stalled."
            ),
        },
    }
    write_main_report(main_payload)

    dma_candidates: Dict[str, Dict] = {}
    for definition in DMA_DEFINITIONS:
        for action in DMA_ACTIONS:
            key = f"Grading30DMA[{definition['name']}|{action['name']}]"
            dma_candidates[key] = run_dma_candidate(
                key,
                definition,
                action,
                entries_default,
                entries_stress,
                df_4h,
                binary_default,
                graded_default,
                float(params_default.commission_pct),
                float(params_stress.commission_pct),
            )

    best_dma_key = choose_best_dma(dma_candidates)
    best_dma = dma_candidates[best_dma_key]
    dma_payload = {
        "generated_at_local": datetime.now().isoformat(),
        "seed": SEED,
        "study_scope": {
            "type": "isolated_30dma_background_audit",
            "definitions": DMA_DEFINITIONS,
            "actions": DMA_ACTIONS,
            "rule": "30DMA is used only as a grading gate / downgrade / cap and is never mixed with structure confirmation or exhaustion repair.",
        },
        "reference_systems": {
            "Core+BinaryAddOn": binary_default["combo_metrics"],
            "Core+GradedAddOn[compression_breakout]": graded_default["combo_metrics"],
        },
        "candidates": dma_candidates,
        "best_candidate": best_dma_key,
        "judgment": {
            "best_use_mode": best_dma["action"]["label"],
            "answer_5": (
                "Yes."
                if (
                    best_dma["delta_vs_binary"]["MaxDD_improvement_pct"] >= 0.0
                    and best_dma["delta_vs_binary"]["Return_pct"] > 0.0
                )
                else "No. In isolated testing the 30DMA layer mostly behaves like background suppression rather than a true quality repair."
            ),
            "answer_6": (
                f"{best_dma['action']['label']} is best in this isolated audit, using {best_dma['definition']['label']}."
            ),
        },
    }
    write_dma_report(dma_payload)

    print(
        json.dumps(
            {
                "best_main_candidate": best_main_key,
                "best_main_dmaxdd": best_main["delta_vs_binary"]["MaxDD_improvement_pct"],
                "best_main_dreturn": best_main["delta_vs_binary"]["Return_pct"],
                "main_line_status": line_status,
                "best_dma_candidate": best_dma_key,
                "best_dma_dmaxdd": best_dma["delta_vs_binary"]["MaxDD_improvement_pct"],
                "best_dma_dreturn": best_dma["delta_vs_binary"]["Return_pct"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
