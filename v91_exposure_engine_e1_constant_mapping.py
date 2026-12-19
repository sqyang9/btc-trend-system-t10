#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase E1 constant AddOn exposure mapping for the BTC Exposure Engine."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from universal_data_updater_5m import DataLoader5m
from v85_research_suite_v2 import ensure_datetime
from v90_addon_exposure_repair_audit import enrich_entries
from v90_addon_grading_promotion_validation import DEFAULT_TUPLE, STRESS_TUPLE, WF_TEST_YEARS
from v90_addon_grading_study import (
    GRADE_WEIGHTS,
    SEED,
    compute_slice_metrics,
    constant_weight_plan,
    current_research_optimal,
    delta_metrics,
    prepare_base_run,
    simulate_combo_from_plan,
    slice_range,
    stress_compare,
    with_overrides,
)
from v90_final_compound_repair_audit import build_reference_plan, apply_secondary_veto


REPORT_MD = Path("EXPOSURE_ENGINE_E1_CONSTANT_MAPPING.md")
REPORT_JSON = Path("exposure_engine_e1_constant_mapping.json")
CONSTANT_WEIGHTS = [0.00, 0.25, 0.35, 0.50, 0.75, 1.00]
BINARY_WEIGHT = GRADE_WEIGHTS["base"]
ARCHIVED_COMPOUND_CONFIG = {"type": "close30_gate_to_base"}
STRICT_WF_FLOOR = 2.0 / 3.0


def ulcer_index(equity: pd.Series) -> float:
    drawdown_pct = (equity / equity.cummax() - 1.0) * 100.0
    return float(np.sqrt(np.mean(np.square(drawdown_pct.astype(float)))))


def recovery_stats(equity: pd.Series) -> Dict:
    drawdown = equity / equity.cummax() - 1.0
    if drawdown.empty:
        return {
            "underwater_ratio_pct": 0.0,
            "recovery_bars_from_maxdd": 0,
            "recovery_days_from_maxdd": 0.0,
        }
    underwater_ratio_pct = float((drawdown < 0.0).mean() * 100.0)
    trough_time = drawdown.idxmin()
    peak_value = float(equity.loc[:trough_time].cummax().iloc[-1])
    recovery = equity.loc[trough_time:]
    recovered = recovery[recovery >= peak_value]
    if recovered.empty:
        recovery_bars = int(len(recovery) - 1)
        recovery_days = float((recovery.index[-1] - trough_time).total_seconds() / 86400.0) if len(recovery) > 1 else 0.0
    else:
        recovery_bars = int(recovery.index.get_loc(recovered.index[0]))
        recovery_days = float((recovered.index[0] - trough_time).total_seconds() / 86400.0)
    return {
        "underwater_ratio_pct": underwater_ratio_pct,
        "recovery_bars_from_maxdd": recovery_bars,
        "recovery_days_from_maxdd": recovery_days,
    }


def extended_metrics(sim: Dict) -> Dict:
    metrics = dict(sim["combo_metrics"])
    metrics["UlcerIndex"] = ulcer_index(sim["combo_equity"])
    metrics.update(recovery_stats(sim["combo_equity"]))
    return metrics


def efficiency_metrics(sim: Dict, core_metrics: Dict) -> Dict:
    metrics = sim["combo_metrics"]
    delta_exposure = float(metrics["Exposure_pct"] - core_metrics["Exposure_pct"])
    delta_return = float(metrics["TotalReturn_pct"] - core_metrics["TotalReturn_pct"])
    return {
        "avg_exposure_pct": float(metrics["Exposure_pct"]),
        "avg_addon_weight_when_active": float(sim["sleeve"]["avg_weight_when_active"]),
        "addon_active_ratio_pct": float(sim["sleeve"]["active_ratio_pct"]),
        "incremental_return_per_1pct_exposure_vs_core": (
            float(delta_return / delta_exposure) if abs(delta_exposure) > 1e-9 else 0.0
        ),
        "accidental_leverage_flag": bool(metrics["Exposure_pct"] > 200.0),
    }


def archived_repair_plan(entries: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    reference_plan, _ = build_reference_plan(entries, train_mask)
    return apply_secondary_veto(reference_plan, entries, train_mask, ARCHIVED_COMPOUND_CONFIG)[0]


def walk_forward_constant(
    df_4h: pd.DataFrame,
    entries: pd.DataFrame,
    commission_pct: float,
    candidate_weight: float,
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
        sim_mask = (entries["signal_time"] >= train_start) & (entries["signal_time"] < test_end)
        if int(sim_mask.sum()) < 1:
            continue
        sim_entries = entries.loc[sim_mask].reset_index(drop=True)
        date_mask = (d4["timestamp"] >= train_start) & (d4["timestamp"] < test_end)
        d4_slice = d4.loc[date_mask].reset_index(drop=True)

        baseline = simulate_combo_from_plan(d4_slice, constant_weight_plan(sim_entries, BINARY_WEIGHT), commission_pct)
        candidate = simulate_combo_from_plan(d4_slice, constant_weight_plan(sim_entries, candidate_weight), commission_pct)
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


def run_constant_candidate(
    weight: float,
    entries_default: pd.DataFrame,
    entries_stress: pd.DataFrame,
    df_4h: pd.DataFrame,
    core_default: Dict,
    binary_default: Dict,
    commission_default: float,
    commission_stress: float,
) -> Dict:
    default_plan = constant_weight_plan(entries_default, weight)
    stress_plan = constant_weight_plan(entries_stress, weight)
    default_sim = simulate_combo_from_plan(df_4h, default_plan, commission_default)
    stress_sim = simulate_combo_from_plan(df_4h, stress_plan, commission_stress)
    return {
        "weight": weight,
        "metrics": extended_metrics(default_sim),
        "delta_vs_core": delta_metrics(default_sim["combo_metrics"], core_default["combo_metrics"]),
        "delta_vs_binary": delta_metrics(default_sim["combo_metrics"], binary_default["combo_metrics"]),
        "efficiency": efficiency_metrics(default_sim, core_default["combo_metrics"]),
        "walk_forward": walk_forward_constant(df_4h, entries_default, commission_default, weight),
        "execution_stress": stress_compare({f"{weight:.2f}": default_sim}, {f"{weight:.2f}": stress_sim})[f"{weight:.2f}"]["delta_vs_default_same_scheme"],
    }


def choose_best_constant(candidates: Dict[str, Dict]) -> str:
    return sorted(
        candidates,
        key=lambda k: (
            candidates[k]["delta_vs_binary"]["MaxDD_improvement_pct"] >= 0.0
            and candidates[k]["delta_vs_binary"]["Return_pct"] > 0.0,
            candidates[k]["metrics"]["Calmar"],
            -candidates[k]["metrics"]["UlcerIndex"],
            candidates[k]["metrics"]["TotalReturn_pct"],
            -candidates[k]["efficiency"]["avg_exposure_pct"],
        ),
        reverse=True,
    )[0]


def describe_binary_position(best_key: str, candidates: Dict[str, Dict]) -> str:
    if best_key == "Core+BinaryAddOn":
        return "near-optimal"
    best_weight = candidates[best_key]["weight"]
    if best_weight > BINARY_WEIGHT:
        return "too low"
    if best_weight < BINARY_WEIGHT:
        return "too high"
    return "near-optimal"


def write_report(payload: Dict) -> None:
    REPORT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    best = payload["candidates"][payload["best_constant_baseline"]]
    lines: List[str] = [
        "# Exposure Engine E1 Constant Mapping",
        "",
        "## Final Judgment",
        "",
        f"- Best constant AddOn baseline: `{payload['best_constant_baseline']}`",
        f"- Binary AddOn positioning: {payload['judgment']['binary_positioning']}",
        f"- Dynamic promotion reference: `{payload['judgment']['promotion_reference']}`",
        "",
        "## Full-Sample Constant Mapping",
        "",
        "| Candidate | TotalReturn | CAGR | MaxDD | Calmar | Ulcer | Underwater | RecoveryDays | AvgExposure | dRet vs Binary | dMaxDD vs Binary | WF strict |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, row in payload["candidates"].items():
        m = row["metrics"]
        d = row["delta_vs_binary"]
        e = row["efficiency"]
        lines.append(
            f"| {key} | {m['TotalReturn_pct']:.2f}% | {m['CAGR_pct']:.2f}% | {m['MaxDD_pct']:.2f}% | {m['Calmar']:.3f} | {m['UlcerIndex']:.2f} | "
            f"{m['underwater_ratio_pct']:.1f}% | {m['recovery_days_from_maxdd']:.1f} | {e['avg_exposure_pct']:.2f}% | "
            f"{d['Return_pct']:+.2f}pp | {d['MaxDD_improvement_pct']:+.2f}pp | {row['walk_forward']['strict_win_ratio']:.2f} |"
        )
    lines.extend([
        "",
        "## Archived Repair Reference",
        "",
        f"- Archived repaired grading line: `Core+CompoundRepair[close30_gate_to_base]`",
        f"- TotalReturn: {payload['archived_reference']['metrics']['TotalReturn_pct']:.2f}%",
        f"- MaxDD: {payload['archived_reference']['metrics']['MaxDD_pct']:.2f}%",
        f"- Calmar: {payload['archived_reference']['metrics']['Calmar']:.3f}",
        "",
        "## Best Constant Audit",
        "",
        f"- Best constant TotalReturn: {best['metrics']['TotalReturn_pct']:.2f}%",
        f"- Best constant MaxDD: {best['metrics']['MaxDD_pct']:.2f}%",
        f"- Best constant Calmar: {best['metrics']['Calmar']:.3f}",
        f"- Best constant UlcerIndex: {best['metrics']['UlcerIndex']:.2f}",
        f"- Best constant dReturn vs Binary: {best['delta_vs_binary']['Return_pct']:+.2f}pp",
        f"- Best constant dMaxDD vs Binary: {best['delta_vs_binary']['MaxDD_improvement_pct']:+.2f}pp",
        f"- Best constant stress delta: Return {best['execution_stress']['Return_pct']:+.2f}pp, MaxDD {best['execution_stress']['MaxDD_improvement_pct']:+.2f}pp",
        "",
        "## Direct Answers",
        "",
        f"1. What is the best constant AddOn exposure baseline? {payload['judgment']['answer_1']}",
        f"2. Is the current Binary AddOn exposure too low, too high, or near-optimal at the portfolio level? {payload['judgment']['answer_2']}",
        f"3. Does any constant exposure candidate dominate on both return and drawdown relative to Core+BinaryAddOn? {payload['judgment']['answer_3']}",
        f"4. What constant exposure baseline should all future dynamic candidates be required to beat? {payload['judgment']['answer_4']}",
    ])
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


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
    entries_default = base_default["entries"]
    entries_stress = base_stress["entries"]
    archived_entries_default = enrich_entries(base_default, df_4h)
    archived_entries_stress = enrich_entries(base_stress, df_4h)

    core_default = simulate_combo_from_plan(df_4h, constant_weight_plan(entries_default, 0.0), float(params_default.commission_pct))
    core_stress = simulate_combo_from_plan(df_4h, constant_weight_plan(entries_stress, 0.0), float(params_stress.commission_pct))
    binary_default = simulate_combo_from_plan(df_4h, constant_weight_plan(entries_default, BINARY_WEIGHT), float(params_default.commission_pct))
    binary_stress = simulate_combo_from_plan(df_4h, constant_weight_plan(entries_stress, BINARY_WEIGHT), float(params_stress.commission_pct))

    archived_default = simulate_combo_from_plan(
        df_4h,
        archived_repair_plan(archived_entries_default, pd.Series(True, index=archived_entries_default.index)),
        float(params_default.commission_pct),
    )
    archived_stress = simulate_combo_from_plan(
        df_4h,
        archived_repair_plan(archived_entries_stress, pd.Series(True, index=archived_entries_stress.index)),
        float(params_stress.commission_pct),
    )

    candidates: Dict[str, Dict] = {}
    for weight in CONSTANT_WEIGHTS:
        key = "CoreOnly" if weight == 0.0 else "Core+BinaryAddOn" if abs(weight - BINARY_WEIGHT) < 1e-9 else f"Core+ConstAddOn[{weight:.2f}x]"
        candidates[key] = run_constant_candidate(
            weight,
            entries_default,
            entries_stress,
            df_4h,
            core_default,
            binary_default,
            float(params_default.commission_pct),
            float(params_stress.commission_pct),
        )

    best_key = choose_best_constant(candidates)
    best = candidates[best_key]
    binary_positioning = describe_binary_position(best_key, candidates)
    dominates_binary = bool(best["delta_vs_binary"]["Return_pct"] > 0.0 and best["delta_vs_binary"]["MaxDD_improvement_pct"] >= 0.0)
    promotion_reference = best_key

    payload = {
        "generated_at_local": datetime.now().isoformat(),
        "seed": SEED,
        "locked_context": {
            "baseline": "Core BTC holding + Binary AddOn overlay",
            "mother_strategy": "squeeze_release_20 / lb20_stop3.2_trail5.0_beoff",
            "default_tuple": DEFAULT_TUPLE,
            "stress_tuple": STRESS_TUPLE,
            "riskoff_status": "frozen",
            "regime_cap_status": "rejected",
            "archived_addon_branch": "Core+CompoundRepair[close30_gate_to_base]",
        },
        "reference": {
            "CoreOnly": {
                "metrics": extended_metrics(core_default),
                "execution_stress": stress_compare({"core": core_default}, {"core": core_stress})["core"]["delta_vs_default_same_scheme"],
            },
            "Core+BinaryAddOn": {
                "metrics": extended_metrics(binary_default),
                "execution_stress": stress_compare({"binary": binary_default}, {"binary": binary_stress})["binary"]["delta_vs_default_same_scheme"],
            },
        },
        "archived_reference": {
            "metrics": extended_metrics(archived_default),
            "delta_vs_binary": delta_metrics(archived_default["combo_metrics"], binary_default["combo_metrics"]),
            "execution_stress": stress_compare({"arch": archived_default}, {"arch": archived_stress})["arch"]["delta_vs_default_same_scheme"],
        },
        "candidates": candidates,
        "best_constant_baseline": best_key,
        "judgment": {
            "binary_positioning": binary_positioning,
            "promotion_reference": promotion_reference,
            "answer_1": (
                f"{best_key}."
                if best_key == "Core+BinaryAddOn"
                else f"{best_key}, with TotalReturn {best['metrics']['TotalReturn_pct']:.2f}%, MaxDD {best['metrics']['MaxDD_pct']:.2f}%, Calmar {best['metrics']['Calmar']:.3f}."
            ),
            "answer_2": binary_positioning + ".",
            "answer_3": (
                f"Yes. {best_key} improves both TotalReturn ({best['delta_vs_binary']['Return_pct']:+.2f}pp) and MaxDD ({best['delta_vs_binary']['MaxDD_improvement_pct']:+.2f}pp) versus Core+BinaryAddOn."
                if dominates_binary and best_key != "Core+BinaryAddOn"
                else "No. No constant exposure candidate improves both TotalReturn and MaxDD versus Core+BinaryAddOn."
            ),
            "answer_4": f"{promotion_reference}.",
        },
    }
    write_report(payload)
    print(
        json.dumps(
            {
                "best_constant_baseline": best_key,
                "binary_positioning": binary_positioning,
                "dominates_binary": dominates_binary,
                "promotion_reference": promotion_reference,
                "best_return": best["metrics"]["TotalReturn_pct"],
                "best_maxdd": best["metrics"]["MaxDD_pct"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
