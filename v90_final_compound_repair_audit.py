#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Final one-shot compound repair audit on top of the best exhaustion refinement."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from universal_data_updater_5m import DataLoader5m
from v85_research_suite_v2 import ensure_datetime
from v90_addon_exposure_repair_audit import (
    MAIN_CANDIDATES,
    CURRENT_REPAIR_LINE_STRICT_RATIO,
    assign_main_candidate,
    enrich_entries,
    exposure_diagnostics,
    summarize_selection_quality,
    time_slice_analysis,
    walk_forward_generic,
)
from v90_addon_grading_promotion_validation import DEFAULT_TUPLE, STRESS_TUPLE
from v90_addon_grading_study import (
    GRADE_WEIGHTS,
    SEED,
    constant_weight_plan,
    current_research_optimal,
    delta_metrics,
    prepare_base_run,
    simulate_combo_from_plan,
    stress_compare,
    with_overrides,
)
from v90_exhaustion_downgrade_refinement import apply_refinement, driver_label


REPORT_MD = Path("FINAL_COMPOUND_REPAIR_AUDIT.md")
REPORT_JSON = Path("final_compound_repair_audit.json")
BASE_REFINEMENT = {"mode": "base", "squeeze_quantile": 0.25}

COMPOUND_CANDIDATES = [
    {
        "name": "close30_gate_to_base",
        "description": "On top of sq25_base_all, downgrade remaining strong entries to base when close is not above the 30DMA.",
        "secondary_veto": {"type": "close30_gate_to_base"},
    },
    {
        "name": "close30_cap044",
        "description": "On top of sq25_base_all, cap remaining strong entries to 0.44 when close is not above the 30DMA.",
        "secondary_veto": {"type": "close30_cap044", "cap_weight": 0.44},
    },
    {
        "name": "shortsq_light_structure_gate",
        "description": "On top of sq25_base_all, downgrade only the remaining short-squeeze strong subset when both breakout penetration and close location are weak.",
        "secondary_veto": {
            "type": "shortsq_light_structure_gate",
            "short_sq_quantile": 0.50,
            "box_breakout_quantile": 0.35,
            "close_location_quantile": 0.35,
        },
    },
]


def _safe_quantile(series: pd.Series, q: float, fallback: float) -> float:
    clean = series.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return float(fallback)
    return float(clean.quantile(q))


def current_exhaustion_config() -> Dict:
    return next(item for item in MAIN_CANDIDATES if item["name"] == "exhaustion_downgrade")


def build_reference_plan(entries: pd.DataFrame, train_mask: pd.Series) -> Tuple[pd.DataFrame, Dict]:
    current_plan, current_thresholds = assign_main_candidate(entries, train_mask, current_exhaustion_config())
    refined_plan, refine_thresholds = apply_refinement(current_plan, entries, train_mask, BASE_REFINEMENT)
    return refined_plan, {
        "current_exhaustion": current_thresholds["exhaustion_downgrade"],
        "sq25_base_all": refine_thresholds,
    }


def apply_secondary_veto(
    plan: pd.DataFrame,
    entries: pd.DataFrame,
    train_mask: pd.Series,
    config: Dict,
) -> Tuple[pd.DataFrame, Dict]:
    out = plan.copy()
    remaining_strong = out["addon_weight"] > GRADE_WEIGHTS["base"]
    train_remaining = train_mask & remaining_strong
    ref_mask = train_remaining if int(train_remaining.sum()) >= 3 else remaining_strong
    cfg_type = config["type"]

    if cfg_type == "close30_gate_to_base":
        affected = remaining_strong & ~entries["dma_close_above"].fillna(False).astype(bool)
        out.loc[affected, "grade_label"] = "base"
        out.loc[affected, "addon_weight"] = GRADE_WEIGHTS["base"]
        return out, {
            "type": cfg_type,
            "affected_count": int(affected.sum()),
            "trend_friendly_share_pct": float(entries.loc[remaining_strong, "dma_close_above"].fillna(False).mean() * 100.0),
        }

    if cfg_type == "close30_cap044":
        cap_weight = float(config["cap_weight"])
        affected = remaining_strong & ~entries["dma_close_above"].fillna(False).astype(bool)
        out.loc[affected, "grade_label"] = "capped_strong"
        out.loc[affected, "addon_weight"] = np.minimum(out.loc[affected, "addon_weight"].astype(float), cap_weight)
        return out, {
            "type": cfg_type,
            "affected_count": int(affected.sum()),
            "trend_friendly_share_pct": float(entries.loc[remaining_strong, "dma_close_above"].fillna(False).mean() * 100.0),
            "cap_weight": cap_weight,
        }

    if cfg_type == "shortsq_light_structure_gate":
        squeeze_cut = _safe_quantile(
            entries.loc[ref_mask, "squeeze_count"],
            float(config["short_sq_quantile"]),
            entries["squeeze_count"].median(),
        )
        short_sq_mask = remaining_strong & (entries["squeeze_count"] <= squeeze_cut)
        train_short_sq = ref_mask & (entries["squeeze_count"] <= squeeze_cut)
        ref_short = train_short_sq if int(train_short_sq.sum()) >= 3 else short_sq_mask
        box_breakout_cut = _safe_quantile(
            entries.loc[ref_short, "box_breakout_ratio"],
            float(config["box_breakout_quantile"]),
            entries["box_breakout_ratio"].median(),
        )
        close_location_cut = _safe_quantile(
            entries.loc[ref_short, "close_location"],
            float(config["close_location_quantile"]),
            entries["close_location"].median(),
        )
        weak_structure = (
            short_sq_mask
            & (entries["box_breakout_ratio"] <= box_breakout_cut)
            & (entries["close_location"] <= close_location_cut)
        )
        out.loc[weak_structure, "grade_label"] = "base"
        out.loc[weak_structure, "addon_weight"] = GRADE_WEIGHTS["base"]
        return out, {
            "type": cfg_type,
            "squeeze_cut": float(squeeze_cut),
            "box_breakout_cut": float(box_breakout_cut),
            "close_location_cut": float(close_location_cut),
            "short_sq_remaining_count": int(short_sq_mask.sum()),
            "affected_count": int(weak_structure.sum()),
        }

    raise ValueError(f"unsupported secondary veto: {cfg_type}")


def affected_subset_stats(reference_plan: pd.DataFrame, candidate_plan: pd.DataFrame, entries: pd.DataFrame) -> Dict:
    reference_strong = reference_plan["addon_weight"] > GRADE_WEIGHTS["base"]
    affected = reference_strong & (candidate_plan["addon_weight"] < reference_plan["addon_weight"])
    unaffected = reference_strong & ~affected

    def stats(mask: pd.Series) -> Dict:
        sub = entries.loc[mask]
        if sub.empty:
            return {"count": 0, "avg_trade_move_pct": 0.0, "median_trade_move_pct": 0.0, "win_rate_pct": 0.0}
        return {
            "count": int(len(sub)),
            "avg_trade_move_pct": float(sub["trade_move_pct"].mean()),
            "median_trade_move_pct": float(sub["trade_move_pct"].median()),
            "win_rate_pct": float((sub["trade_move_pct"] > 0.0).mean() * 100.0),
        }

    return {
        "affected_count": int(affected.sum()),
        "affected_stats": stats(affected),
        "unaffected_strong_stats": stats(unaffected),
    }


def run_candidate(
    key: str,
    description: str,
    config: Dict,
    entries_default: pd.DataFrame,
    entries_stress: pd.DataFrame,
    df_4h: pd.DataFrame,
    binary_default: Dict,
    graded_default: Dict,
    reference_default: Dict,
    reference_plan_default: pd.DataFrame,
    commission_default: float,
    commission_stress: float,
) -> Dict:
    ref_plan_default, ref_thresholds_default = build_reference_plan(entries_default, pd.Series(True, index=entries_default.index))
    ref_plan_stress, _ = build_reference_plan(entries_stress, pd.Series(True, index=entries_stress.index))
    candidate_plan_default, veto_thresholds = apply_secondary_veto(ref_plan_default, entries_default, pd.Series(True, index=entries_default.index), config)
    candidate_plan_stress, _ = apply_secondary_veto(ref_plan_stress, entries_stress, pd.Series(True, index=entries_stress.index), config)

    default_sim = simulate_combo_from_plan(df_4h, candidate_plan_default, commission_default)
    stress_sim = simulate_combo_from_plan(df_4h, candidate_plan_stress, commission_stress)
    walk_default = walk_forward_generic(
        df_4h,
        entries_default,
        commission_default,
        lambda e, m: apply_secondary_veto(build_reference_plan(e, m)[0], e, m, config),
    )
    walk_stress = walk_forward_generic(
        df_4h,
        entries_stress,
        commission_stress,
        lambda e, m: apply_secondary_veto(build_reference_plan(e, m)[0], e, m, config),
    )

    selection_quality = summarize_selection_quality(entries_default, reference_plan_default, candidate_plan_default)
    subset_stats = affected_subset_stats(reference_plan_default, candidate_plan_default, entries_default)
    exposure_diag = exposure_diagnostics(binary_default, graded_default, default_sim, reference_plan_default, candidate_plan_default)
    exposure_diag["avg_total_exposure_delta_vs_sq25_base_all_pct"] = float(
        (default_sim["combo_exposure"].mean() - reference_default["combo_exposure"].mean()) * 100.0
    )
    exposure_diag["avg_addon_weight_when_active_vs_sq25_base_all"] = float(
        default_sim["sleeve"]["avg_weight_when_active"] - reference_default["sleeve"]["avg_weight_when_active"]
    )
    dominant_driver = driver_label(subset_stats, exposure_diag["avg_total_exposure_delta_vs_sq25_base_all_pct"])

    return {
        "description": description,
        "thresholds_full_sample": {
            "reference": ref_thresholds_default,
            "secondary_veto": veto_thresholds,
        },
        "metrics": default_sim["combo_metrics"],
        "delta_vs_binary": delta_metrics(default_sim["combo_metrics"], binary_default["combo_metrics"]),
        "delta_vs_sq25_base_all": delta_metrics(default_sim["combo_metrics"], reference_default["combo_metrics"]),
        "walk_forward": {"default": walk_default, "stress": walk_stress},
        "time_slices": time_slice_analysis(binary_default, default_sim),
        "selection_quality_vs_sq25": selection_quality,
        "affected_subset": subset_stats,
        "dominant_driver": dominant_driver,
        "exposure_diagnostics": exposure_diag,
        "execution_stress": stress_compare({key: default_sim}, {key: stress_sim})[key]["delta_vs_default_same_scheme"],
    }


def choose_best(candidates: Dict[str, Dict]) -> str:
    return sorted(
        candidates,
        key=lambda k: (
            candidates[k]["delta_vs_binary"]["MaxDD_improvement_pct"] >= 0.0,
            candidates[k]["delta_vs_binary"]["Return_pct"] > 0.0,
            candidates[k]["walk_forward"]["default"]["strict_win_ratio"] >= CURRENT_REPAIR_LINE_STRICT_RATIO,
            candidates[k]["delta_vs_binary"]["MaxDD_improvement_pct"],
            candidates[k]["delta_vs_binary"]["Return_pct"],
            candidates[k]["delta_vs_binary"]["Calmar"],
        ),
        reverse=True,
    )[0]


def write_report(payload: Dict) -> None:
    REPORT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    best = payload["candidates"][payload["best_candidate"]]
    lines: List[str] = [
        "# Final Compound Repair Audit",
        "",
        "## Final Judgment",
        "",
        f"- Best compound repair candidate: `{payload['best_candidate']}`",
        f"- Branch status: {payload['judgment']['branch_status']}",
        f"- Freeze recommendation: {payload['judgment']['freeze_recommendation']}",
        "",
        "## References",
        "",
        f"- Current exhaustion baseline dReturn vs Binary: {payload['reference']['current_exhaustion']['delta_vs_binary']['Return_pct']:+.2f}pp",
        f"- Current exhaustion baseline dMaxDD vs Binary: {payload['reference']['current_exhaustion']['delta_vs_binary']['MaxDD_improvement_pct']:+.2f}pp",
        f"- Current best refinement (`sq25_base_all`) dReturn vs Binary: {payload['reference']['sq25_base_all']['delta_vs_binary']['Return_pct']:+.2f}pp",
        f"- Current best refinement (`sq25_base_all`) dMaxDD vs Binary: {payload['reference']['sq25_base_all']['delta_vs_binary']['MaxDD_improvement_pct']:+.2f}pp",
        f"- Current best refinement WF strict: {payload['reference']['sq25_base_all']['walk_forward']['strict_win_ratio']:.2f}",
        "",
        "## Candidate Table",
        "",
        "| Candidate | dRet vs Binary | dMaxDD vs Binary | dRet vs sq25 | dMaxDD vs sq25 | WF strict | Exp delta vs sq25 | Affected remaining strong | Driver |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, row in payload["candidates"].items():
        d_bin = row["delta_vs_binary"]
        d_ref = row["delta_vs_sq25_base_all"]
        lines.append(
            f"| {key} | {d_bin['Return_pct']:+.2f}pp | {d_bin['MaxDD_improvement_pct']:+.2f}pp | "
            f"{d_ref['Return_pct']:+.2f}pp | {d_ref['MaxDD_improvement_pct']:+.2f}pp | "
            f"{row['walk_forward']['default']['strict_win_ratio']:.2f} | "
            f"{row['exposure_diagnostics']['avg_total_exposure_delta_vs_sq25_base_all_pct']:+.2f}pp | "
            f"{row['affected_subset']['affected_count']} | {row['dominant_driver']} |"
        )
    lines.extend([
        "",
        "## Best Candidate Audit",
        "",
        f"- Dominant driver: {best['dominant_driver']}",
        f"- Remaining strongs affected: {best['affected_subset']['affected_count']}",
        f"- Affected avg trade move: {best['affected_subset']['affected_stats']['avg_trade_move_pct']:+.2f}%",
        f"- Affected win rate: {best['affected_subset']['affected_stats']['win_rate_pct']:.1f}%",
        f"- Unaffected remaining strong avg trade move: {best['affected_subset']['unaffected_strong_stats']['avg_trade_move_pct']:+.2f}%",
        f"- Avg exposure delta vs sq25_base_all: {best['exposure_diagnostics']['avg_total_exposure_delta_vs_sq25_base_all_pct']:+.2f}pp",
        f"- Avg addon weight when active vs sq25_base_all: {best['exposure_diagnostics']['avg_addon_weight_when_active_vs_sq25_base_all']:+.3f}",
        f"- Stress delta vs same scheme: Return {best['execution_stress']['Return_pct']:+.2f}pp, MaxDD {best['execution_stress']['MaxDD_improvement_pct']:+.2f}pp",
        f"- Secondary veto thresholds: {best['thresholds_full_sample']['secondary_veto']}",
        "",
        "## Direct Answers",
        "",
        f"1. Did any compound repair fully close the remaining drawdown gap? {payload['judgment']['answer_1']}",
        f"2. Was the gain real selection repair or simple suppression? {payload['judgment']['answer_2']}",
        f"3. Is the line finally promotable? {payload['judgment']['answer_3']}",
        f"4. If not, should this branch now be frozen as promising-but-not-promotable archive? {payload['judgment']['answer_4']}",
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
    entries_default = enrich_entries(base_default, df_4h)
    entries_stress = enrich_entries(base_stress, df_4h)

    binary_plan_default = constant_weight_plan(entries_default, GRADE_WEIGHTS["base"])
    binary_default = simulate_combo_from_plan(df_4h, binary_plan_default, float(params_default.commission_pct))

    graded_plan_default, _ = assign_main_candidate(entries_default, pd.Series(True, index=entries_default.index), {"name": "graded_base", "description": "", "steps": []})
    graded_default = simulate_combo_from_plan(df_4h, graded_plan_default, float(params_default.commission_pct))

    current_plan_default, current_thresholds = assign_main_candidate(entries_default, pd.Series(True, index=entries_default.index), current_exhaustion_config())
    current_plan_stress, _ = assign_main_candidate(entries_stress, pd.Series(True, index=entries_stress.index), current_exhaustion_config())
    current_default = simulate_combo_from_plan(df_4h, current_plan_default, float(params_default.commission_pct))
    current_stress = simulate_combo_from_plan(df_4h, current_plan_stress, float(params_stress.commission_pct))
    current_walk = walk_forward_generic(
        df_4h,
        entries_default,
        float(params_default.commission_pct),
        lambda e, m: assign_main_candidate(e, m, current_exhaustion_config()),
    )

    reference_plan_default, reference_thresholds = build_reference_plan(entries_default, pd.Series(True, index=entries_default.index))
    reference_plan_stress, _ = build_reference_plan(entries_stress, pd.Series(True, index=entries_stress.index))
    reference_default = simulate_combo_from_plan(df_4h, reference_plan_default, float(params_default.commission_pct))
    reference_stress = simulate_combo_from_plan(df_4h, reference_plan_stress, float(params_stress.commission_pct))
    reference_walk = walk_forward_generic(
        df_4h,
        entries_default,
        float(params_default.commission_pct),
        lambda e, m: build_reference_plan(e, m),
    )

    candidates: Dict[str, Dict] = {}
    for item in COMPOUND_CANDIDATES:
        key = f"Core+CompoundRepair[{item['name']}]"
        candidates[key] = run_candidate(
            key,
            item["description"],
            item["secondary_veto"],
            entries_default,
            entries_stress,
            df_4h,
            binary_default,
            graded_default,
            reference_default,
            reference_plan_default,
            float(params_default.commission_pct),
            float(params_stress.commission_pct),
        )

    best_key = choose_best(candidates)
    best = candidates[best_key]

    promotable = bool(
        best["delta_vs_binary"]["MaxDD_improvement_pct"] >= 0.0
        and best["delta_vs_binary"]["Return_pct"] > 0.0
        and best["walk_forward"]["default"]["strict_win_ratio"] >= CURRENT_REPAIR_LINE_STRICT_RATIO
        and best["dominant_driver"] == "better strong selection"
        and not best["exposure_diagnostics"]["accidental_leverage_flag"]
    )
    branch_status = "promotable" if promotable else "promising-but-not-promotable archive"
    freeze_recommendation = "freeze as promising-but-not-promotable archive" if not promotable else "keep active and promote"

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
            "active_extension_line": "compression_breakout",
            "best_current_repair": "Core+ExhaustionRefine[sq25_base_all]",
        },
        "reference": {
            "Core+BinaryAddOn": binary_default["combo_metrics"],
            "current_exhaustion": {
                "metrics": current_default["combo_metrics"],
                "delta_vs_binary": delta_metrics(current_default["combo_metrics"], binary_default["combo_metrics"]),
                "walk_forward": current_walk,
                "thresholds": current_thresholds["exhaustion_downgrade"],
                "execution_stress": stress_compare({"current": current_default}, {"current": current_stress})["current"]["delta_vs_default_same_scheme"],
            },
            "sq25_base_all": {
                "metrics": reference_default["combo_metrics"],
                "delta_vs_binary": delta_metrics(reference_default["combo_metrics"], binary_default["combo_metrics"]),
                "delta_vs_current_exhaustion": delta_metrics(reference_default["combo_metrics"], current_default["combo_metrics"]),
                "walk_forward": reference_walk,
                "thresholds": reference_thresholds,
                "selection_quality_vs_current_exhaustion": summarize_selection_quality(entries_default, current_plan_default, reference_plan_default),
                "execution_stress": stress_compare({"sq25": reference_default}, {"sq25": reference_stress})["sq25"]["delta_vs_default_same_scheme"],
            },
        },
        "candidates": candidates,
        "best_candidate": best_key,
        "judgment": {
            "branch_status": branch_status,
            "freeze_recommendation": freeze_recommendation,
            "answer_1": (
                "Yes."
                if best["delta_vs_binary"]["MaxDD_improvement_pct"] >= 0.0
                else f"No. Best compound repair still leaves dMaxDD vs Binary at {best['delta_vs_binary']['MaxDD_improvement_pct']:+.2f}pp."
            ),
            "answer_2": (
                f"Real selection repair. The affected remaining strong subset averages {best['affected_subset']['affected_stats']['avg_trade_move_pct']:+.2f}% "
                f"while average exposure only changes {best['exposure_diagnostics']['avg_total_exposure_delta_vs_sq25_base_all_pct']:+.2f}pp versus sq25_base_all."
                if best["dominant_driver"] == "better strong selection"
                else f"Mostly {best['dominant_driver']}."
            ),
            "answer_3": "Yes." if promotable else "No.",
            "answer_4": (
                "No freeze needed."
                if promotable
                else "Yes. This final compound repair audit did not clear the remaining drawdown bar, so the branch should now be frozen as a promising-but-not-promotable archive."
            ),
        },
    }
    write_report(payload)
    print(
        json.dumps(
            {
                "best_candidate": best_key,
                "dret_vs_binary": best["delta_vs_binary"]["Return_pct"],
                "dmaxdd_vs_binary": best["delta_vs_binary"]["MaxDD_improvement_pct"],
                "dret_vs_sq25": best["delta_vs_sq25_base_all"]["Return_pct"],
                "dmaxdd_vs_sq25": best["delta_vs_sq25_base_all"]["MaxDD_improvement_pct"],
                "wf_strict": best["walk_forward"]["default"]["strict_win_ratio"],
                "branch_status": branch_status,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
