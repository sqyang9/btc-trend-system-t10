#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Refinement round for the current exhaustion_downgrade AddOn repair line."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from universal_data_updater_5m import DataLoader5m
from v85_research_suite_v2 import ensure_datetime
from v90_addon_exposure_repair_audit import (
    MAIN_CANDIDATES,
    enrich_entries,
    assign_base_grading,
    assign_main_candidate,
    current_research_optimal,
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
    delta_metrics,
    prepare_base_run,
    simulate_combo_from_plan,
    stress_compare,
    with_overrides,
)


REPORT_MD = Path("EXHAUSTION_DOWNGRADE_REFINEMENT_REPORT.md")
REPORT_JSON = Path("exhaustion_downgrade_refinement_report.json")
CURRENT_STRICT_RATIO = 2.0 / 3.0

REFINEMENT_CANDIDATES = [
    {
        "name": "sq25_cap044",
        "description": "Keep current blow-off base downgrade; cap the remaining short-squeeze strong bucket to 0.44.",
        "refinement": {"mode": "cap", "squeeze_quantile": 0.25, "cap_weight": 0.44},
    },
    {
        "name": "sq25_cap042",
        "description": "Keep current blow-off base downgrade; cap the remaining short-squeeze strong bucket to 0.42.",
        "refinement": {"mode": "cap", "squeeze_quantile": 0.25, "cap_weight": 0.42},
    },
    {
        "name": "sq25_base_all",
        "description": "Keep current blow-off base downgrade; downgrade every remaining short-squeeze strong entry to base.",
        "refinement": {"mode": "base", "squeeze_quantile": 0.25},
    },
    {
        "name": "sq35_highwidth_cap044",
        "description": "Keep current blow-off base downgrade; cap a broader short-squeeze + high-width subset to 0.44.",
        "refinement": {"mode": "cap", "squeeze_quantile": 0.35, "cap_weight": 0.44, "require_highwidth": True, "width_quantile": 0.60},
    },
]


def _safe_quantile(series: pd.Series, q: float, fallback: float) -> float:
    clean = series.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return float(fallback)
    return float(clean.quantile(q))


def current_exhaustion_config() -> Dict:
    return next(item for item in MAIN_CANDIDATES if item["name"] == "exhaustion_downgrade")


def apply_refinement(plan: pd.DataFrame, entries: pd.DataFrame, train_mask: pd.Series, config: Dict) -> Tuple[pd.DataFrame, Dict]:
    out = plan.copy()
    current_strong = out["addon_weight"] > GRADE_WEIGHTS["base"]
    train_current_strong = train_mask & current_strong
    ref_mask = train_current_strong if int(train_current_strong.sum()) >= 3 else current_strong

    squeeze_cut = _safe_quantile(entries.loc[ref_mask, "squeeze_count"], float(config["squeeze_quantile"]), entries["squeeze_count"].median())
    mask = current_strong & (entries["squeeze_count"] <= squeeze_cut)
    width_cut = None
    if config.get("require_highwidth"):
        width_cut = _safe_quantile(entries.loc[ref_mask, "bb_width_norm"], float(config["width_quantile"]), entries["bb_width_norm"].median())
        mask = mask & (entries["bb_width_norm"] >= width_cut)

    if config["mode"] == "base":
        out.loc[mask, "grade_label"] = "base"
        out.loc[mask, "addon_weight"] = GRADE_WEIGHTS["base"]
    elif config["mode"] == "cap":
        cap_weight = float(config["cap_weight"])
        out.loc[mask, "grade_label"] = "capped_strong"
        out.loc[mask, "addon_weight"] = np.minimum(out.loc[mask, "addon_weight"].astype(float), cap_weight)
    else:
        raise ValueError(f"unsupported refinement mode: {config['mode']}")

    return out, {
        "squeeze_cut": float(squeeze_cut),
        "width_cut": float(width_cut) if width_cut is not None else None,
        "affected_count": int(mask.sum()),
        "mode": config["mode"],
        "cap_weight": float(config["cap_weight"]) if "cap_weight" in config else None,
    }


def affected_subset_stats(entries: pd.DataFrame, current_plan: pd.DataFrame, refined_plan: pd.DataFrame) -> Dict:
    current_strong = current_plan["addon_weight"] > GRADE_WEIGHTS["base"]
    affected = current_strong & (refined_plan["addon_weight"] < current_plan["addon_weight"])
    unaffected = current_strong & ~affected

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


def driver_label(subset_stats: Dict, exposure_delta_vs_current_pct: float) -> str:
    affected = subset_stats["affected_stats"]
    if affected["count"] and affected["avg_trade_move_pct"] < 0.0 and abs(exposure_delta_vs_current_pct) <= 0.35:
        return "better strong selection"
    if abs(exposure_delta_vs_current_pct) <= 0.35:
        return "better strong sizing"
    return "simple exposure reduction"


def run_candidate(
    key: str,
    description: str,
    refine_cfg: Dict,
    entries_default: pd.DataFrame,
    entries_stress: pd.DataFrame,
    df_4h: pd.DataFrame,
    binary_default: Dict,
    current_default: Dict,
    graded_default: Dict,
    commission_default: float,
    commission_stress: float,
) -> Dict:
    current_plan_default, current_thresholds = assign_main_candidate(entries_default, pd.Series(True, index=entries_default.index), current_exhaustion_config())
    current_plan_stress, _ = assign_main_candidate(entries_stress, pd.Series(True, index=entries_stress.index), current_exhaustion_config())
    refined_default, refine_thresholds = apply_refinement(current_plan_default, entries_default, pd.Series(True, index=entries_default.index), refine_cfg)
    refined_stress, _ = apply_refinement(current_plan_stress, entries_stress, pd.Series(True, index=entries_stress.index), refine_cfg)

    default_sim = simulate_combo_from_plan(df_4h, refined_default, commission_default)
    stress_sim = simulate_combo_from_plan(df_4h, refined_stress, commission_stress)

    walk_default = walk_forward_generic(
        df_4h,
        entries_default,
        commission_default,
        lambda e, m: apply_refinement(
            assign_main_candidate(e, m, current_exhaustion_config())[0],
            e,
            m,
            refine_cfg,
        ),
    )
    walk_stress = walk_forward_generic(
        df_4h,
        entries_stress,
        commission_stress,
        lambda e, m: apply_refinement(
            assign_main_candidate(e, m, current_exhaustion_config())[0],
            e,
            m,
            refine_cfg,
        ),
    )

    subset_stats = affected_subset_stats(entries_default, current_plan_default, refined_default)
    exposure_diag = exposure_diagnostics(binary_default, graded_default, default_sim, current_plan_default, refined_default)
    exposure_diag["avg_total_exposure_delta_vs_current_exhaustion_pct"] = float(
        (default_sim["combo_exposure"].mean() - current_default["combo_exposure"].mean()) * 100.0
    )
    exposure_diag["avg_addon_weight_when_active_vs_current_exhaustion"] = float(
        default_sim["sleeve"]["avg_weight_when_active"] - current_default["sleeve"]["avg_weight_when_active"]
    )

    return {
        "description": description,
        "thresholds_full_sample": {
            "current_exhaustion": current_thresholds["exhaustion_downgrade"],
            "refinement": refine_thresholds,
        },
        "metrics": default_sim["combo_metrics"],
        "delta_vs_binary": delta_metrics(default_sim["combo_metrics"], binary_default["combo_metrics"]),
        "delta_vs_current_exhaustion": delta_metrics(default_sim["combo_metrics"], current_default["combo_metrics"]),
        "walk_forward": {"default": walk_default, "stress": walk_stress},
        "time_slices": time_slice_analysis(binary_default, default_sim),
        "selection_quality_vs_grading": summarize_selection_quality(entries_default, assign_base_grading(entries_default, pd.Series(True, index=entries_default.index))[0], refined_default),
        "affected_subset": subset_stats,
        "dominant_driver": driver_label(subset_stats, exposure_diag["avg_total_exposure_delta_vs_current_exhaustion_pct"]),
        "exposure_diagnostics": exposure_diag,
        "execution_stress": stress_compare({key: default_sim}, {key: stress_sim})[key]["delta_vs_default_same_scheme"],
    }


def choose_best(candidates: Dict[str, Dict]) -> str:
    return sorted(
        candidates,
        key=lambda k: (
            candidates[k]["delta_vs_current_exhaustion"]["MaxDD_improvement_pct"],
            candidates[k]["delta_vs_binary"]["MaxDD_improvement_pct"] >= 0.0,
            candidates[k]["delta_vs_binary"]["Return_pct"] > 0.0,
            candidates[k]["walk_forward"]["default"]["strict_win_ratio"] >= CURRENT_STRICT_RATIO,
            candidates[k]["delta_vs_current_exhaustion"]["Return_pct"],
            candidates[k]["delta_vs_binary"]["Calmar"],
        ),
        reverse=True,
    )[0]


def write_report(payload: Dict) -> None:
    REPORT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    best = payload["candidates"][payload["best_candidate"]]
    lines = [
        "# Exhaustion Downgrade Refinement Report",
        "",
        "## Final Judgment",
        "",
        f"- Best refinement candidate: `{payload['best_candidate']}`",
        f"- Line status: {payload['judgment']['line_status']}",
        "",
        "## Reference",
        "",
        f"- Current exhaustion baseline dReturn vs Binary: {payload['reference']['current_exhaustion']['delta_vs_binary']['Return_pct']:+.2f}pp",
        f"- Current exhaustion baseline dMaxDD vs Binary: {payload['reference']['current_exhaustion']['delta_vs_binary']['MaxDD_improvement_pct']:+.2f}pp",
        f"- Current exhaustion baseline WF strict: {payload['reference']['current_exhaustion']['walk_forward']['strict_win_ratio']:.2f}",
        "",
        "## Candidate Table",
        "",
        "| Candidate | dRet vs Binary | dMaxDD vs Binary | dRet vs CurrentEx | dMaxDD vs CurrentEx | WF strict | Exp delta vs CurrentEx | Affected strong count | Affected avg move | Driver |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, row in payload["candidates"].items():
        d_bin = row["delta_vs_binary"]
        d_cur = row["delta_vs_current_exhaustion"]
        aff = row["affected_subset"]["affected_stats"]
        exp = row["exposure_diagnostics"]
        lines.append(
            f"| {key} | {d_bin['Return_pct']:+.2f}pp | {d_bin['MaxDD_improvement_pct']:+.2f}pp | {d_cur['Return_pct']:+.2f}pp | {d_cur['MaxDD_improvement_pct']:+.2f}pp | "
            f"{row['walk_forward']['default']['strict_win_ratio']:.2f} | {exp['avg_total_exposure_delta_vs_current_exhaustion_pct']:+.2f}pp | {row['affected_subset']['affected_count']} | {aff['avg_trade_move_pct']:+.2f}% | {row['dominant_driver']} |"
        )
    lines.extend([
        "",
        "## Best Candidate Bad-Strong Pattern",
        "",
        f"- Affected strong count: {best['affected_subset']['affected_count']}",
        f"- Affected strong avg trade move: {best['affected_subset']['affected_stats']['avg_trade_move_pct']:+.2f}%",
        f"- Affected strong win rate: {best['affected_subset']['affected_stats']['win_rate_pct']:.1f}%",
        f"- Unaffected strong avg trade move: {best['affected_subset']['unaffected_strong_stats']['avg_trade_move_pct']:+.2f}%",
        f"- Current exhaustion thresholds: {best['thresholds_full_sample']['current_exhaustion']}",
        f"- Refinement thresholds: {best['thresholds_full_sample']['refinement']}",
        "",
        "## Direct Answers",
        "",
        f"1. Did refinement improve on the current exhaustion_downgrade baseline? {payload['judgment']['answer_1']}",
        f"2. What specific bad-strong pattern is being isolated? {payload['judgment']['answer_2']}",
        f"3. Is the improvement still driven by better strong selection? {payload['judgment']['answer_3']}",
        f"4. Does any refined candidate fully repair drawdown underperformance vs Binary baseline? {payload['judgment']['answer_4']}",
        f"5. Is the line now promotable, still promising-but-not-promotable, or exhausted? {payload['judgment']['answer_5']}",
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
    binary_plan_stress = constant_weight_plan(entries_stress, GRADE_WEIGHTS["base"])
    binary_default = simulate_combo_from_plan(df_4h, binary_plan_default, float(params_default.commission_pct))
    binary_stress = simulate_combo_from_plan(df_4h, binary_plan_stress, float(params_stress.commission_pct))

    graded_plan_default, _ = assign_base_grading(entries_default, pd.Series(True, index=entries_default.index))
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

    candidates: Dict[str, Dict] = {}
    for item in REFINEMENT_CANDIDATES:
        key = f"Core+ExhaustionRefine[{item['name']}]"
        candidates[key] = run_candidate(
            key,
            item["description"],
            item["refinement"],
            entries_default,
            entries_stress,
            df_4h,
            binary_default,
            current_default,
            graded_default,
            float(params_default.commission_pct),
            float(params_stress.commission_pct),
        )

    best_key = choose_best(candidates)
    best = candidates[best_key]
    best_mode = best["thresholds_full_sample"]["refinement"]["mode"]
    best_action_text = "downgrades the remaining short-squeeze strong bucket to base" if best_mode == "base" else "caps the remaining short-squeeze strong bucket"
    line_status = "promotable" if (
        best["delta_vs_binary"]["MaxDD_improvement_pct"] >= 0.0
        and best["delta_vs_binary"]["Return_pct"] > 0.0
        and best["walk_forward"]["default"]["strict_win_ratio"] >= CURRENT_STRICT_RATIO
        and best["dominant_driver"] == "better strong selection"
        and not best["exposure_diagnostics"]["accidental_leverage_flag"]
    ) else (
        "still promising-but-not-promotable"
        if best["delta_vs_current_exhaustion"]["MaxDD_improvement_pct"] > 0.0
        else "exhausted"
    )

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
        },
        "reference": {
            "Core+BinaryAddOn": binary_default["combo_metrics"],
            "Core+GradedAddOn[compression_breakout]": graded_default["combo_metrics"],
            "current_exhaustion": {
                "delta_vs_binary": delta_metrics(current_default["combo_metrics"], binary_default["combo_metrics"]),
                "metrics": current_default["combo_metrics"],
                "walk_forward": current_walk,
                "thresholds": current_thresholds["exhaustion_downgrade"],
                "execution_stress": stress_compare({"current": current_default}, {"current": current_stress})["current"]["delta_vs_default_same_scheme"],
            },
        },
        "candidates": candidates,
        "best_candidate": best_key,
        "judgment": {
            "line_status": line_status,
            "answer_1": (
                f"Yes. {best_key} improves the current exhaustion baseline by dReturn {best['delta_vs_current_exhaustion']['Return_pct']:+.2f}pp and "
                f"dMaxDD {best['delta_vs_current_exhaustion']['MaxDD_improvement_pct']:+.2f}pp."
                if best["delta_vs_current_exhaustion"]["MaxDD_improvement_pct"] > 0.0
                else f"No. Best refinement only moves dMaxDD {best['delta_vs_current_exhaustion']['MaxDD_improvement_pct']:+.2f}pp versus the current exhaustion baseline."
            ),
            "answer_2": (
                "The bad-strong pattern is a short-squeeze breakout bucket: relatively low squeeze persistence, then oversized post-breakout expansion. "
                f"The worst subset is the extreme blow-off case with both high bar-range and high stretch-vs-box; the best refinement then {best_action_text}."
            ),
            "answer_3": (
                "Yes."
                if best["dominant_driver"] == "better strong selection"
                else f"No. The best candidate is drifting toward {best['dominant_driver']}."
            ),
            "answer_4": (
                "Yes."
                if best["delta_vs_binary"]["MaxDD_improvement_pct"] >= 0.0
                else f"No. Best refined dMaxDD vs Binary is still {best['delta_vs_binary']['MaxDD_improvement_pct']:+.2f}pp."
            ),
            "answer_5": (
                "Promotable."
                if line_status == "promotable"
                else "Still promising-but-not-promotable."
                if line_status == "still promising-but-not-promotable"
                else "Exhausted."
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
                "dret_vs_current_ex": best["delta_vs_current_exhaustion"]["Return_pct"],
                "dmaxdd_vs_current_ex": best["delta_vs_current_exhaustion"]["MaxDD_improvement_pct"],
                "line_status": line_status,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
