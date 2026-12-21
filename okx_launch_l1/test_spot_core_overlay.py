"""Tests for spot_core_overlay (scheme A pure logic, offline, not wired)."""
import unittest
from pathlib import Path

from .spot_core_overlay import (
    DEFAULT_PARAMS, OverlayParams, core_exit_actions, discipline_check,
    exposure_status, plan_legs, s_margin_cap, spot_rebalance,
    staleness_grade, trim_exposure,
)

EQ = 10000.0


class MarginCap(unittest.TestCase):
    def test_anchor_binds_at_full_core(self):
        # spot 1.0x equity, haircut 10%, k=2 -> cap 1.8x, below hard 2.0x
        cap = s_margin_cap(EQ, EQ, 0.0)
        self.assertAlmostEqual(cap["cap_notional"], 18000.0)
        self.assertAlmostEqual(cap["cap_x"], 1.8)
        self.assertEqual(cap["binding"], "margin_anchor")
        self.assertTrue(cap["params_unverified"])

    def test_core_zero_relies_on_reserved_cash_only(self):
        cap = s_margin_cap(EQ, 0.0, 2500.0)
        self.assertAlmostEqual(cap["cap_notional"], 5000.0)
        self.assertAlmostEqual(s_margin_cap(EQ, 0.0, 0.0)["cap_notional"], 0.0)

    def test_hard_2x_cap_binds_with_large_collateral(self):
        cap = s_margin_cap(EQ, EQ, EQ)
        self.assertAlmostEqual(cap["cap_notional"], 20000.0)
        self.assertEqual(cap["binding"], "hard_2x")

    def test_k_and_haircut_parameterized(self):
        p = OverlayParams(margin_k=1.0, collateral_haircut=0.5)
        self.assertAlmostEqual(
            s_margin_cap(EQ, EQ, 0.0, p)["cap_notional"], 5000.0)
        p = OverlayParams(margin_k=3.0, collateral_haircut=0.0)
        self.assertAlmostEqual(
            s_margin_cap(EQ, EQ, 0.0, p)["cap_notional"], 20000.0)

    def test_invalid_inputs(self):
        for args in [(0.0, EQ, 0.0), (-1.0, EQ, 0.0), (EQ, -1.0, 0.0),
                     (EQ, EQ, -1.0), (float("nan"), EQ, 0.0)]:
            with self.assertRaises(ValueError):
                s_margin_cap(*args)
        with self.assertRaises(ValueError):
            s_margin_cap(EQ, EQ, 0.0, OverlayParams(collateral_haircut=1.0))
        with self.assertRaises(ValueError):
            s_margin_cap(EQ, EQ, 0.0, OverlayParams(margin_k=0.0))


class PlanLegs(unittest.TestCase):
    def test_full_stack_capped_by_anchor_s2_first(self):
        plan = plan_legs(1.0, 1.5, 0.5, EQ)
        self.assertAlmostEqual(plan.weights["Core"], 1.0)
        self.assertAlmostEqual(plan.weights["S1"], 1.5)
        self.assertAlmostEqual(plan.weights["S2"], 0.3)  # 2.0 -> cap 1.8
        self.assertAlmostEqual(plan.total_delta_x, 2.8)
        self.assertAlmostEqual(plan.core_spot_notional, EQ)
        self.assertAlmostEqual(plan.s1_perp_notional, 15000.0)
        self.assertTrue(plan.allow_new_entries)
        self.assertFalse(plan.kill_triggered)

    def test_anchor_reduction_spills_from_s2_to_s1(self):
        # Core 0.5 -> cap 0.9x; S total 1.5, excess 0.6: S2 0.5 then S1 0.1
        plan = plan_legs(0.5, 1.0, 0.5, EQ)
        self.assertAlmostEqual(plan.weights["S2"], 0.0)
        self.assertAlmostEqual(plan.weights["S1"], 0.9)
        self.assertAlmostEqual(plan.weights["Core"], 0.5)

    def test_core_zero_no_reserve_no_s(self):
        plan = plan_legs(0.0, 1.0, 0.5, EQ, reserved_cash=0.0)
        self.assertEqual(plan.weights, {"Core": 0.0, "S1": 0.0, "S2": 0.0})

    def test_core_zero_with_reserve_keeps_s(self):
        plan = plan_legs(0.0, 1.0, 0.5, EQ, reserved_cash=EQ)
        self.assertAlmostEqual(plan.weights["S1"], 1.0)
        self.assertAlmostEqual(plan.weights["S2"], 0.5)

    def test_hard_cap_then_trim_pipeline(self):
        # S 2.5 -> hard cap 2.0 (S2 cut 0.5), total 3.0 -> trim 2.95 (S2 -0.05)
        plan = plan_legs(1.0, 1.5, 1.0, EQ, reserved_cash=EQ)
        self.assertAlmostEqual(plan.weights["S2"], 0.45)
        self.assertAlmostEqual(plan.total_delta_x, 2.95)

    def test_quantities_from_price(self):
        plan = plan_legs(1.0, 1.0, 0.0, EQ, reserved_cash=EQ, price=50000.0)
        self.assertAlmostEqual(plan.quantities["Core"], 0.2)
        self.assertAlmostEqual(plan.quantities["S1"], 0.2)
        self.assertIsNone(plan_legs(1.0, 0.0, 0.0, EQ).quantities)

    def test_kill_flag_strictly_above_310(self):
        plan = plan_legs(1.0, 1.0, 0.0, EQ, current_total_delta_x=3.10)
        self.assertFalse(plan.kill_triggered)
        plan = plan_legs(1.0, 1.0, 0.0, EQ, current_total_delta_x=3.100001)
        self.assertTrue(plan.kill_triggered)
        self.assertFalse(plan.allow_new_entries)

    def test_invalid_weights(self):
        with self.assertRaises(ValueError):
            plan_legs(1.01, 0.0, 0.0, EQ)   # spot Core cannot lever
        with self.assertRaises(ValueError):
            plan_legs(1.0, -0.1, 0.0, EQ)
        with self.assertRaises(ValueError):
            plan_legs(1.0, 0.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            plan_legs(1.0, 0.0, 0.0, EQ, price=0.0)


class TrimAndStatus(unittest.TestCase):
    def test_status_boundaries(self):
        self.assertEqual(exposure_status(2.95)["status"], "normal")
        self.assertEqual(exposure_status(2.950001)["status"], "trim_required")
        self.assertEqual(exposure_status(3.10)["status"], "trim_required")
        self.assertEqual(exposure_status(3.100001)["status"], "kill")
        self.assertEqual(exposure_status(0.0)["status"], "normal")

    def test_trim_reduces_s2_first(self):
        out = trim_exposure(1.0, 1.5, 0.5)
        self.assertAlmostEqual(out["total_after_x"], 2.95)
        self.assertEqual([r["leg"] for r in out["reductions"]], ["S2"])
        self.assertAlmostEqual(out["weights"]["S2"], 0.45)

    def test_trim_order_s2_then_s1_then_core(self):
        out = trim_exposure(1.0, 1.98, 0.02)
        self.assertEqual([r["leg"] for r in out["reductions"]], ["S2", "S1"])
        p = OverlayParams(trim_target_x=0.9)
        out = trim_exposure(1.0, 0.0, 0.0, p)
        self.assertEqual([r["leg"] for r in out["reductions"]], ["Core"])
        self.assertAlmostEqual(out["weights"]["Core"], 0.9)

    def test_trim_noop_at_or_below_target(self):
        out = trim_exposure(1.0, 1.45, 0.5)
        self.assertEqual(out["reductions"], [])
        self.assertAlmostEqual(out["total_after_x"], 2.95)

    def test_trim_must_stay_below_kill(self):
        with self.assertRaises(ValueError):
            trim_exposure(1.0, 1.0, 1.0,
                          OverlayParams(trim_target_x=3.10, kill_x=3.10))


class CoreExit(unittest.TestCase):
    def test_s_reduced_before_spot_sale(self):
        # Core 1.0->0.5: post-sale cap 9000, S held 10000, shortfall 1000
        out = core_exit_actions(EQ, 5000.0, 8000.0, 2000.0, EQ, 0.0)
        self.assertEqual([(a["seq"], a["action"], a["leg"])
                          for a in out["actions"]],
                         [(1, "reduce_perp", "S2"), (2, "sell_spot", "Core")])
        self.assertAlmostEqual(out["actions"][0]["notional"], 1000.0)
        self.assertAlmostEqual(out["actions"][1]["notional"], 5000.0)
        self.assertFalse(out["proceeds_counted_as_margin"])

    def test_exit_to_zero_cuts_s2_then_s1_then_sells(self):
        # Core->0, reserve 1000 -> cap 2000; S 9500, shortfall 7500
        out = core_exit_actions(EQ, 0.0, 9000.0, 500.0, EQ, 1000.0)
        self.assertEqual([a["leg"] for a in out["actions"]],
                         ["S2", "S1", "Core"])
        self.assertAlmostEqual(out["actions"][0]["notional"], 500.0)
        self.assertAlmostEqual(out["actions"][1]["notional"], 7000.0)
        self.assertAlmostEqual(out["actions"][2]["notional"], EQ)

    def test_coverage_sufficient_sells_spot_only(self):
        out = core_exit_actions(EQ, 5000.0, 4000.0, 1000.0, EQ, 0.0)
        self.assertEqual([a["action"] for a in out["actions"]], ["sell_spot"])
        self.assertEqual(out["reason"], "coverage_sufficient")

    def test_exact_coverage_needs_no_s_reduction(self):
        out = core_exit_actions(EQ, 5000.0, 9000.0, 0.0, EQ, 0.0)
        self.assertEqual([a["action"] for a in out["actions"]], ["sell_spot"])
        self.assertAlmostEqual(out["coverage_shortfall_notional"], 0.0)

    def test_core_zero_s_supported_by_reserve(self):
        out = core_exit_actions(EQ, 0.0, 8000.0, 0.0, EQ, 5000.0)
        self.assertEqual([a["action"] for a in out["actions"]], ["sell_spot"])

    def test_core_zero_no_reserve_cuts_all_s(self):
        out = core_exit_actions(EQ, 0.0, 8000.0, 1000.0, EQ, 0.0)
        self.assertEqual([a["leg"] for a in out["actions"]],
                         ["S2", "S1", "Core"])
        self.assertAlmostEqual(
            sum(a["notional"] for a in out["actions"][:2]), 9000.0)

    def test_no_reduction_no_actions(self):
        for target in (EQ, 12000.0):
            out = core_exit_actions(EQ, target, 8000.0, 0.0, EQ, 0.0)
            self.assertEqual(out["actions"], [])
            self.assertEqual(out["reason"], "no_core_reduction")


class SpotRebalance(unittest.TestCase):
    def test_within_band_skips(self):
        # band = 2% of equity = 200
        out = spot_rebalance(10000.0, 10150.0, EQ)
        self.assertEqual((out["action"], out["reason"]),
                         ("none", "within_band"))
        out = spot_rebalance(10000.0, 10200.0, EQ)  # exactly at band edge
        self.assertEqual(out["action"], "none")

    def test_outside_band_trades(self):
        out = spot_rebalance(10000.0, 10201.0, EQ)
        self.assertEqual(out["action"], "buy_spot")
        self.assertAlmostEqual(out["order_notional"], 201.0)
        out = spot_rebalance(10000.0, 9000.0, EQ)
        self.assertEqual(out["action"], "sell_spot")
        self.assertAlmostEqual(out["order_notional"], 1000.0)

    def test_dust_skips(self):
        out = spot_rebalance(10000.0, 10020.0, EQ)
        self.assertEqual((out["action"], out["reason"]), ("none", "dust"))
        out = spot_rebalance(0.0, 20.0, EQ)
        self.assertEqual(out["action"], "none")

    def test_full_exit_exempt_from_band_and_dust(self):
        out = spot_rebalance(150.0, 0.0, EQ)
        self.assertEqual(out["action"], "sell_spot")
        self.assertAlmostEqual(out["order_notional"], 150.0)
        out = spot_rebalance(10.0, 0.0, EQ)
        self.assertEqual(out["action"], "sell_spot")

    def test_on_target_and_parameterized_filters(self):
        self.assertEqual(spot_rebalance(5000.0, 5000.0, EQ)["reason"],
                         "on_target")
        p = OverlayParams(spot_band_x=0.0, dust_notional=0.0)
        self.assertEqual(spot_rebalance(10000.0, 10001.0, EQ, p)["action"],
                         "buy_spot")
        p = OverlayParams(spot_band_x=0.10, dust_notional=500.0)
        self.assertEqual(spot_rebalance(10000.0, 10400.0, EQ, p)["reason"],
                         "dust")

    def test_invalid(self):
        with self.assertRaises(ValueError):
            spot_rebalance(-1.0, 0.0, EQ)
        with self.assertRaises(ValueError):
            spot_rebalance(0.0, 0.0, 0.0)


class Staleness(unittest.TestCase):
    def test_fresh_is_normal(self):
        out = staleness_grade(0, 1.0, 1.5, 0.5)
        self.assertEqual((out["grade"], out["action"]), (0, "normal"))
        self.assertTrue(out["allow_new_entries"])
        self.assertEqual(out["weights"], {"Core": 1.0, "S1": 1.5, "S2": 0.5})

    def test_one_cycle_no_new_entries_holdings_kept(self):
        for stale in (1, 2):
            out = staleness_grade(stale, 1.0, 1.5, 0.5)
            self.assertEqual(out["grade"], 1)
            self.assertFalse(out["allow_new_entries"])
            self.assertEqual(out["weights"]["S1"], 1.5)

    def test_one_cycle_clamps_increases_to_current(self):
        cur = {"Core": 0.5, "S1": 1.0, "S2": 0.0}
        out = staleness_grade(1, 1.0, 1.5, 0.5, current=cur)
        self.assertEqual(out["weights"],
                         {"Core": 0.5, "S1": 1.0, "S2": 0.0})
        # reductions still pass through
        out = staleness_grade(1, 0.0, 0.5, 0.0, current=cur)
        self.assertEqual(out["weights"],
                         {"Core": 0.0, "S1": 0.5, "S2": 0.0})

    def test_three_cycles_cut_s_cap_core(self):
        for stale in (3, 5):
            out = staleness_grade(stale, 1.0, 1.5, 0.5)
            self.assertEqual(out["grade"], 2)
            self.assertEqual(out["weights"],
                             {"Core": 0.5, "S1": 0.0, "S2": 0.0})
        out = staleness_grade(3, 0.3, 1.0, 0.0)  # Core below cap untouched
        self.assertEqual(out["weights"]["Core"], 0.3)

    def test_six_cycles_flat(self):
        for stale in (6, 10):
            out = staleness_grade(stale, 1.0, 1.5, 0.5)
            self.assertEqual(out["grade"], 3)
            self.assertEqual(out["weights"],
                             {"Core": 0.0, "S1": 0.0, "S2": 0.0})

    def test_staleness_flows_into_plan(self):
        plan = plan_legs(1.0, 1.5, 0.5, EQ, stale_cycles=3)
        self.assertEqual(plan.weights, {"Core": 0.5, "S1": 0.0, "S2": 0.0})
        plan = plan_legs(1.0, 1.5, 0.5, EQ, stale_cycles=6)
        self.assertEqual(plan.total_delta_x, 0.0)
        plan = plan_legs(1.0, 1.5, 0.5, EQ, stale_cycles=1,
                         current_weights={"Core": 1.0, "S1": 1.0, "S2": 0.0})
        self.assertFalse(plan.allow_new_entries)
        self.assertAlmostEqual(plan.weights["S1"], 1.0)
        self.assertAlmostEqual(plan.weights["S2"], 0.0)

    def test_invalid_cycles(self):
        for bad in (-1, 1.5):
            with self.assertRaises(ValueError):
                staleness_grade(bad, 1.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            staleness_grade(1, 1.0, 0.0, 0.0, params=OverlayParams(
                stale_no_entry_cycles=3, stale_cut_cycles=3))


class Discipline(unittest.TestCase):
    def test_quiet_day_no_record(self):
        out = discipline_check(-2.9, -39.9)
        self.assertEqual(out["records"], [])
        self.assertFalse(out["manual_review"])
        self.assertEqual(out["trade_actions"], [])

    def test_daily_loss_record_only_at_boundary(self):
        out = discipline_check(-3.0, -10.0)
        self.assertEqual([r["kind"] for r in out["records"]], ["daily_loss"])
        self.assertFalse(out["manual_review"])
        self.assertEqual(out["trade_actions"], [])

    def test_drawdown_40_manual_review_at_boundary(self):
        out = discipline_check(0.5, -40.0)
        self.assertTrue(out["manual_review"])
        self.assertEqual(out["trade_actions"], [])

    def test_never_trades_however_bad(self):
        out = discipline_check(-10.0, -60.0, consecutive_daily_loss_days=9)
        self.assertTrue(out["manual_review"])
        self.assertEqual(out["trade_actions"], [])
        self.assertEqual(len(out["records"]), 3)

    def test_consecutive_daily_losses_review(self):
        self.assertFalse(discipline_check(
            -3.5, -20.0, consecutive_daily_loss_days=2)["manual_review"])
        self.assertTrue(discipline_check(
            -3.5, -20.0, consecutive_daily_loss_days=3)["manual_review"])

    def test_discipline_doc_present(self):
        doc = (Path(__file__).resolve().parents[1] / "DISCIPLINE.md") \
            .read_text()
        self.assertIn("-3%", doc)
        self.assertIn("-40%", doc)
        self.assertIn("只记录，不操作", doc)


class OverlayIsolation(unittest.TestCase):
    def test_pure_logic_no_execution_imports(self):
        src = (Path(__file__).resolve().parent / "spot_core_overlay.py") \
            .read_text()
        for forbidden in ("from .engine", "from .broker", "from .api",
                          "from .cli", "import requests", "execution_allowed=True"):
            self.assertNotIn(forbidden, src)
        self.assertEqual(DEFAULT_PARAMS.trim_target_x, 2.95)
        self.assertEqual(DEFAULT_PARAMS.kill_x, 3.10)
        self.assertEqual(DEFAULT_PARAMS.s_cap_x, 2.0)


if __name__ == "__main__":
    unittest.main()
