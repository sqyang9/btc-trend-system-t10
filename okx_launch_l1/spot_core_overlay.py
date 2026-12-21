"""Scheme-A spot-Core overlay: pure planning logic only (offline, not wired).

Frozen T10 signal definitions/parameters are untouched. This module only maps
already-allocated target weights (Core/S1/S2, e.g. runtime_enhanced.budget
.allocate output) onto a Core-spot + S-USDT-perpetual leg plan and applies
structural rules agreed 2026-12-20:

* S-leg margin anchor: S notional cap =
  min(2.0 * equity, k * (spot_collateral_value * (1 - haircut) + reserved_cash))
* Core-exit linkage: before selling spot, compute post-sale S coverage;
  if insufficient, reduce S legs first (S2, then S1), then sell spot.
  At Core=0 the S legs are supported by reserved cash only.
* Spot rebalance tolerance band + dust-order filter (parameterized).
* Total-delta trim to 2.95x (reduce S2 -> S1 -> Core); the existing 3.10x
  exposure kill in engine.guard is retained unchanged (flagged here only).
* Signal-staleness grading: >=1 cycle no new entries, >=3 cycles cut S legs
  and cap Core at 0.5, >=6 cycles flat.
* Daily-loss / drawdown discipline: record / manual-review flags only,
  never trade actions (see DISCIPLINE.md at the tree root).

UNVERIFIED PARAMETERS: k and haircut defaults below are conservative
placeholders. They MUST be checked against OKX unified-margin rules and
demo-account behaviour (collateral haircut, whether spot sale proceeds count
as margin immediately, reserved-cash segregation) before any contract or
deployment decision. This module places no orders, reads no account, sends
no alerts (phone alerts were explicitly declined), and is NOT called by
engine/cli/signals -- wiring it into execution is a separate, reviewed step.
execution_allowed stays False (provenance.py); nothing here changes that.
"""
from dataclasses import dataclass, field
import math

# Reduction priority everywhere in this overlay: S2 first, then S1, Core last.
REDUCTION_ORDER = ("S2", "S1", "Core")


@dataclass(frozen=True)
class OverlayParams:
    """Governance parameters. Defaults are conservative placeholders.

    margin_k / collateral_haircut: UNVERIFIED, pending OKX unified-margin
    rules + demo verification. margin_k=2.0 requires collateral >= 50% of
    S notional; haircut=0.10 discounts spot BTC collateral by 10%.
    reserved cash is a state input (segregated USDT), not a parameter:
    at Core=1 spot occupies the equity, so S margin comes from the spot
    collateral; at Core=0 only reserved cash supports S.
    """

    s_cap_x: float = 2.0            # hard S-leg cap, multiple of equity
    margin_k: float = 2.0           # UNVERIFIED placeholder, see above
    collateral_haircut: float = 0.10  # UNVERIFIED placeholder, see above
    trim_target_x: float = 2.95     # total-delta trim target (agreed)
    kill_x: float = 3.10            # existing engine kill, retained as-is
    spot_band_x: float = 0.02       # spot rebalance band, fraction of equity
    dust_notional: float = 25.0     # spot orders below this notional skipped
    stale_no_entry_cycles: int = 1
    stale_cut_cycles: int = 3
    stale_flat_cycles: int = 6
    stale_core_cap: float = 0.5
    daily_loss_record_pct: float = -3.0    # record only, never act
    drawdown_review_pct: float = -40.0     # manual review flag only
    consecutive_daily_loss_review_days: int = 3

    def validate(self):
        _finite("s_cap_x", self.s_cap_x, positive=True)
        _finite("margin_k", self.margin_k, positive=True)
        _finite("collateral_haircut", self.collateral_haircut)
        if not 0.0 <= self.collateral_haircut < 1.0:
            raise ValueError("collateral_haircut must be in [0, 1)")
        _finite("trim_target_x", self.trim_target_x, positive=True)
        _finite("kill_x", self.kill_x, positive=True)
        if not self.trim_target_x < self.kill_x:
            raise ValueError("trim_target_x must be below kill_x")
        _finite("spot_band_x", self.spot_band_x)
        _finite("dust_notional", self.dust_notional)
        if self.spot_band_x < 0 or self.dust_notional < 0:
            raise ValueError("spot band/dust must be non-negative")
        if not (0 < self.stale_no_entry_cycles < self.stale_cut_cycles
                < self.stale_flat_cycles):
            raise ValueError("staleness thresholds must be increasing")
        if not 0.0 <= self.stale_core_cap <= 1.0:
            raise ValueError("stale_core_cap must be in [0, 1]")
        _finite("daily_loss_record_pct", self.daily_loss_record_pct)
        _finite("drawdown_review_pct", self.drawdown_review_pct)
        if self.daily_loss_record_pct > 0 or self.drawdown_review_pct > 0:
            raise ValueError("discipline thresholds must be non-positive")
        if self.consecutive_daily_loss_review_days < 1:
            raise ValueError("consecutive_daily_loss_review_days must be >= 1")
        return self


DEFAULT_PARAMS = OverlayParams()


def _finite(name, value, positive=False):
    v = float(value)
    if not math.isfinite(v):
        raise ValueError("%s must be finite" % name)
    if positive and v <= 0:
        raise ValueError("%s must be positive" % name)
    return v


def _nonneg(name, value):
    v = _finite(name, value)
    if v < 0:
        raise ValueError("%s must be non-negative" % name)
    return v


def _weights(core, s1, s2):
    core = _nonneg("core weight", core)
    s1 = _nonneg("s1 weight", s1)
    s2 = _nonneg("s2 weight", s2)
    if core > 1.0:
        # Spot Core cannot be levered; allocate() already caps Core at 1.
        raise ValueError("core spot weight must be <= 1")
    return {"Core": core, "S1": s1, "S2": s2}


def _reduce(weights, excess_x):
    """Reduce weights by excess_x in S2 -> S1 -> Core order.

    Returns (new_weights, reductions) where reductions is an ordered list of
    {"leg", "reduce_x"} with only legs actually reduced.
    """
    out = dict(weights)
    reductions = []
    remaining = max(0.0, excess_x)
    for leg in REDUCTION_ORDER:
        if remaining <= 1e-12:
            break
        cut = min(out[leg], remaining)
        if cut > 1e-12:
            out[leg] -= cut
            remaining -= cut
            reductions.append({"leg": leg, "reduce_x": cut})
    return out, reductions


# ---------------------------------------------------------------- margin cap

def s_margin_cap(equity, spot_collateral_value, reserved_cash,
                 params=DEFAULT_PARAMS):
    """S-leg notional cap anchored to spot collateral + reserved cash.

    cap = min(s_cap_x * equity,
              margin_k * (spot_value * (1 - haircut) + reserved_cash))

    k/haircut are UNVERIFIED placeholders pending OKX unified-margin rules
    and demo verification (see module docstring).
    """
    params.validate()
    equity = _finite("equity", equity, positive=True)
    spot = _nonneg("spot_collateral_value", spot_collateral_value)
    reserved = _nonneg("reserved_cash", reserved_cash)
    collateral = spot * (1.0 - params.collateral_haircut) + reserved
    anchored = params.margin_k * collateral
    hard = params.s_cap_x * equity
    cap = min(hard, anchored)
    return {
        "cap_notional": cap,
        "cap_x": cap / equity,
        "collateral_value": collateral,
        "anchored_cap_notional": anchored,
        "hard_cap_notional": hard,
        "binding": "hard_2x" if hard <= anchored else "margin_anchor",
        "params_unverified": True,
    }


# ------------------------------------------------------- trim / kill status

def exposure_status(total_delta_x, params=DEFAULT_PARAMS):
    """Classify total delta: normal / trim_required / kill.

    Trim target 2.95x (agreed buffer); kill 3.10x retained from the existing
    engine guard, which kills only strictly above 3.10 -- boundary matches.
    """
    params.validate()
    total = _nonneg("total_delta_x", total_delta_x)
    if total > params.kill_x:
        status = "kill"
    elif total > params.trim_target_x:
        status = "trim_required"
    else:
        status = "normal"
    return {"total_delta_x": total, "status": status,
            "trim_target_x": params.trim_target_x, "kill_x": params.kill_x}


def trim_exposure(core, s1, s2, params=DEFAULT_PARAMS):
    """Trim total delta to trim_target_x, reducing S2 -> S1 -> Core."""
    params.validate()
    weights = _weights(core, s1, s2)
    total = sum(weights.values())
    status = exposure_status(total, params)
    if total <= params.trim_target_x:
        return {"weights": weights, "reductions": [], "total_before_x": total,
                "total_after_x": total, "status_before": status["status"]}
    out, reductions = _reduce(weights, total - params.trim_target_x)
    return {"weights": out, "reductions": reductions,
            "total_before_x": total, "total_after_x": sum(out.values()),
            "status_before": status["status"]}


# ------------------------------------------------------------ staleness

def staleness_grade(stale_cycles, core, s1, s2, current=None,
                    params=DEFAULT_PARAMS):
    """Grade a stale signal. Pure function, no orders, no alerts.

    stale_cycles = whole 4h cycles since the last valid signal.
      < 1 : normal
      >=1 : no new entries / no increases (holdings may be held or reduced)
      >=3 : cut S legs to zero, cap Core at stale_core_cap (0.5)
      >=6 : flat (all target weights zero)

    If current weights are given, the >=1 grade also clamps every leg to at
    most its current weight so an increase cannot slip through as a "hold".
    """
    params.validate()
    if isinstance(stale_cycles, bool) or int(stale_cycles) != stale_cycles:
        raise ValueError("stale_cycles must be a whole number of cycles")
    stale = int(stale_cycles)
    if stale < 0:
        raise ValueError("stale_cycles must be non-negative")
    weights = _weights(core, s1, s2)
    if stale >= params.stale_flat_cycles:
        grade, action = 3, "flatten_all"
        out = {"Core": 0.0, "S1": 0.0, "S2": 0.0}
        allow_new = False
    elif stale >= params.stale_cut_cycles:
        grade, action = 2, "cut_s_cap_core"
        out = {"Core": min(weights["Core"], params.stale_core_cap),
               "S1": 0.0, "S2": 0.0}
        allow_new = False
    elif stale >= params.stale_no_entry_cycles:
        grade, action = 1, "no_new_entries"
        out = dict(weights)
        if current is not None:
            cur = _weights(current["Core"], current["S1"], current["S2"])
            out = {leg: min(out[leg], cur[leg]) for leg in out}
        allow_new = False
    else:
        grade, action = 0, "normal"
        out = dict(weights)
        allow_new = True
    return {"grade": grade, "action": action, "stale_cycles": stale,
            "allow_new_entries": allow_new, "weights": out}


# -------------------------------------------------------- spot rebalance

def spot_rebalance(current_spot_notional, target_spot_notional, equity,
                   params=DEFAULT_PARAMS):
    """Decide a spot rebalance order under band + dust filters.

    Skips the order when |delta| is inside the tolerance band
    (spot_band_x * equity) or below the dust notional, to cut the small
    rebalancing orders that dominate spot fees. A full exit (target == 0)
    is exempt from both filters: Core=0 must actually reach zero spot.
    """
    params.validate()
    equity = _finite("equity", equity, positive=True)
    current = _nonneg("current_spot_notional", current_spot_notional)
    target = _nonneg("target_spot_notional", target_spot_notional)
    delta = target - current
    base = {"current_notional": current, "target_notional": target,
            "delta_notional": delta,
            "band_notional": params.spot_band_x * equity,
            "dust_notional": params.dust_notional}
    if abs(delta) <= 1e-12:
        return dict(base, action="none", order_notional=0.0, reason="on_target")
    if target == 0.0 and delta < 0:
        return dict(base, action="sell_spot", order_notional=-delta,
                    reason="full_exit_exempt_from_band_and_dust")
    if abs(delta) < params.dust_notional:
        return dict(base, action="none", order_notional=0.0, reason="dust")
    if abs(delta) <= params.spot_band_x * equity:
        return dict(base, action="none", order_notional=0.0,
                    reason="within_band")
    return dict(base,
                action="buy_spot" if delta > 0 else "sell_spot",
                order_notional=abs(delta), reason="rebalance")


# ---------------------------------------------------------- Core exit order

def core_exit_actions(current_core_notional, target_core_notional,
                      current_s1_notional, current_s2_notional, equity,
                      reserved_cash, params=DEFAULT_PARAMS):
    """Ordered actions for a Core reduction, margin coverage checked first.

    Coverage after the sale is computed from the REMAINING spot collateral
    plus pre-existing reserved cash. Sale proceeds are deliberately NOT
    counted as reserved cash (conservative: proceeds may be unsettled or
    withdrawn; whether OKX counts them instantly is a demo-verification
    item, not an assumption). If current S notional exceeds the post-sale
    cap, S legs are reduced first (S2, then S1) and only then is spot sold.
    At target Core=0, S is supported by reserved cash only.

    Returns ordered actions; each is {"seq", "action", "leg", "notional"}.
    No reduction requested -> no actions (increases go through plan_legs /
    spot_rebalance, buys of spot only add collateral).
    """
    params.validate()
    equity = _finite("equity", equity, positive=True)
    cur_core = _nonneg("current_core_notional", current_core_notional)
    tgt_core = _nonneg("target_core_notional", target_core_notional)
    s1 = _nonneg("current_s1_notional", current_s1_notional)
    s2 = _nonneg("current_s2_notional", current_s2_notional)
    reserved = _nonneg("reserved_cash", reserved_cash)
    cap_after = s_margin_cap(equity, tgt_core, reserved, params)
    result = {
        "actions": [],
        "spot_sale_notional": max(0.0, cur_core - tgt_core),
        "s_notional_before": s1 + s2,
        "s_cap_after": cap_after,
        "coverage_shortfall_notional": max(
            0.0, (s1 + s2) - cap_after["cap_notional"]),
        "proceeds_counted_as_margin": False,
    }
    if tgt_core >= cur_core:
        result["reason"] = "no_core_reduction"
        return result
    actions = []
    shortfall = result["coverage_shortfall_notional"]
    # Reduce S2 first, then S1, exactly enough to fit the post-sale cap.
    for leg, held in (("S2", s2), ("S1", s1)):
        if shortfall <= 1e-12:
            break
        cut = min(held, shortfall)
        if cut > 1e-12:
            actions.append({"action": "reduce_perp", "leg": leg,
                            "notional": cut,
                            "reason": "margin_coverage_before_spot_sale"})
            shortfall -= cut
    actions.append({"action": "sell_spot", "leg": "Core",
                    "notional": cur_core - tgt_core,
                    "reason": "core_reduction_after_s_coverage_ok"})
    for i, act in enumerate(actions, 1):
        act["seq"] = i
    result["actions"] = actions
    result["reason"] = ("s_reduced_before_spot_sale" if len(actions) > 1
                        else "coverage_sufficient")
    return result


# ------------------------------------------------------------- discipline

def discipline_check(daily_return_pct, drawdown_pct,
                     consecutive_daily_loss_days=0, params=DEFAULT_PARAMS):
    """Daily-loss / drawdown discipline: records and review flags ONLY.

    Agreed 2026-12-20 (DISCIPLINE.md): a -3% day is recorded, never acted
    on (auto-stopping on daily loss historically destroys the strategy);
    drawdown <= -40% flags one manual review (check faults/data/exposure,
    not signal correctness); 3 consecutive -3% days flag a manual status
    look. This function NEVER emits trade actions, at any input values.
    The existing 3.10x exposure kill and staleness grading are separate
    mechanisms and are not softened by this discipline.
    """
    params.validate()
    daily = _finite("daily_return_pct", daily_return_pct)
    dd = _finite("drawdown_pct", drawdown_pct)
    if isinstance(consecutive_daily_loss_days, bool) or \
            int(consecutive_daily_loss_days) != consecutive_daily_loss_days or \
            consecutive_daily_loss_days < 0:
        raise ValueError("consecutive_daily_loss_days must be a non-negative int")
    records, review_reasons = [], []
    if daily <= params.daily_loss_record_pct:
        records.append({"kind": "daily_loss", "daily_return_pct": daily,
                        "threshold_pct": params.daily_loss_record_pct,
                        "action": "record_only"})
    if dd <= params.drawdown_review_pct:
        records.append({"kind": "drawdown", "drawdown_pct": dd,
                        "threshold_pct": params.drawdown_review_pct,
                        "action": "manual_review"})
        review_reasons.append("drawdown_at_or_below_%g_pct"
                              % params.drawdown_review_pct)
    if consecutive_daily_loss_days >= params.consecutive_daily_loss_review_days:
        records.append({"kind": "consecutive_daily_losses",
                        "days": int(consecutive_daily_loss_days),
                        "action": "manual_review"})
        review_reasons.append("consecutive_daily_losses_%d_days"
                              % consecutive_daily_loss_days)
    return {"records": records,
            "manual_review": bool(review_reasons),
            "review_reasons": review_reasons,
            "trade_actions": []}  # by construction: discipline never trades


# --------------------------------------------------------------- leg plan

@dataclass
class LegPlan:
    weights: dict                 # final Core/S1/S2 weights (x equity)
    core_spot_notional: float
    s1_perp_notional: float
    s2_perp_notional: float
    total_delta_x: float
    s_cap: dict                   # s_margin_cap detail at target spot value
    allow_new_entries: bool
    kill_triggered: bool          # current exposure above 3.10x (engine kills)
    reasons: list = field(default_factory=list)
    quantities: dict = None       # base quantities if price supplied


def plan_legs(core, s1, s2, equity, reserved_cash=0.0, price=None,
              stale_cycles=0, current_weights=None, current_total_delta_x=None,
              params=DEFAULT_PARAMS):
    """Map target weights to a Core-spot / S-perp leg plan (pure).

    Pipeline, in order: staleness grading -> S margin-anchor cap (anchored
    to the TARGET spot value, reduced S2 then S1) -> 2.95x total-delta trim
    (S2 -> S1 -> Core). If current exposure is already above the 3.10x kill,
    the plan is flagged kill_triggered and new entries are disallowed; the
    flatten itself remains the existing engine kill path, not this overlay.
    """
    params.validate()
    equity = _finite("equity", equity, positive=True)
    reserved = _nonneg("reserved_cash", reserved_cash)
    reasons = []

    graded = staleness_grade(stale_cycles, core, s1, s2,
                             current=current_weights, params=params)
    weights = graded["weights"]
    if graded["grade"]:
        reasons.append("staleness_%s" % graded["action"])

    cap = s_margin_cap(equity, weights["Core"] * equity, reserved, params)
    s_total_x = weights["S1"] + weights["S2"]
    if s_total_x > cap["cap_x"]:
        weights, reductions = _reduce(
            weights, s_total_x - cap["cap_x"])
        # _reduce may touch Core only after S legs are exhausted; here the
        # excess is within S by construction (cap_x >= 0), so Core is safe.
        reasons.append("s_capped_by_%s" % cap["binding"])
        reasons.extend("reduce_%s_%.6fx" % (r["leg"], r["reduce_x"])
                       for r in reductions)

    trimmed = trim_exposure(weights["Core"], weights["S1"], weights["S2"],
                            params)
    if trimmed["reductions"]:
        weights = trimmed["weights"]
        reasons.append("trim_to_%.2fx" % params.trim_target_x)
        reasons.extend("trim_%s_%.6fx" % (r["leg"], r["reduce_x"])
                       for r in trimmed["reductions"])

    kill = False
    allow_new = graded["allow_new_entries"]
    if current_total_delta_x is not None:
        status = exposure_status(current_total_delta_x, params)
        if status["status"] == "kill":
            kill = True
            allow_new = False
            reasons.append("current_exposure_above_kill_%.2fx" % params.kill_x)

    quantities = None
    if price is not None:
        price = _finite("price", price, positive=True)
        quantities = {leg: weights[leg] * equity / price for leg in weights}

    return LegPlan(
        weights=weights,
        core_spot_notional=weights["Core"] * equity,
        s1_perp_notional=weights["S1"] * equity,
        s2_perp_notional=weights["S2"] * equity,
        total_delta_x=sum(weights.values()),
        s_cap=cap,
        allow_new_entries=allow_new,
        kill_triggered=kill,
        reasons=reasons,
        quantities=quantities,
    )
