#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mainline signal-to-execution planner for the dashboard operating package."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dashboard.decision_layer import build_decision
from dashboard.okx_runtime_defaults import (
    ASSUMED_NORMAL_FUNDING_BPS_PER_8H,
    DEFAULT_CLOSE_ORDER_TYPE,
    DEFAULT_ENTRY_ORDER_TYPE,
    DEFAULT_ENTRY_POST_ONLY,
    DEFAULT_ENTRY_REFERENCE,
    DEFAULT_MARGIN_MODE,
    DEFAULT_SMOKE_SYMBOL,
    MAKER_FEE_BPS,
    TAKER_FEE_BPS,
)
from dashboard.output_layer import write_all
from dashboard.runtime_support import (
    TelegramNotifier,
    build_okx_exchange,
    env_bool,
    env_float,
    load_okx_runtime_config,
    require_okx_credentials,
)
from dashboard.signal_layer import build_signal_snapshot
from v85_state_recovery import JSONStateStore


DEFAULT_ENV = ROOT / "live_okx_smoke.env"
DEFAULT_CONFIG = ROOT / "dashboard_config.json"
DEFAULT_LOG = ROOT / "output" / "live_cycle.log"
DEFAULT_PLAN_PATH = ROOT / "output" / "live_execution_plan.json"
DEFAULT_STATE = REPO_ROOT / "data" / "live_execution_state.json"


@dataclass
class AccountState:
    equity_usdt: float
    free_usdt: float
    current_contracts: float
    current_base_qty: float
    current_notional_usdt: float
    contract_size: float
    mark_price: float
    bid: float
    ask: float
    pos_mode: str
    acct_lv: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one adopted-mainline live planning cycle.")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--plan-file", type=Path, default=DEFAULT_PLAN_PATH)
    parser.add_argument("--state-file", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--cache-only", action="store_true", help="Use cached dashboard data only.")
    parser.add_argument("--execute", action="store_true", help="Actually place the rebalance order.")
    parser.add_argument("--push", action="store_true", help="Send Telegram summary.")
    return parser.parse_args()


def setup_logger(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("mainline_live_cycle")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)
    return logger


def load_dashboard_config(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def signed_contracts(position: Dict[str, Any]) -> float:
    contracts = float(position.get("contracts") or 0.0)
    side = str(position.get("side") or "").lower()
    if side == "short" and contracts > 0:
        return -contracts
    return contracts


def _linear_contract_size(exchange, symbol: str) -> float:
    market = exchange.market(symbol)
    if not bool(market.get("contract")) or not bool(market.get("linear")):
        raise ValueError(f"only linear contracts are supported for live sizing: {symbol}")
    contract_size = float(market.get("contractSize") or 0.0)
    if not math.isfinite(contract_size) or contract_size <= 0.0:
        raise ValueError(f"missing/invalid contractSize for {symbol}: {contract_size}")
    return contract_size


def fetch_account_state(exchange, symbol: str) -> AccountState:
    balance = exchange.fetch_balance()
    account_config = exchange.private_get_account_config()
    config_row = (account_config.get("data") or [{}])[0]
    ticker = exchange.fetch_ticker(symbol)
    positions = exchange.fetch_positions([symbol])
    contract_size = _linear_contract_size(exchange, symbol)
    net_contracts = sum(signed_contracts(row) for row in positions)
    mark_price = float(ticker.get("last") or 0.0)
    bid = float(ticker.get("bid") or mark_price or 0.0)
    ask = float(ticker.get("ask") or mark_price or 0.0)
    info_rows = ((balance.get("info") or {}).get("data") or [{}])
    info_row = info_rows[0] if info_rows else {}
    total_eq = float(info_row.get("totalEq") or 0.0)
    usdt_total = float(((balance.get("total") or {}).get("USDT")) or 0.0)
    free_usdt = float(((balance.get("free") or {}).get("USDT")) or 0.0)
    equity_usdt = total_eq if total_eq > 0 else usdt_total
    current_base_qty = net_contracts * contract_size
    current_notional_usdt = max(current_base_qty, 0.0) * mark_price
    return AccountState(
        equity_usdt=equity_usdt, free_usdt=free_usdt,
        current_contracts=net_contracts, current_base_qty=current_base_qty,
        current_notional_usdt=current_notional_usdt, contract_size=contract_size,
        mark_price=mark_price, bid=bid, ask=ask,
        pos_mode=str(config_row.get("posMode", "")), acct_lv=str(config_row.get("acctLv", "")),
    )


def plan_order(exchange, symbol: str, account: AccountState, decision: Dict[str, Any]) -> Dict[str, Any]:
    market = exchange.market(symbol)
    contract_size = _linear_contract_size(exchange, symbol)
    if abs(contract_size - float(account.contract_size)) > 1e-12:
        raise ValueError(f"contractSize changed between snapshot and plan: {account.contract_size} -> {contract_size}")
    price_for_convert = account.bid if account.bid > 0 else account.mark_price
    target_notional = float(decision["targets"]["total_target_notional"])
    raw_target_contracts = target_notional / (price_for_convert * contract_size) if price_for_convert > 0 else 0.0
    target_contracts = float(exchange.amount_to_precision(symbol, max(raw_target_contracts, 0.0))) if raw_target_contracts > 0 else 0.0
    current_contracts = max(float(account.current_contracts), 0.0)
    delta_contracts = target_contracts - current_contracts
    action = str(decision["action"])
    planned = {
        "action": action, "contract_size": contract_size,
        "target_contracts": target_contracts, "current_contracts": current_contracts,
        "delta_contracts": 0.0, "delta_notional_usdt": 0.0, "delta_amount": 0.0,
        "order_type": None, "side": None, "price": None, "params": {},
        "execute_ready": False, "blocked_reason": None,
    }
    if action == "HOLD":
        planned["note"] = "within_tolerance"
        return planned
    rounded_delta = abs(float(exchange.amount_to_precision(symbol, abs(delta_contracts)))) if abs(delta_contracts) > 0 else 0.0
    min_amount = float(market.get("limits", {}).get("amount", {}).get("min") or 0.0)
    planned["delta_contracts"] = rounded_delta
    planned["delta_amount"] = rounded_delta
    planned["delta_notional_usdt"] = rounded_delta * contract_size * price_for_convert
    if rounded_delta <= 0.0:
        planned["blocked_reason"] = "delta_rounded_to_zero"; return planned
    if min_amount > 0 and rounded_delta < min_amount:
        planned["blocked_reason"] = f"below_min_amount:{rounded_delta}<{min_amount}"; return planned
    if action == "BUY" and delta_contracts <= 0.0:
        planned["blocked_reason"] = "buy_action_without_positive_contract_delta"; return planned
    if action != "BUY" and delta_contracts >= 0.0:
        planned["blocked_reason"] = "reduce_action_without_negative_contract_delta"; return planned
    if action == "BUY":
        planned["side"] = "buy"; planned["order_type"] = DEFAULT_ENTRY_ORDER_TYPE
        planned["price"] = float(exchange.price_to_precision(symbol, account.bid if account.bid > 0 else account.mark_price))
        planned["params"] = {"tdMode": DEFAULT_MARGIN_MODE}
        if DEFAULT_ENTRY_POST_ONLY and planned["order_type"] == "limit": planned["params"]["ordType"] = "post_only"
    else:
        planned["side"] = "sell"; planned["order_type"] = DEFAULT_CLOSE_ORDER_TYPE; planned["price"] = None
        planned["params"] = {"tdMode": DEFAULT_MARGIN_MODE, "reduceOnly": True}
    planned["execute_ready"] = True
    return planned


def apply_guardrails(snapshot: Dict[str, Any], decision: Dict[str, Any], account: AccountState, order_plan: Dict[str, Any]) -> list[str]:
    if decision['action'] == 'HOLD':
        return []
    reasons = []
    if not all(math.isfinite(float(x)) for x in (account.equity_usdt, account.mark_price, account.current_contracts)):
        return ['invalid_account_numbers']
    if account.pos_mode != 'net_mode': reasons.append('unsupported_position_mode')
    if account.current_contracts < 0: reasons.append('short_position_not_supported')
    if account.equity_usdt <= 0 or account.mark_price <= 0: reasons.append('nonpositive_equity_or_price')
    if decision['action'] == 'BUY':
        if snapshot['data_freshness']['is_stale']: reasons.append('stale_data')
        cap = env_float('LIVE_MAX_TOTAL_EXPOSURE', 3.0)
        actual_after = (account.current_base_qty + float(order_plan.get('delta_contracts',0))*account.contract_size)*account.mark_price
        if actual_after > float(cap)*account.equity_usdt + 1e-8: reasons.append('actual_planned_exposure_above_cap')
        size = env_float('LIVE_MAX_SINGLE_ORDER_USDT',350.0)
        if float(order_plan.get('delta_notional_usdt') or 0)>float(size)+1e-8: reasons.append('single_entry_order_above_guardrail')
        if snapshot['governance_alert_level'] in {'Escalate','Incident'}: reasons.append('governance_block')
    if order_plan.get('blocked_reason'): reasons.append(order_plan['blocked_reason'])
    return reasons


def execute_order(exchange, symbol: str, order_plan: Dict[str, Any]) -> Dict[str, Any]:
    order = exchange.create_order(
        symbol=symbol,
        type=str(order_plan["order_type"]),
        side=str(order_plan["side"]),
        amount=float(order_plan["delta_amount"]),
        price=order_plan["price"],
        params=dict(order_plan["params"]),
    )
    return {
        "id": order.get("id"),
        "status": order.get("status"),
        "filled": order.get("filled"),
        "price": order.get("price"),
        "side": order.get("side"),
        "type": order.get("type"),
        "raw": order,
    }


def render_notification_body(payload: Dict[str, Any]) -> str:
    decision = payload["decision"]
    order_plan = payload["order_plan"]
    guardrails = payload["guardrails"]
    return "\n".join(
        [
            f"state={payload['snapshot']['state']}",
            f"portfolio={payload['snapshot']['portfolio_state']}",
            f"equity_usdt={payload['account']['equity_usdt']:.4f}",
            f"current_notional={payload['account']['current_notional_usdt']:.4f}",
            f"target_notional={decision['targets']['total_target_notional']:.4f}",
            f"delta_usdt={decision['delta_usdt']:.4f}",
            f"action={decision['action']}",
            f"order_type={order_plan['order_type']}",
            f"side={order_plan['side']}",
            f"delta_amount={order_plan['delta_amount']}",
            f"guardrails={','.join(guardrails) if guardrails else 'ok'}",
        ]
    )


def main() -> int:
    if '--paper' in sys.argv:
        from runtime_v2.runner import main as paper_main
        return paper_main(sys.argv[1:])
    raise RuntimeError('Legacy private-API entrypoint is retired. Use --paper --state-root PATH. Private exchange integration requires a separately audited adapter.')
    args = parse_args()
    logger = setup_logger(args.log_file)
    state_store = JSONStateStore(args.state_file)
    args.plan_file.parent.mkdir(parents=True, exist_ok=True)

    cfg = load_okx_runtime_config(
        env_file=args.env_file,
        default_symbol=DEFAULT_SMOKE_SYMBOL,
        default_type="swap",
        default_trade_mode=DEFAULT_MARGIN_MODE,
    )
    require_okx_credentials(cfg)
    notifier = TelegramNotifier(cfg.telegram_bot_token, cfg.telegram_chat_id, logger)
    exchange = build_okx_exchange(cfg)

    account = fetch_account_state(exchange, cfg.symbol)
    dashboard_config = load_dashboard_config(args.config)
    # account_equity_usdt is the configured strategy capital base for 1.0x.
    # Keep it fixed; live marked equity is risk context, not the next sizing base.
    dashboard_config["current_notional_usdt"] = account.current_notional_usdt

    snapshot = build_signal_snapshot(use_cache_only=args.cache_only)
    decision = build_decision(snapshot, dashboard_config)
    files = write_all(snapshot, decision)
    order_plan = plan_order(exchange, cfg.symbol, account, decision)
    guardrails = apply_guardrails(snapshot, decision, account, order_plan)

    payload: Dict[str, Any] = {
        "timestamp": snapshot["timestamp"],
        "symbol": cfg.symbol,
        "account": asdict(account),
        "snapshot": {
            "state": snapshot["state"],
            "portfolio_state": snapshot["portfolio_state"],
            "core_riskoff_state": snapshot["core_riskoff_state"],
            "governance_alert_level": snapshot["governance_alert_level"],
            "total_exposure": snapshot["total_exposure"],
            "data_freshness": snapshot["data_freshness"],
        },
        "decision": decision,
        "order_plan": order_plan,
        "guardrails": guardrails,
        "execution_defaults": {
            "entry_reference": DEFAULT_ENTRY_REFERENCE,
            "entry_order_type": DEFAULT_ENTRY_ORDER_TYPE,
            "entry_post_only": DEFAULT_ENTRY_POST_ONLY,
            "close_order_type": DEFAULT_CLOSE_ORDER_TYPE,
            "maker_fee_bps": MAKER_FEE_BPS,
            "taker_fee_bps": TAKER_FEE_BPS,
            "assumed_normal_funding_bps_per_8h": ASSUMED_NORMAL_FUNDING_BPS_PER_8H,
        },
        "files": {key: str(value) for key, value in files.items()},
        "executed_order": None,
    }

    state_store.append_event("live_cycle_plan", json.loads(json.dumps(payload, ensure_ascii=False, default=str)))
    args.plan_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    logger.info(
        "planned live cycle: state=%s action=%s delta=%.2f guardrails=%s",
        snapshot["state"],
        decision["action"],
        float(decision["delta_usdt"]),
        ",".join(guardrails) if guardrails else "ok",
    )

    if args.execute:
        live_enabled = env_bool("LIVE_TRADING_ENABLED", False)
        if not live_enabled:
            raise RuntimeError("LIVE_TRADING_ENABLED is not enabled in the env file")
        if guardrails:
            raise RuntimeError(f"execution blocked by guardrails: {', '.join(guardrails)}")
        if order_plan["execute_ready"]:
            executed = execute_order(exchange, cfg.symbol, order_plan)
            payload["executed_order"] = executed
            args.plan_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            state_store.append_event("live_cycle_order", json.loads(json.dumps(executed, ensure_ascii=False, default=str)))
            logger.info("order executed id=%s status=%s", executed["id"], executed["status"])

    if args.push:
        notifier.send_message("Mainline Live Cycle", render_notification_body(payload))

    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
