#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared runtime helpers for dashboard OKX operations."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests


LOGIN_KEYCHAIN = Path.home() / "Library" / "Keychains" / "login.keychain-db"
DEFAULT_SERVICES = {
    "OKX_API_KEY": "trend_system.dashboard.okx_api_key",
    "OKX_API_SECRET": "trend_system.dashboard.okx_api_secret",
    "OKX_API_PASSWORD": "trend_system.dashboard.okx_api_password",
    "TELEGRAM_BOT_TOKEN": "trend_system.dashboard.telegram_bot_token",
    "TELEGRAM_CHAT_ID": "trend_system.dashboard.telegram_chat_id",
}
LEGACY_SERVICES = {
    "OKX_API_KEY": "trend_system.live_smoke.okx_api_key",
    "OKX_API_SECRET": "trend_system.live_smoke.okx_api_secret",
    "OKX_API_PASSWORD": "trend_system.live_smoke.okx_api_password",
    "TELEGRAM_BOT_TOKEN": "trend_system.live_smoke.telegram_bot_token",
    "TELEGRAM_CHAT_ID": "trend_system.live_smoke.telegram_chat_id",
}


@dataclass
class OkxRuntimeConfig:
    api_key: str
    api_secret: str
    api_password: str
    demo_trading: bool
    default_type: str
    symbol: str
    trade_mode: str
    telegram_bot_token: str
    telegram_chat_id: str


class TelegramNotifier:
    def __init__(self, token: str, chat_id: str, logger):
        self.token = token.strip()
        self.chat_id = chat_id.strip()
        self.logger = logger

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.chat_id)

    def send_message(self, title: str, body: str) -> bool:
        if not self.enabled:
            return False
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        payload = {"chat_id": self.chat_id, "text": f"{title}\n\n{body}"}
        try:
            resp = requests.post(url, json=payload, timeout=15)
            if not resp.ok and self.logger is not None:
                self.logger.error("telegram send failed: status=%s body=%s", resp.status_code, resp.text[:400])
            return bool(resp.ok)
        except Exception:
            if self.logger is not None:
                self.logger.exception("telegram send exception")
            return False


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        row = line.strip()
        if not row or row.startswith("#") or "=" not in row:
            continue
        key, value = row.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def env_float(name: str, default: Optional[float] = None) -> Optional[float]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    return float(raw)


def keychain_get(service: str, account: str = "default") -> str:
    try:
        result = subprocess.run(
            [
                "/usr/bin/security",
                "find-generic-password",
                "-w",
                "-s",
                service,
                "-a",
                account,
                str(LOGIN_KEYCHAIN),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        raise RuntimeError(f"keychain read failed for service={service}: {stderr or exc}") from exc
    return result.stdout.strip()


def resolve_secret(env_name: str, service_env_name: str) -> str:
    direct = os.getenv(env_name, "").strip()
    if direct:
        return direct

    account = os.getenv("KEYCHAIN_ACCOUNT", "default").strip() or "default"
    candidates = []
    configured = os.getenv(service_env_name, "").strip()
    if configured:
        candidates.append(configured)
    default_service = DEFAULT_SERVICES.get(env_name)
    legacy_service = LEGACY_SERVICES.get(env_name)
    if default_service and default_service not in candidates:
        candidates.append(default_service)
    if legacy_service and legacy_service not in candidates:
        candidates.append(legacy_service)

    last_error: Optional[Exception] = None
    for service in candidates:
        try:
            return keychain_get(service, account=account)
        except Exception as exc:
            last_error = exc

    if last_error is not None:
        raise last_error
    return ""


def load_okx_runtime_config(env_file: Path, default_symbol: str, default_type: str, default_trade_mode: str) -> OkxRuntimeConfig:
    load_env_file(env_file)
    return OkxRuntimeConfig(
        api_key=resolve_secret("OKX_API_KEY", "OKX_API_KEY_SERVICE"),
        api_secret=resolve_secret("OKX_API_SECRET", "OKX_API_SECRET_SERVICE"),
        api_password=resolve_secret("OKX_API_PASSWORD", "OKX_API_PASSWORD_SERVICE"),
        demo_trading=env_bool("OKX_DEMO_TRADING", False),
        default_type=os.getenv("OKX_DEFAULT_TYPE", default_type).strip() or default_type,
        symbol=os.getenv("LIVE_SYMBOL", os.getenv("SMOKE_SYMBOL", default_symbol)).strip() or default_symbol,
        trade_mode=os.getenv("LIVE_TRADE_MODE", os.getenv("SMOKE_TRADE_MODE", default_trade_mode)).strip() or default_trade_mode,
        telegram_bot_token=resolve_secret("TELEGRAM_BOT_TOKEN", "TELEGRAM_BOT_TOKEN_SERVICE"),
        telegram_chat_id=resolve_secret("TELEGRAM_CHAT_ID", "TELEGRAM_CHAT_ID_SERVICE"),
    )


def require_okx_credentials(cfg: OkxRuntimeConfig) -> None:
    missing = [
        name
        for name, value in {
            "OKX_API_KEY": cfg.api_key,
            "OKX_API_SECRET": cfg.api_secret,
            "OKX_API_PASSWORD": cfg.api_password,
        }.items()
        if not value
    ]
    if missing:
        raise RuntimeError(f"missing required credentials: {', '.join(missing)}")


def build_okx_exchange(cfg: OkxRuntimeConfig):
    import ccxt

    exchange = ccxt.okx(
        {
            "apiKey": cfg.api_key,
            "secret": cfg.api_secret,
            "password": cfg.api_password,
            "enableRateLimit": True,
            "timeout": 15000,
            "options": {"defaultType": cfg.default_type},
        }
    )
    if cfg.demo_trading:
        exchange.set_sandbox_mode(True)
        existing_headers = dict(getattr(exchange, "headers", {}) or {})
        existing_headers["x-simulated-trading"] = "1"
        exchange.headers = existing_headers
    exchange.load_markets()
    return exchange
