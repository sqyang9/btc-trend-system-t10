"""Portable offline reproduction using the original T10 modules."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
MARKET = 'btc_usdt_swap_5m.csv'


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def verify_sources():
    from okx_launch_l1.provenance import verify
    return verify(ROOT)


def prohibit_network(*args, **kwargs):
    raise RuntimeError('Network disabled in replay and regression tests')


def synthetic_candles():
    import numpy as np
    import pandas as pd

    index = pd.date_range('2023-01-01T06:05:00', periods=365 * 288, freq='5min', tz='UTC')
    i = np.arange(len(index), dtype=float)
    close = np.round(32000 + 0.11*i + 2100*np.sin(i/3100) + 460*np.sin(i/177), 4)
    start = np.r_[close[0], close[:-1]]
    spread = 16 + 11*(1 + np.cos(i/27))
    return pd.DataFrame({
        'timestamp': index, 'open': start, 'high': np.maximum(start, close) + spread,
        'low': np.minimum(start, close) - spread, 'close': close,
        'volume': 100 + (i % 157)
    })


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n')


def simulate_risk(out):
    """Exercise the unchanged live risk engine against an in-process exchange double."""
    from okx_launch_l1 import engine
    from okx_launch_l1.broker import Broker
    from okx_launch_l1.common import Instrument
    from okx_launch_l1.store import Store
    from okx_launch_l1.test_faults import FakeAPI, SPEC

    api = FakeAPI()
    state = out / 'mock'
    cfg = {'environment': 'demo', 'state_dir': str(state), 'capital_usdt': 10000.0}
    store = Store(state / 'local.sqlite', 'demo')
    try:
        worker = engine.Engine(store, Broker(api, Instrument(SPEC)), cfg)
        with store.db:
            store.set('entry_enabled', True)
        for leg in engine.LEGS:
            worker.submit(leg, 'buy', .001, 'simulation', len(api.posts),
                          {'entry_atr': 1000., 'initial_stop': 70000.}, 70000.)
        api.equity = 10000.
        engine.guard(store, api_account(api), api.mark)
        api.equity = 7400.
        risk = engine.guard(store, api_account(api), api.mark)
        if risk['killed'] or set(risk['warnings']) != {'daily_loss_3pct', 'drawdown_25pct'}:
            raise RuntimeError('Unexpected warning behavior')
        api.equity = api.qty * api.mark / 3.01
        reduction = worker.trim_exposure(api.mark)
        worker.p.assert_covered()
        if reduction[0]['leg'] != 'S2' or reduction[-1]['exposure_after'] > 3:
            raise RuntimeError('Unexpected 3x trim behavior')
        api.equity = api.qty * api.mark / 3.11
        emergency = engine.guard(store, api_account(api), api.mark)
        if not emergency['killed']:
            raise RuntimeError('Missing emergency halt')
        save_json(out / 'risk.json', {
            'account': 'synthetic', 'warnings_case': risk,
            'trim_case': reduction, 'emergency_case': emergency
        })
    finally:
        store.close()


def api_account(adapter):
    return {'equity': adapter.equity, 'base_qty': adapter.qty}


def read_funding(path, hours, start, end):
    """Explicit fixed UTC calendar only. Never fabricate absent settlements."""
    import pandas as pd
    import numpy as np
    if hours not in (1, 2, 4, 8):
        raise ValueError("supply a fixed UTC funding interval")
    raw = pd.read_csv(path, usecols=["timestamp", "rate", "mark"])
    if raw.empty or any(pd.Timestamp(x).tzinfo is None for x in raw.timestamp):
        raise ValueError("timezone-aware funding timestamps required")
    raw.timestamp = pd.to_datetime(raw.timestamp, utc=True)
    for name in ["rate","mark"]:
        raw[name] = pd.to_numeric(raw[name], errors="raise")
    if not np.isfinite(raw[["rate","mark"]]).all().all() or (raw.mark <= 0).any():
        raise ValueError("invalid rate or settlement mark")
    freq = f"{hours}h"
    expected = pd.date_range(start.ceil(freq),end.floor(freq),freq=freq)
    if expected.empty or not pd.DatetimeIndex(raw.timestamp).equals(expected):
        raise ValueError("funding calendar missing, duplicate, unordered or outside replay")
    return raw


def replay(args):
    import pandas as pd
    from okx_launch_l1.signals import load, produce
    from runtime_v2.data_quality import inspect_bars
    from runtime_e3_replay.execution import gap_aware_execution
    from runtime_enhanced import ledger, strategy
    from live_operating_layer.v132_live_operating_layer import ADOPTED_POSTURE

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    if args.csv:
        csv = args.csv.resolve()
        input_kind = 'provided_csv'
    else:
        csv = out / MARKET
        synthetic_candles().to_csv(csv, index=False)
        input_kind = 'synthetic'
    source = verify_sources()
    with tempfile.TemporaryDirectory(prefix='btc-candles-') as folder:
        folder = Path(folder)
        input_path = folder / MARKET
        shutil.copyfile(csv, input_path)
        digest = sha(input_path)
        if args.expect_sha256 and digest != args.expect_sha256:
            raise RuntimeError('CSV digest mismatch')
        data = pd.read_csv(input_path, usecols=['timestamp'])
        as_of = pd.Timestamp(args.as_of) if args.as_of else pd.Timestamp(data.iloc[-1, 0]) + pd.Timedelta('5min')
        if as_of.tzinfo is None:
            raise ValueError('Use an ISO-8601 timestamp with timezone')
        as_of = as_of.tz_convert('UTC')
        bars5, bars4, _, _ = load(folder, now=as_of)
        span = (as_of - bars5.timestamp.iloc[0]).days + 2
        quality = inspect_bars(bars5, 5, now=as_of, window_days=span, minimum_days=180)
        if not quality['valid']:
            raise RuntimeError(f'Market data validation failed: {quality}')
        first_complete = bars4.timestamp.iloc[0]
        if first_complete - pd.Timedelta('5min') not in pd.DatetimeIndex(bars5.timestamp):
            raise ValueError('CSV must include a 5-minute bar before its first complete 4h bar')
        signal = produce(folder, out, now=as_of, force=True)
        with gap_aware_execution():
            model = strategy.build_bundle(bars5, bars4, ADOPTED_POSTURE)
        if args.funding_csv:
            timeline = pd.DatetimeIndex(model['index'])
            model['funding_events'] = read_funding(args.funding_csv, args.funding_hours, timeline[0],timeline[-1]+pd.Timedelta(hours=4))
        elif args.funding_hours:
            raise ValueError('missing funding CSV')
        result = ledger.replay(model, ADOPTED_POSTURE, risk_policy=False)
        if args.funding_csv:
            if len(result['funding_events']) != len(model['funding_events']):
                raise RuntimeError('unused settlement events')
            pd.DataFrame(result['funding_events']).to_csv(out/'funding_events.csv',index=False)
    result['frame'].to_csv(out / 'equity_4h.csv')
    result['fills'].to_csv(out / 'model_fills.csv', index=False)
    trace = pd.DataFrame({
        'Core': model['core_target_4h'], 'S1_phase_multiplier': model['enhanced_phase_s1_multiplier'],
        'S1_atr': model['atr_scale_s1'], 'S2_atr': model['atr_scale_s2']
    })
    trace.to_csv(out / 'targets_4h.csv', index_label='bar_open_utc')
    simulate_risk(out)
    equity = result['frame'].equity
    summary = {
        'input_kind': input_kind, 'market_sha256': digest, 'revision': source['revision'],
        'as_of_utc': str(as_of), 'quality': quality, 'bars_5m': len(bars5), 'bars_4h': len(bars4),
        'last_signal_close': signal['signal_at'], 'core_target': signal['core_target'],
        'fills': len(result['fills']), 'initial_equity': result['initial_equity'],
        'final_model_equity': float(equity.iloc[-1]),
        'model_max_drawdown_pct': float((equity / equity.cummax() - 1).min() * 100),
        'funding_status': result['funding_status'], 'margin_status': result['margin_status']
    }
    if args.funding_csv:
        summary.update(funding_sha256=sha(args.funding_csv),funding_hours=args.funding_hours,
                       funding_count=len(result['funding_events']),funding_cost=sum(x['cost'] for x in result['funding_events']))
    save_json(out / 'summary.json', summary)
    reference = json.loads((ROOT/'local_manifest.json').read_text())['golden']
    case = reference.get(digest)
    if case and not args.funding_csv and summary['as_of_utc']==case['as_of_utc']:
        for key in ('fills','bars_4h','bars_5m','core_target','initial_equity','funding_status'):
            if summary[key] != case[key]:
                raise RuntimeError(f'Golden output mismatch: {key}')
        for key in ('final_model_equity','model_max_drawdown_pct'):
            if abs(summary[key]-case[key]) > 1e-6:
                raise RuntimeError(f'Golden numeric mismatch: {key}')
    elif args.demo and not args.funding_csv and not args.as_of:
        raise RuntimeError('Unexpected synthetic history digest')
    save_json(out/'verification.json',dict(candidate=source['contract_sha256'],risk_policy=False,
              golden_checked=bool(case and not args.funding_csv and summary['as_of_utc']==case['as_of_utc'])))
    print(json.dumps(summary, indent=2))


def test():
    suite = unittest.defaultTestLoader.loadTestsFromNames(
        [f'okx_launch_l1.{p.stem}' for p in sorted((ROOT / 'okx_launch_l1').glob('test_*.py'))]
        + ['runtime_e3_replay.test_execution']
    )
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)


def refresh(args):
    from okx_launch_l1.api import Client
    from okx_launch_l1.data import refresh as update

    folder = args.data_dir.resolve()
    if not (folder / MARKET).is_file():
        raise FileNotFoundError(f'Expected a user-provided OKX CSV at {folder / MARKET}')
    print(json.dumps(update(Client(base=args.host), folder, folder), default=str, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('replay')
    inputs = run.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--demo', action='store_true')
    inputs.add_argument('--csv', type=Path)
    run.add_argument('--funding-csv', type=Path)
    run.add_argument('--funding-hours', type=int, choices=[1,2,4,8])
    run.add_argument('--as-of')
    run.add_argument('--expect-sha256')
    run.add_argument('--out', required=True, type=Path)
    commands.add_parser('test')
    data = commands.add_parser('refresh')
    data.add_argument('--data-dir', required=True, type=Path)
    data.add_argument('--host', choices=['https://www.okx.com', 'https://us.okx.com', 'https://eea.okx.com'], default='https://www.okx.com')
    args = parser.parse_args()
    os.environ.setdefault('MPLBACKEND', 'Agg')
    verify_sources()
    if args.command == 'refresh':
        refresh(args)
        return
    with patch.object(socket.socket, 'connect', prohibit_network), patch.object(socket, 'create_connection', prohibit_network):
        if args.command == 'test':
            test()
        else:
            replay(args)


if __name__ == '__main__':
    main()
