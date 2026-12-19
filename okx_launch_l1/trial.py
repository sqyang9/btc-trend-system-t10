"""Explicit 1000-USDT direct-live trial authorization; no order submission here.
DEMO receipts are neither read nor fabricated. Original strategy/risk remains frozen.
"""
from pathlib import Path
import fcntl,json,hashlib
from .common import utc,iso,atomic,canonical,finite
from .broker import preflight,MIN_EQUITY_USDT
from .engine import Engine,signal_fresh
from .store import Store
from .signals import parameters
MODE='USER_DIRECT_LIVE_TRIAL_INITIAL_1000'
WAIVED=('demo_three_leg_execution','demo_native_stop_child_fill','demo_24h_soak')
def validate_scope(cfg):
 if cfg['environment']!='live' or finite(cfg['capital_usdt'],True)!=1000. or cfg['exclusive_account'] is not True:
  raise PermissionError('direct live trial requires explicit LIVE exclusive account with configured initial capital exactly1000USDT')
def validate_preflight(report):
 if report.get('origin')!='actual_exchange' or report.get('environment')!='live' or report.get('read_only') is not True or report.get('ready_for_first_onboarding') is not True:
  raise PermissionError('actual read-only LIVE flat-account preflight required; mock or DEMO cannot authorize live trial')
 a=report['account'];eq=finite(a['equity'],True)
 # T5: 下限与 broker.preflight 共用同一常量（契约顶层 min_equity_usdt），不再各自硬编码 995。
 if eq<MIN_EQUITY_USDT:raise PermissionError('actual starting equity must be at least%.0fUSDT (min_equity_usdt)'%MIN_EQUITY_USDT)
 if eq>=2000.:raise PermissionError('account equity far exceeds the authorized1000USDT trial; refusing to adopt a much larger account')
 _spec=report.get('instrument') or {}
 _least=float(_spec.get('ctVal') or 0.01)*float(_spec.get('lotSz') or 0.01)
 if abs(finite(a['base_qty']))>_least+1e-12 or report['pending_normal_count'] or report['pending_algo_count']:
  raise PermissionError('direct trial cannot adopt existing positions or orders')
def validate_signal(state):
 sig=json.loads((state/'signal.json').read_text())
 if not signal_fresh(sig):raise RuntimeError('current complete4h signal and confirmed5m market data required before arm; run data-signal')
 if sig.get('parameter_sha256')!=hashlib.sha256(canonical(parameters()).encode()).hexdigest():raise RuntimeError('frozen strategy parameter fingerprint mismatch')
 return sig
def validate_authorization(cfg,auth,store):
 validate_scope(cfg)
 if auth.get('activation_mode')!=MODE or auth.get('initial_capital_limit_usdt')!=1000. or auth.get('acceptance_waivers')!={k:'SKIPPED_BY_USER_NOT_VERIFIED' for k in WAIVED}:
  raise PermissionError('explicit initial1000 direct-live authorization and unverified DEMO record required')
 recorded=store.meta('trial_authorization')
 if recorded!=auth:raise PermissionError('live authorization differs from durable trial cohort record')
def arm_trial(client,cfg,source):
 validate_scope(cfg);state=Path(cfg['state_dir'])
 with (state/'worker.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (state/'pause.json').exists() or (state/'authorization.json').exists():raise PermissionError('paused or already authorized cohort cannot re-arm')
  s=Store(state/'live.sqlite','live')
  try:
   if s.meta('armed_once') or s.meta('kill_reasons',[]) or s.quantity()>1e-10 or s.pending() or s.active_algos():
    raise PermissionError('existing/killed cohort cannot re-arm; preserve its state and explicitly reconcile first')
   # Lock covers preflight and authorization; client remains GET-only until worker.
   client.allow_mutation=False
   b,report=preflight(client,cfg)
   validate_preflight(report);sig=validate_signal(state)
   Engine(s,b,cfg)
   receipt={'at':iso(),'activation_mode':MODE,'environment':'live','account_binding':report['account_binding'],'source_contract_sha256':source['contract_sha256'],'capital_usdt':1000.,'initial_capital_limit_usdt':1000.,'actual_start_equity_usdt':report['account']['equity'],'private_execution_authorized':True,'cohort':s.meta('cohort'),'acceptance_waivers':{k:'SKIPPED_BY_USER_NOT_VERIFIED' for k in WAIVED},'preflight_read_only':True,'signal_at':sig['signal_at'],'note':'user2026-10-07 explicit direct1000 live trial; source hashes/local tests are not actual execution acceptance; strategy sizing continues on current actual equity'}
   with s.db:
    s.set('entry_enabled',True);s.set('armed_once',True);s.set('account_binding',report['account_binding']);s.set('peak_equity',report['account']['equity']);s.set('day',utc().date().isoformat());s.set('day_equity',report['account']['equity']);s.set('taker_cost_rate',max(0.,-report['taker_rate_signed']));s.set('trial_authorization',receipt);s.event('operator_direct_live_trial_arm',receipt)
   atomic(state/'preflight.json',{**report,'source':source});atomic(state/'authorization.json',receipt)
   return receipt
  finally:s.close()
