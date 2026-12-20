"""Cloud control. Default commands read-only; real execution explicitly armed locally."""
from pathlib import Path
import argparse,json,os,time,fcntl,datetime,sqlite3,socket,sys
from .common import config,atomic,iso,utc,ROOT,sha
from .api import Client,Credentials
from .broker import preflight
from .store import Store
from .engine import Engine
from .provenance import verify
def notify(message):
 dest=os.getenv('NOTIFY_SOCKET')
 if dest:
  if dest.startswith('@'):dest='\0'+dest[1:]
  with socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as s:s.connect(dest);s.send(message.encode())
def control(state,resume=False):
 with (state/'control.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  pause=state/'pause.json'
  if resume:
   if not pause.is_file():raise PermissionError('no outstanding pause')
   atomic(state/'resume.json',{'at':iso(),'pause_digest':sha(pause)})
  else:atomic(pause,{'at':iso(),'entry_disabled':True})

def apply_control(state,engine,signal,result=None):
 s=engine.s
 with (state/'control.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  pause=state/'pause.json';request=state/'resume.json'
  if not pause.exists():return
  if s.meta('entry_enabled'):
   with s.db:s.set('entry_enabled',False);s.event('operator_pause',{'digest':sha(pause)})
  if result is None or not request.exists():return
  data=json.loads(request.read_text())
  age=(utc()-datetime.datetime.fromisoformat(data['at'])).total_seconds()
  if data.get('pause_digest')!=sha(pause) or not 0<=age<=60:return
  from .engine import signal_fresh
  from .signals import parameters
  from .common import canonical
  import hashlib
  if (not engine.b.api.allow_mutation or not s.meta('armed_once') or s.meta('kill_reasons')
      or result.get('error') or not result.get('account') or result['account'].get('dedicated_review') or s.pending() or not signal_fresh(signal)
      or signal.get('parameter_sha256')!=hashlib.sha256(canonical(parameters()).encode()).hexdigest()
      or result['risk']['exposure_x']>3 or any(isinstance(x,str) and x.startswith('WAIT_') for x in result['actions'])):return
  engine.p.assert_covered()
  with s.db:s.event('operator_resume',data);s.set('entry_enabled',True);s.set('authorization_fault',None)
  pause.replace(state/'last_pause.json')
  request.replace(state/'last_resume.json')

def read_signal(state):
 try:
  signal=json.loads((state/'signal.json').read_text())
  return signal if isinstance(signal,dict) else None
 except (OSError,ValueError):return None

def main(argv=None):
 p=argparse.ArgumentParser(description='Audited strongest enhanced BTC; no automatic live activation')
 p.add_argument('--config',type=Path,required=True);p.add_argument('--credential-file',type=Path);p.add_argument('command',choices=['preflight','data-signal','demo-probe','native-probe','arm','pause','resume','worker','status','health','backup','soak','carry-over']);p.add_argument('--live-trial-1000',action='store_true');p.add_argument('--demo-receipt',type=Path);p.add_argument('--acknowledge',action='store_true');p.add_argument('--carry-over-snapshot',type=Path);p.add_argument('--output',type=Path);a=p.parse_args(argv)
 cfg=config(a.config);source=verify()
 if source.get('execution_allowed') is False and a.command not in ('status','health','soak'):
  p.error('Local review only. Private operations and worker activation are disabled.')
 if a.live_trial_1000 and a.command!='arm':p.error('--live-trial-1000 is only valid for arm')
 if a.command=='arm' and (a.live_trial_1000 or cfg['environment']=='live'):
  from .trial import validate_scope
  if not a.live_trial_1000:p.error('this live release requires explicit --live-trial-1000')
  if not a.acknowledge:p.error('--acknowledge is required for direct live trial')
  validate_scope(cfg)
 state=Path(cfg['state_dir']);state.mkdir(parents=True,exist_ok=True);state.chmod(0o700)
 if a.command=='soak':
  from .soak import measure
  result=measure(state,source['contract_sha256']);print(json.dumps(result,ensure_ascii=False));return 0 if result['passed'] else 1
 if a.command in ('status','health'):
  d=json.loads((state/'status.json').read_text());age=(utc()-datetime.datetime.fromisoformat(d['generated_at_utc'])).total_seconds();ok=d.get('revision')==source['revision'] and d.get('entry_enabled') and not d.get('protection_gap',True) and not d.get('error') and 0<=age<=60 and not d['risk']['killed'] and d['account'] is not None and d.get('data_operational',d['data_fresh']) and not d['pending_orders'];print(json.dumps({'healthy':ok,'age_seconds':age,'environment':d['environment'],'entry_enabled':d['entry_enabled'],'risk':d['risk'],'account':d['account'],'data_fresh':d['data_fresh']},ensure_ascii=False));return 0 if a.command=='status' or ok else 1
 if a.command=='data-signal':
  with (Path(cfg['data_dir'])/'data.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   from .data import refresh
   from .signals import produce
   # No credentials are read for market/strategy generation.
   pub=Client(cfg['environment'],cfg['api_base']);r=refresh(pub,cfg['data_dir'],state);sig=produce(cfg['data_dir'],state);print(json.dumps({'mode':'PUBLIC_ONLY','data':r,'signal_at':sig['signal_at'],'targets':'actual wallet sizing occurs separately'},ensure_ascii=False));return 0
 if a.command=='pause':
  # Pause is a durable control file; worker continues authorized protective reductions.
  control(state);print('New entries paused. Existing native stops and risk monitoring continue.');return 0
 if a.command=='resume':
  if not a.acknowledge:p.error('explicit resume requires --acknowledge')
  control(state,True);print('Resume requested for this pause only. Worker checks required within 60s.');return 0
 if a.command=='backup':
  if a.output is None or a.output.exists():p.error('backup requires a new --output directory')
  with (state/'worker.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);a.output.mkdir(parents=True);src=sqlite3.connect('file:'+str(state/'live.sqlite')+'?mode=ro',uri=True);dst=sqlite3.connect(a.output/'live.sqlite')
   try:src.backup(dst);assert dst.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
   finally:src.close();dst.close()
   atomic(a.output/'backup_manifest.json',{'at':iso(),'source_contract_sha256':source['contract_sha256'],'database_sha256':sha(a.output/'live.sqlite'),'restore_rule':'do not restore older inventory onto live exchange positions; recover current state or reconcile owner fills first; new directory only','credentials_included':False});print(str(a.output));return 0
 if a.command in ('worker','carry-over'):
  from .backup import require_ledger
  require_ledger(state)
 if a.credential_file:
  from .credential_file import load
  load(a.credential_file)
 c=Client(cfg['environment'],cfg['api_base'],Credentials.from_env())
 if a.command=='preflight':
  _,report=preflight(c,cfg);report['source']=source;atomic(state/'preflight.json',report);print(json.dumps({'read_only':True,'passed':True,'environment':cfg['environment'],'actual_USDT_equity':report['account']['equity'],'source':source,'report':str(state/'preflight.json')},ensure_ascii=False));return 0
 if a.command=='carry-over':
  # T7 (AUD-027): replay the position snapshot captured before a risk-kill flatten.
  if not a.acknowledge:p.error('carry-over places LIVE orders to restore the post-kill position snapshot; --acknowledge required')
  if not (state/'authorization.json').exists():raise PermissionError('cohort must be armed before carry-over')
  from .carryover import load_snapshot,apply as apply_carry_over
  snap=load_snapshot(a.carry_over_snapshot or (state/'carry_over.json'))
  with (state/'worker.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   c.allow_mutation=True
   s=Store(state/'live.sqlite',cfg['environment'])
   try:
    from .trial import validate_authorization
    auth=json.loads((state/'authorization.json').read_text())
    if cfg['environment']=='live':validate_authorization(cfg,auth,s)
    if (auth.get('source_contract_sha256')!=source['contract_sha256'] or auth.get('cohort')!=s.meta('cohort')
        or not auth.get('private_execution_authorized') or auth.get('environment')!=cfg['environment']):
     raise PermissionError('invalid carry-over authorization')
    b,report=preflight(c,cfg,require_flat=False,store=s)
    if report['account_binding']!=auth.get('account_binding') or report['account_binding']!=s.meta('account_binding'):
     raise PermissionError('carry-over account mismatch')
    e=Engine(s,b,cfg)
    sig=read_signal(state)
    summary=apply_carry_over(e,snap,float(report['mark']),signal=sig)
    print(json.dumps(summary,ensure_ascii=False));return 0
   finally:s.close()
 if a.command=='native-probe':
  if not a.acknowledge:p.error('native-probe places DEMO orders and waits up to5minutes; server acknowledgement required')
  from .stop_probe import run
  with (state/'worker.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);r=run(c,cfg,source)
  print(json.dumps(r,ensure_ascii=False));return 0
 if a.command=='demo-probe':
  if not a.acknowledge:p.error('demo-probe places real DEMO orders; pass --acknowledge on the server')
  from .acceptance import run
  with (state/'worker.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);r=run(c,cfg,source)
  print(json.dumps(r,ensure_ascii=False));return 0
 if a.command=='arm' and a.live_trial_1000:
  from .trial import arm_trial
  receipt=arm_trial(c,cfg,source)
  print(json.dumps({'armed':True,'environment':'live','mode':receipt['activation_mode'],'initial_capital_usdt':1000.,'demo_acceptance':'SKIPPED_BY_USER_NOT_VERIFIED','orders_sent_by_arm':0,'next':'operator starts the live worker explicitly'},ensure_ascii=False));return 0
 if a.command=='arm':
  if not a.acknowledge:p.error('arming starts actual chosen-environment strategy orders when worker runs; --acknowledge required locally')
  if (state/'pause.json').exists():p.error('paused cohort cannot silently resume; inspect its status and keep control history')
  b,report=preflight(c,cfg);receipt_path=a.demo_receipt or state/'demo_acceptance.json'
  demo=json.loads(receipt_path.read_text())
  if demo.get('origin')!='actual_exchange' or demo.get('environment')!='demo' or not demo.get('passed') or demo.get('source_contract_sha256')!=source['contract_sha256']:raise RuntimeError('actual demo acceptance for this immutable source contract required before arming')
  if not -5<=(utc()-datetime.datetime.fromisoformat(demo['at'])).total_seconds()<=7*86400:raise RuntimeError('demo acceptance older than7days; repeat on cloud')
  if cfg['environment']=='live':
   native=json.loads((receipt_path.parent/'native_fill_acceptance.json').read_text())
   if not native.get('passed') or not native.get('native_stop_fill_observed') or native.get('origin')!='actual_exchange' or native.get('environment')!='demo' or native.get('source_contract_sha256')!=source['contract_sha256'] or not -5<=(utc()-datetime.datetime.fromisoformat(native['at'])).total_seconds()<=7*86400:raise RuntimeError('actual native stop child fill with this source required before live arm')
   soak_path=receipt_path.parent/'soak_report.json';soak=json.loads(soak_path.read_text())
   if not soak.get('passed') or soak.get('origin')!='actual_server_observation' or soak.get('source_contract_sha256')!=source['contract_sha256'] or not -5<=(utc()-datetime.datetime.fromisoformat(soak['at'])).total_seconds()<=600:raise RuntimeError('actual24h healthy demo server soak for this source required before live arm; run demo soak immediately before arming live')
  with (state/'worker.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);s=Store(state/'live.sqlite',cfg['environment'])
   try:
    if s.meta('kill_reasons',[]) or s.meta('armed_once'):raise RuntimeError('existing/killed cohort cannot be re-armed; create a new explicit flat cohort, preserving old state')
    Engine(s,b,cfg)
    with s.db:s.set('entry_enabled',True);s.set('armed_once',True);s.set('account_binding',report['account_binding']);s.set('peak_equity',report['account']['equity']);s.set('day',utc().date().isoformat());s.set('day_equity',report['account']['equity']);s.set('taker_cost_rate',max(0.,-report['taker_rate_signed']));s.event('operator_arm',{'source':source,'environment':cfg['environment'],'demo_receipt_sha256':sha(receipt_path),'actual_equity':report['account']['equity']})
    atomic(state/'authorization.json',{'at':iso(),'environment':cfg['environment'],'account_binding':report['account_binding'],'source_contract_sha256':source['contract_sha256'],'capital_usdt':cfg['capital_usdt'],'private_execution_authorized':True,'cohort':s.meta('cohort'),'demo_receipt_sha256':sha(receipt_path),'note':'explicit cloud operator activation; independent of repository ready_for_review'})
   finally:s.close()
  print('Armed '+cfg['environment']+' cohort; start its worker service explicitly. Persistent kill never resets.');return 0
 if a.command=='worker':
  with (state/'worker.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);s=Store(state/'live.sqlite',cfg['environment'])
   try:
    auth_path=state/'authorization.json';auth=json.loads(auth_path.read_text()) if auth_path.exists() else None
    if auth and cfg['environment']=='live':
     from .trial import validate_authorization
     validate_authorization(cfg,auth,s)
    if auth:
     if auth.get('source_contract_sha256')!=source['contract_sha256'] or auth.get('environment')!=cfg['environment'] or not auth.get('private_execution_authorized') or auth.get('cohort')!=s.meta('cohort') or auth.get('capital_usdt')!=cfg['capital_usdt']:raise RuntimeError('authorization/source/environment/cohort/capital mismatch')
    b,pre=preflight(c,cfg,require_flat=not bool(auth),store=s)
    if auth and pre['account_binding']!=auth['account_binding']:raise RuntimeError('API account changed; never migrate owned inventory to another account')
    c.allow_mutation=bool(auth);engine=Engine(s,b,cfg);notify('READY=1')
    if auth:
     from .backup import start
     start(state,cfg['environment'],source['contract_sha256'])
    while True:
     apply_control(state,engine,None)
     sig=read_signal(state)
     result=engine.cycle(sig);apply_control(state,engine,sig,result);notify('WATCHDOG=1');print(json.dumps({'at':result['generated_at_utc'],'environment':cfg['environment'],'killed':result['risk']['killed'],'data_fresh':result['data_fresh'],'pending':len(result['pending_orders']),'error':result['error']},ensure_ascii=False),flush=True);time.sleep(5)
   finally:s.close()
 return 0
if __name__=='__main__':
 try:raise SystemExit(main())
 except (RuntimeError,ValueError,PermissionError,TimeoutError,FileNotFoundError) as e:print(type(e).__name__+': '+str(e),file=sys.stderr);raise SystemExit(1)
