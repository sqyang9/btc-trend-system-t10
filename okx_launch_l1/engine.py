"""Deterministic real-account execution, serialized virtual legs and persistent risk.
No LLM, price forecast, strategy optimization or automatic kill reset.
"""
from pathlib import Path
import json,datetime,hashlib,time,uuid
from .common import atomic,iso,utc,canonical,LEGS,REVISION,VARIANT,finite
from .protection import Protection,ProtectionPending
from .store import TERMINAL
from .broker import INST,OrderRejected,ReconcileDeferred,TickerDeferred
from .api import ReadUnavailable,AuthorizationFault
RECONCILE_DEFER_LIMIT=24
READ_DEFER_LIMIT=45
# T8 (AUD-028): a ticker timestamp anomaly is retried inside broker.quote(); if it
# still persists it becomes a deferral. Only a long anomaly (90 cycles, ~10 min at
# the 6.6s live cycle) is fatal, mirroring the bounded AUD-023/AUD-024 deferrals.
TICKER_DEFER_KILL_CYCLES=90
# T10 checks every worker cycle. Reference E3 reduction math with fee reserve.
import math
CAP_X=3.0
EXPOSURE_TRIM_TRIGGER_X=CAP_X
EXPOSURE_TRIM_TARGET_X=CAP_X
EXPOSURE_KILL_X=3.10
E3_FEE=0.0006
def reduction(qty, excess, mark, step, fee=E3_FEE):
 if excess<=1e-8 or qty<=0:return 0.
 left=max(0.,qty-excess/(mark*(1.-CAP_X*fee)))
 target=math.floor((left+1e-12)/step)*step
 # For fractional-lot synthetic fixtures, round the required reduction up.
 lots=math.ceil((qty-target-1e-12)/step)
 return round(min(qty,max(0,lots)*step),12)
from runtime_enhanced.budget import allocate
def guard(store,account,mark,at=None):
 at=utc() if at is None else at;eq=finite(account['equity'],True);peak=max(eq,float(store.meta('peak_equity',eq)));day=at.date().isoformat();day_eq=float(store.meta('day_equity',eq)) if store.meta('day')==day else eq
 with store.db:store.set('peak_equity',peak);store.set('day',day);store.set('day_equity',day_eq)
 mark=finite(account.get('mark_px') or mark,True)
 liq=account.get('liq_px')
 distance=(1.-liq/mark)*100 if liq and account['base_qty'] else None
 warnings=[]
 if eq<=.75*peak:warnings.append('drawdown_25pct')
 if eq<=.97*day_eq:warnings.append('daily_loss_3pct')
 if account['base_qty']*mark/eq>EXPOSURE_KILL_X:store.kill('actual_exposure_above_3x')
 return {'risk_price':mark,'risk_price_source':'mark' if account.get('mark_px') else 'ticker_fixture','liquidation_distance_pct':distance,'warnings':warnings,'killed':bool(store.meta('kill_reasons',[])),'reasons':store.meta('kill_reasons',[]),'drawdown_pct':(eq/peak-1)*100,'daily_return_pct':(eq/day_eq-1)*100,'exposure_x':account['base_qty']*mark/eq}
def signal_fresh(signal,now=None):
 now=utc() if now is None else now
 try:
  gen=datetime.datetime.fromisoformat(signal['generated_at_utc']);close=datetime.datetime.fromisoformat(signal['signal_at']);data=datetime.datetime.fromisoformat(signal['data_close_at'])
  floor=now.replace(hour=(now.hour//4)*4,minute=0,second=0,microsecond=0)
  return signal['variant']==VARIANT and signal['revision']==REVISION and signal['quality']['valid'] and 0<=(now-gen).total_seconds()<=600 and 0<=(now-data).total_seconds()<=600 and close==floor
 except (KeyError,ValueError,TypeError):return False
def signal_operational(signal,now=None):
 now=utc() if now is None else now
 if signal_fresh(signal,now):return True
 if not signal:return False
 try:
  floor=now.replace(hour=now.hour//4*4,minute=0,second=0,microsecond=0)
  close=datetime.datetime.fromisoformat(signal['signal_at']);gen=datetime.datetime.fromisoformat(signal['generated_at_utc']);data=datetime.datetime.fromisoformat(signal['data_close_at'])
  return signal['variant']==VARIANT and signal['revision']==REVISION and signal['quality']['valid'] and close==floor-datetime.timedelta(hours=4) and 0<=(now-floor).total_seconds()<=120 and 0<=(now-gen).total_seconds()<=600 and 0<=(now-data).total_seconds()<=600
 except (KeyError,ValueError,TypeError):return False
class Engine:
 def __init__(self,store,broker,cfg):
  self.s=store;self.b=broker;self.cfg=cfg;self.p=Protection(store,broker);self.i=broker.instrument
  self.source={'contract_sha256':'MOCK_NOT_ACCEPTANCE'}
  if broker.origin=='actual_exchange':
   from .provenance import verify
   self.source=verify()
   if not self.source.get('execution_allowed'):raise PermissionError('offline review build')
  if not store.meta('cohort'):
   with store.db:store.set('cohort',uuid.uuid4().hex);store.set('started_at',iso());store.event('cohort_created',{'environment':broker.api.environment,'capital_configuration':cfg['capital_usdt']})
 def owned_pending(self):
  normal,algos=self.b.pending_inventory();known={r['cid'] for r in self.s.db.execute('SELECT cid FROM orders')};ids={r['ord_id'] for r in self.s.db.execute("SELECT ord_id FROM orders WHERE ord_id!=''")};ka={r['cid'] for r in self.s.db.execute('SELECT cid FROM algos')}
  if self.s.meta('kill_reasons',[]):
   normal=[x for x in normal if x.get('instId',INST)==INST]
   algos=[x for x in algos if x.get('instId',INST)==INST]
  if any(x.get('clOrdId') not in known and x.get('ordId') not in ids and x.get('algoClOrdId') not in ka for x in normal) or any(x.get('algoClOrdId') not in ka for x in algos):raise RuntimeError('unowned account orders; no liquidation/adoption of another system')
 def record_bills(self):
  if self.s.meta('last_bills_at') and utc().timestamp()-self.s.meta('last_bills_at')>6*86400:raise RuntimeError('private7day bill window exceeded after downtime; reconcile missing funding/flows explicitly')
  last=self.s.meta('bill_cursor');start=datetime.datetime.fromisoformat(self.s.meta('started_at')).timestamp()*1000;cursor=None;new=[];complete=False
  for _ in range(20):
   params={'limit':'100'}
   if cursor:params['after']=cursor
   page=self.b.api.get('/account/bills',**params)
   for row in page:
    if row['billId']==last or int(row['ts'])<start:complete=True;break
    new.append(row)
   if complete or len(page)<100:complete=True;break
   nxt=page[-1]['billId']
   if nxt==cursor:raise RuntimeError('private bill pagination stalled')
   cursor=nxt
  if not complete:raise RuntimeError('private bills truncated; funding not replaced with zero')
  with self.s.db:
   for row in reversed(new):
    if self.s.db.execute('SELECT id FROM bills WHERE id=?',(row['billId'],)).fetchone():continue
    self.s.db.execute('INSERT INTO bills VALUES(?,?)',(row['billId'],canonical(row)));self.s.event('actual_account_bill',row)
    if row.get('type') not in ('2','8'):self.s.set('account_flow_requires_review',True)
   if new:self.s.set('bill_cursor',new[0]['billId'])
  if self.s.meta('account_flow_requires_review'):self.s.kill('external_account_flow_or_nonstandard_bill_requires_review')
 def aligned_account(self):
  self.b.recover(self.s);self.p.poll();a=self.b.account(reductions=True)
  if a['dedicated_review'] and self.b.api.allow_mutation and not self.paused():
   with self.s.db:self.s.set('entry_enabled',False);self.s.event('dedicated_account_review',{})
   atomic(Path(self.cfg['state_dir'])/'pause.json',{'at':iso(),'reason':'dedicated_account_review'})
  if abs(a['base_qty']-self.s.quantity())>max(1e-9,self.i.base(self.i.step)*.01):raise RuntimeError('exchange and virtual-leg quantities do not reconcile; no automatic foreign flatten')
  return a
 def paused(self):
  return not self.s.meta('entry_enabled',False) or (Path(self.cfg['state_dir'])/'pause.json').exists()
 def submit(self,leg,side,quantity,plan,generation,state=None,stop=None,reason=None):
  if not self.b.api.allow_mutation:raise PermissionError('read-only execution disabled')
  quantity=self.i.base(self.i.contracts(quantity))
  if quantity<=0:return None
  exiting=side=='sell' and bool(self.s.meta('kill_reasons',[]))
  if exiting:
   risk={'killed':True}
   quantity=min(quantity,self.exit_limit(leg))
  else:
   mark=self.b.quote();a=self.aligned_account();risk=guard(self.s,a,mark)
  if side=='buy':
   if risk['killed']:raise RuntimeError('new exposure disabled')
   if self.paused():return None
   if self.b.origin=='actual_exchange':self.b.runtime_check(self.cfg,self.s)
   if self.s.pending():raise RuntimeError('pending order must reconcile before new exposure')
   if (state or {}).get('entry_bar_open'):
    age=(utc()-datetime.datetime.fromisoformat(state['entry_bar_open'])).total_seconds()
    if not 0<=age<=300:return None
   self.p.assert_covered()
   # Reserve current+pending exposure and commission. Actual fills are checked again.
   execution_price=mark
   # Local candidate only: one upper limit for all slices of this allocation.
   ref_key='buy_reference_'+plan+'_'+leg
   reference=self.s.meta(ref_key,min(mark,risk['risk_price']))
   if self.s.meta(ref_key) is None:
    with self.s.db:self.s.set(ref_key,reference)
   limit=self.i.price(reference*1.001)
   if execution_price>float(limit):return None
   mark=max(float(limit),risk['risk_price'])
   fee=max(.001,float(self.s.meta('taker_cost_rate',.001)));allowed=max(0.,(CAP_X*a['equity']-a['base_qty']*mark)/(mark*(1+CAP_X*fee)))
   quantity=min(quantity,self.i.base(self.i.contracts(allowed)),self.i.base(self.i.contracts(350/mark)))
   if quantity<=0:return None
   if quantity*mark>350+1e-8:raise RuntimeError('single increase exceeds350USDT')
   if leg in ('S1','S2') and self.s.position(leg)['qty']>0:
    stop=max(float(stop or 0),self.p.floor(leg,json.loads(self.s.position(leg)['metadata'])))
   if leg in ('S1','S2') and (stop is None or not 0<float(self.i.price(stop))<execution_price):raise RuntimeError('valid original protective stop required before sleeve entry')
  else:
   quantity=min(quantity,self.s.position(leg)['qty']);quantity=self.i.base(self.i.contracts(quantity))
   if quantity<=0:return None
   if self.s.pending() and not exiting:raise RuntimeError('pending order must reconcile before reduction')
   # Keep native reduce-only protection until actual sell fills are accounted.
   # A simultaneous trigger still requires explicit exchange reconciliation.
   if exiting:quantity=min(quantity,self.exit_limit(leg))
   else:self.aligned_account()
   quantity=self.i.base(self.i.contracts(min(quantity,self.s.position(leg)['qty'])))
   if quantity<=0:return None
  identity={'cohort':self.s.meta('cohort'),'revision':REVISION,'plan':plan,'leg':leg,'side':side,'generation':generation};cid='lo'+hashlib.sha256(canonical(identity).encode()).hexdigest()[:28]
  body={'instId':INST,'tdMode':'cross','posSide':'net','side':side,'ordType':'market','sz':self.i.sz(quantity),'clOrdId':cid,'reduceOnly':side=='sell'}
  if side=='buy':body.update(ordType='ioc',px=limit)
  if side=='buy' and leg in ('S1','S2'):
   aid=cid+'p';body['attachAlgoOrds']=[{'attachAlgoClOrdId':aid,'slTriggerPx':self.i.price(stop),'slOrdPx':'-1','slTriggerPxType':'last'}]
   self.s.algo(aid,cid,leg,quantity,float(self.i.price(stop)))
  intent={'reference_price':reference if side=='buy' else (None if exiting else mark),'execution_at':iso(),'plan':plan,'generation':generation,'strategy_state':state or {},'reason':reason or ('allocation' if not risk['killed'] else 'risk_flatten')}
  self.s.reserve(cid,leg,side,quantity,body,intent);self.b.dispatch(self.s,cid)
  for _ in range(3):
   row=self.s.order(cid)
   if row['status'] in TERMINAL:break
   time.sleep(.3);self.b.recover_order(self.s,cid)
  row=self.s.order(cid)
  if row['status'] not in TERMINAL:
   self.b.cancel(self.s,cid);row=self.s.order(cid)
   if row['status'] not in TERMINAL:self.s.kill('order_outcome_unresolved');raise RuntimeError('order still unresolved; do not submit another order')
  self.p.poll()
  if side=='sell' and leg!='Core':self.p.resize(leg)
  if leg in ('S1','S2') and self.s.position(leg)['qty']>0:
   # Partial/canceled market fills may have no automatic attachment.
   for _ in range(3):
    if abs(self.p.covered(leg)-self.s.position(leg)['qty'])<1e-9:break
    time.sleep(.3);self.p.poll()
   if abs(self.p.covered(leg)-self.s.position(leg)['qty'])>1e-9:
    actual_stop=stop or (state or {}).get('initial_stop') or json.loads(self.s.position(leg)['metadata']).get('initial_stop')
    self.p.emergency_cover(leg,float(actual_stop))
   self.p.assert_covered();self.p.remember(leg)
  if not exiting:
   self.aligned_account();self.report(getattr(self,'current_signal',None),['ORDER_PROGRESS'])
  return cid
 def exit_limit(self,leg):
  if self.cfg.get('exclusive_account') is not True and self.b.origin=='actual_exchange':
   raise PermissionError('emergency exit requires dedicated account')
  self.owned_pending()
  self.b.recover(self.s);self.p.poll()
  if self.s.pending():
   self.check_quarantine()
   if any(r['side']=='sell' and r['leg']==leg for r in self.s.pending()):return 0.
  venue=self.b.exit_quantity();ledger=self.s.quantity()
  if abs(venue-ledger)>1e-9:
   with self.s.db:self.s.set('exit_mismatch',dict(venue=venue,ledger=ledger))
  return min(venue,ledger)
 def killed_cycle(self,signal):
  actions=[]
  if self.b.api.allow_mutation:
   try:self.write_carry_over(signal)
   except (OSError,ValueError,TypeError,KeyError,AttributeError):actions.append('SNAPSHOT_FAILED')
   self.flatten()
   if self.s.quantity()<=1e-9 and self.b.exit_quantity()<=1e-9 and not self.s.pending() and not self.s.active_algos():
    actions.append('FLAT_CONFIRMED')
   else:actions.append('EXIT_INCOMPLETE_REVIEW')
  else:actions.append('KILLED_READ_ONLY')
  return self.report(signal,actions)
 def check_quarantine(self):
  # Never declare an invisible order canceled. Keep polling even after escalation.
  if any(r['status']!='REVIEW' for r in self.s.pending()):raise RuntimeError('pending exit unresolved')
  normal,_=self.b.pending_inventory()
  if normal:raise RuntimeError('exchange orders still pending')
 def flatten(self):
  self.owned_pending()
  for row in self.s.pending():self.b.cancel(self.s,row['cid'])
  self.b.recover(self.s);self.p.poll()
  if self.s.pending():self.check_quarantine()
  for leg in ('S1','S2'):
   self.p.resize(leg)
   for row in self.s.active_algos(leg):
    if row['status'] in ('PAUSED','PARTIAL'):self.p.cancel(row)
  for leg in LEGS:
   qty=self.s.position(leg)['qty']
   if qty>1e-12:self.submit(leg,'sell',qty,'kill-'+self.s.meta('cohort'),self.s.db.execute('SELECT count(*) FROM orders').fetchone()[0])
 def trim_exposure(self,mark):
  a=self.aligned_account();eq=finite(a['equity'],True)
  mark=a.get('mark_px') or mark
  exposure=a['base_qty']*mark/eq
  if exposure<=CAP_X:return []
  if exposure>EXPOSURE_KILL_X:raise RuntimeError('emergency guard required')
  actions=[]
  for leg in ('S2','S1','Core'):
   a=self.aligned_account()
   mark=a.get('mark_px') or mark
   excess=a['base_qty']*mark-CAP_X*finite(a['equity'],True)
   if excess<=1e-8:break
   qty=float(self.s.position(leg)['qty'])
   if qty<=1e-12:continue
   fee=max(E3_FEE,float(self.s.meta('taker_cost_rate',E3_FEE)))
   q=reduction(qty,excess,mark,float(self.i.size*self.i.step),fee)
   if q<=0 or not self.i.contracts(q):raise RuntimeError('unresolvable trim quantity')
   generation=self.s.db.execute('SELECT count(*) FROM orders').fetchone()[0]
   cid=self.submit(leg,'sell',q,'cap-trim-'+self.s.meta('cohort'),generation,reason='cap_reduction')
   if cid is None:raise RuntimeError('trim not submitted')
   executed=qty-float(self.s.position(leg)['qty'])
   if abs(executed-q)>1e-10:raise RuntimeError('trim incomplete, reconcile before proceeding')
   actions.append({'leg':leg,'cid':cid,'side':'sell','base_qty':executed,'reason':'cap_reduction'})
  if not actions:return []
  a2=self.aligned_account();eq2=finite(a2['equity'],True);after=a2['base_qty']*(a2.get('mark_px') or mark)/eq2 if eq2>0 else 0.
  if after>EXPOSURE_KILL_X:raise RuntimeError('trim above emergency exposure')
  with self.s.db:
   # The trimmed epoch's targets are already satisfied by the reduction; do not re-add
   # into the same epoch (the backtest also rebalances only on its next bar/event).
   self.s.db.execute('UPDATE plans SET done=1')
   self.s.event('cap_reduction',{'mark':mark,'exposure_before':exposure,'exposure_after':after,'trigger_x':EXPOSURE_TRIM_TRIGGER_X,'target_x':EXPOSURE_TRIM_TARGET_X,'legs':[x['leg'] for x in actions]})
  actions.append({'exposure_after':after})
  return actions
 def write_carry_over(self,signal=None):
  """T7 (AUD-027): persist the position snapshot BEFORE a kill flatten, so an operator can
  later replay it into a new cohort. Written once; never overwritten by later flattens."""
  p=Path(self.cfg['state_dir'])/'carry_over.json'
  if p.exists():return
  sig=signal or getattr(self,'current_signal',None) or {}
  legs=[]
  for leg in LEGS:
   pos=self.s.position(leg);qty=float(pos['qty'])
   if qty<=1e-12:continue
   meta=json.loads(pos['metadata'] or '{}')
   srow=(sig.get('sleeves') or {}).get(leg) if leg in ('S1','S2') else None
   trailing=float(srow['trailing_stop']) if srow and srow.get('trailing_stop') is not None else None
   init=meta.get('initial_stop');stop=None
   if leg in ('S1','S2'):
    cands=[x for x in (init,trailing) if x is not None]
    stop=max(cands+[self.p.floor(leg,meta)]) if cands else None
   legs.append({'leg':leg,'qty':qty,'basis':float(pos['basis']),'entry_price':meta.get('entry_price'),
                'entry_time':meta.get('entry_time'),'entry_atr':meta.get('entry_atr'),
                'initial_stop':init,'entry_bar_open':meta.get('entry_bar_open'),
                'signal_bar_open':meta.get('signal_bar_open'),'stop_policy':meta.get('stop_policy'),
                'origin_cid':meta.get('origin_cid'),'trailing_stop':trailing,'snapshot_stop':stop})
  if not legs:return
  d={'schema':'cohort_carry_over_v1','source':{'cohort':self.s.meta('cohort'),'revision':REVISION,
     'account_binding':self.s.meta('account_binding'),'kill_at':iso(),'kill_reasons':self.s.meta('kill_reasons',[]),'signal_at':sig.get('signal_at'),
     'signal_generated_at_utc':sig.get('generated_at_utc'),'core_target':sig.get('core_target')},
     'legs':legs,
     'note':('Snapshot of the strategy positions in force when a risk kill flattened the cohort. '
             'No strategy sell signal existed for these legs; replay is an operator system repair, '
             'not a discretionary buy/sell decision.')}
  atomic(p,d)
 def stale_guard(self,signal):
  if signal_operational(signal):
   if self.s.meta('stale_since'):
    with self.s.db:self.s.set('stale_since',None)
   return
  now=utc().timestamp()
  started=self.s.meta('stale_since')
  if started is None:
   with self.s.db:self.s.set('stale_since',now)
  elif now-started>=900 and not self.paused():
   with self.s.db:
    self.s.set('entry_enabled',False)
    self.s.event('stale_pause',{'since':started})
   atomic(Path(self.cfg['state_dir'])/'pause.json',{'at':iso(),'reason':'stale_signal'})
 def cycle(self,signal=None):
  actions=[];self.current_signal=signal
  try:
   if self.s.meta('kill_reasons',[]):return self.killed_cycle(signal)
   if self.b.api.allow_mutation and self.b.origin=='actual_exchange':self.b.runtime_check(self.cfg,self.s)
   self.owned_pending();a=self.aligned_account()
   risk=guard(self.s,a,a.get('mark_px') or self.b.quote())
   if risk['killed']:return self.killed_cycle(signal)
   mark=self.b.quote() if a.get('mark_px') else risk['risk_price']
   if a.get('dedicated_review'):actions.append('DEDICATED_ACCOUNT_REVIEW')
   if self.s.meta('reconcile_deferrals',0):
    with self.s.db:self.s.set('reconcile_deferrals',0)
   if self.s.meta('ticker_deferrals',0):
    with self.s.db:self.s.set('ticker_deferrals',0)
   if not self.s.meta('last_bills_at') or utc().timestamp()-self.s.meta('last_bills_at')>=60:
    self.record_bills()
    with self.s.db:self.s.set('last_bills_at',utc().timestamp())
   if self.s.meta('kill_reasons',[]):
    return self.killed_cycle(signal)
   if not self.b.api.allow_mutation:return self.report(signal,['READ_ONLY'])
   self.stale_guard(signal)
   if self.paused():actions.append('PAUSED_REDUCE_ONLY')
   # T6: routine over-cap drift is trimmed, not killed (helper no-ops below the trigger).
   if self.b.api.allow_mutation:
    actions+=self.trim_exposure(mark)
    if actions and isinstance(actions[-1],dict) and actions[-1].get('exposure_after',0)>CAP_X+1e-7:
     return self.report(signal,actions+['TRIM_RECHECK_ONLY'])
   self.p.repair();self.p.assert_covered()
   if not signal or not signal_fresh(signal):return self.report(signal,actions+['STALE_SIGNAL_BLOCK_NEW_EXPOSURE'])
   from .signals import parameters
   expected=hashlib.sha256(json.dumps(parameters(),sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
   if signal.get('parameter_sha256')!=expected:raise RuntimeError('signal parameter identity mismatch')
   at=signal['signal_at'];confirmed=datetime.datetime.fromisoformat(at);window=0<=(utc()-confirmed).total_seconds()<=300
   weights={'Core':float(signal['core_target'])};states={'Core':{'entry_bar_open':at}};stops={}
   for leg in ('S1','S2'):
    p=signal['sleeves'][leg];pos=self.s.position(leg);meta=json.loads(pos['metadata']);stopped=self.s.meta('stopped_'+leg)
    can_enter=window and p['entry_candidate'] and (not stopped or datetime.datetime.fromisoformat(stopped)<confirmed)
    weights[leg]=p['atr_scale'] if pos['qty']>0 or can_enter else 0.
    stops[leg]=p['initial_stop']
    if pos['qty']>0:
     if signal['position_origins'].get(leg)!=meta.get('origin_cid'):return self.report(signal,actions+['WAIT_SIGNAL_FOR_CURRENT_ENTRY_ANCHOR'])
     stops[leg]=max(self.p.floor(leg,meta),float(p['trailing_stop'] or meta['initial_stop']))
     if stops[leg]>=mark:
      self.submit(leg,'sell',pos['qty'],at+'|tight-stop',self.s.db.execute('SELECT count(*) FROM orders').fetchone()[0]);weights[leg]=0.;actions.append(leg+'_CURRENT_STOP_EXIT')
      with self.s.db:self.s.set('stopped_'+leg,iso())
     else:self.p.tighten(leg,stops[leg])
    states[leg]={'entry_atr':p['entry_atr'],'initial_stop':p['initial_stop'],'signal_bar_open':p['signal_bar_open'],'entry_bar_open':at,'stop_policy':'frozen original completed4h initial/trailing'}
   weights=allocate(weights['Core'],weights['S1'],weights['S2'],signal['phase_multiplier']);a=self.aligned_account()
   # One allocation epoch per complete4h or actual native-stop event. Equity is shared pre-trade.
   epoch=at+'|'+str(self.s.meta('stopped_S1',''))+'|'+str(self.s.meta('stopped_S2',''));targets={}
   for leg in LEGS:
    pid=epoch+'|'+leg;old=self.s.db.execute('SELECT * FROM plans WHERE id=?',(pid,)).fetchone()
    if old:targets[leg]=old['target']
    else:
     targets[leg]=self.i.base(self.i.contracts(weights[leg]*a['equity']/mark))
     with self.s.db:self.s.db.execute('INSERT INTO plans(id,target) VALUES(?,?)',(pid,targets[leg]));self.s.event('shared_equity_target',{'id':pid,'equity':a['equity'],'mark':mark,'weight':weights[leg],'base_qty':targets[leg]})
   # All reductions complete before any increase, so residual S2 capacity is real.
   ordered=sorted(LEGS,key=lambda k:0 if targets[k]<self.s.position(k)['qty'] else 1)
   for leg in ordered:
    pid=epoch+'|'+leg;plan=self.s.db.execute('SELECT * FROM plans WHERE id=?',(pid,)).fetchone()
    if plan['done']:continue
    max_chunks=min(10000,int(abs(targets[leg]-self.s.position(leg)['qty'])*mark/350)+3)
    for _ in range(max_chunks):
     pos=self.s.position(leg);delta=targets[leg]-pos['qty'];q=self.i.base(self.i.contracts(abs(delta)))
     if delta>0 and self.paused():break
     if delta>0 and not 0<=(utc()-confirmed).total_seconds()<=300:
      actions.append(leg+'_ENTRY_WINDOW_CLOSED')
      with self.s.db:self.s.db.execute('UPDATE plans SET done=1 WHERE id=?',(pid,))
      break
     if q*mark<=5 or q<=0:
      with self.s.db:self.s.db.execute('UPDATE plans SET done=1 WHERE id=?',(pid,))
      break
     if not signal_fresh(signal):actions.append('SIGNAL_EXPIRED_DURING_ALLOCATION');break
     generation=self.s.db.execute('SELECT count(*) FROM orders').fetchone()[0];cid=self.submit(leg,'buy' if delta>0 else 'sell',q,pid,generation,states.get(leg),stops.get(leg))
     if cid is None:actions.append(leg+'_BELOW_CAP_OR_MINIMUM');break
     actions.append({'leg':leg,'cid':cid,'side':'buy' if delta>0 else 'sell'})
     if delta>0 and self.s.order(cid)['status']=='CANCELED':
      with self.s.db:self.s.db.execute('UPDATE plans SET done=1 WHERE id=?',(pid,))
      actions.append(leg+'_IOC_REMAINDER_CANCELED')
      break
     if self.s.meta('kill_reasons',[]):return self.killed_cycle(signal)
    else:raise RuntimeError('allocation chunk bound reached; explicit capital sizing review required')
   return self.report(signal,actions)
  except AuthorizationFault as e:
   self.b.next_check=0
   with self.s.db:
    self.s.set('entry_enabled',False)
    if self.s.meta('authorization_fault')!=e.code:
     self.s.set('authorization_fault',e.code);self.s.event('access_block',{'code':e.code})
   atomic(Path(self.cfg['state_dir'])/'pause.json',{'at':iso(),'reason':'access_review'})
   return self.report(signal,actions+['ACCESS_CHECK_FAILED'],error=str(e))
  except ProtectionPending as e:
   return self.report(signal,actions+['PROTECTION_REVIEW'],error=str(e))
  except OrderRejected as e:
   return self.report(signal,actions+['ORDER_REJECTED_REVIEW'],error=str(e))
  except ReconcileDeferred as e:
   # AUD-023: defer, do not kill. Retried on the next cycle; only a bound breach is fatal.
   n=int(self.s.meta('reconcile_deferrals',0))+1
   with self.s.db:self.s.set('reconcile_deferrals',n)
   if n>=RECONCILE_DEFER_LIMIT:
    self.s.kill('fill_reconciliation_bound_exceeded:'+str(e))
    return self.report(signal,actions,error=str(e))
   return self.report(signal,actions+['WAIT_FILL_RECONCILIATION'],error=str(e))
  except TickerDeferred as e:
   # AUD-028: a transient stale/future ticker timestamp must not flatten a cohort.
   # Defer and retry next cycle; only a long-lived anomaly is fatal.
   n=int(self.s.meta('ticker_deferrals',0))+1
   with self.s.db:
    self.s.set('ticker_deferrals',n)
    self.s.event('ticker_deferral',{'attempt':n,'detail':str(e),'kill_after':TICKER_DEFER_KILL_CYCLES})
   if n>=TICKER_DEFER_KILL_CYCLES:
    self.s.kill('ticker_stale_persisted:'+str(e))
    return self.report(signal,actions+['PERSISTENT_KILL_REDUCTIONS'],error=str(e))
   return self.report(signal,actions+['DEFER_TICKER_STALE'],error=str(e))
  except ReadUnavailable as e:
   # Read-path failure: the account view is merely unavailable, not untrusted.
   # Defer and retry; only a bound breach is fatal (mirrors AUD-023 reconciliation).
   n=int(self.s.meta('read_deferrals',0))+1
   with self.s.db:self.s.set('read_deferrals',n)
   if n>=READ_DEFER_LIMIT:
    self.s.kill('read_unavailable_bound_exceeded:'+str(e))
    return self.report(signal,actions,error=str(e))
   return self.report(signal,actions+['WAIT_READ_RECOVERY'],error=str(e))
  except (RuntimeError,ValueError,TimeoutError,PermissionError) as e:
   self.s.kill(type(e).__name__+':'+str(e));return self.report(signal,actions,error=str(e))
 def report(self,signal,actions,error=None):
  positions={k:self.s.position(k) for k in LEGS};s=Path(self.cfg['state_dir']);atomic(s/'positions_snapshot.json',positions)
  try:a=self.b.account(reductions=True);mark=self.b.quote();risk=guard(self.s,a,mark)
  except Exception:a=None;mark=None;risk={'killed':bool(self.s.meta('kill_reasons',[])),'reasons':self.s.meta('kill_reasons',[])}
  if error is None and a is not None and 'ORDER_PROGRESS' not in actions and self.s.meta('read_deferrals',0):
   with self.s.db:self.s.set('read_deferrals',0)
  row=self.s.db.execute('SELECT seq,hash FROM journal ORDER BY seq DESC LIMIT 1').fetchone();result={'generated_at_utc':iso(),'variant':VARIANT,'revision':REVISION,'environment':self.b.api.environment,'origin':self.b.origin,'entry_enabled':not self.paused(),'account':a,'mark':mark,'risk':risk,'positions':positions,'pending_orders':[{k:x[k] for k in ('cid','leg','side','qty','status','filled')} for x in self.s.pending()],'native_protection':self.s.active_algos(),'data_fresh':bool(signal and signal_fresh(signal)),'data_operational':bool(signal and signal_operational(signal)),'actions':actions,'error':error,'journal':{'events':0 if row is None else row['seq'],'tail_hash':None if row is None else row['hash']},'model_equity_not_imported':True,'limitations':['server/account acceptance remains environment-specific','exchange market price and funding determine actual net results','native protective stops do not ensure execution during all exchange outages','risk kill never automatically resets']}
  result['deferrals']={key:self.s.meta(key,0) for key in ('read_deferrals','ticker_deferrals','reconcile_deferrals')}
  result['protection_gap']=any(abs(self.p.covered(k)-positions[k]['qty'])>1e-9 for k in ('S1','S2')) or any(x['status']!='ACTIVE' for x in result['native_protection'])
  result['stale_since']=self.s.meta('stale_since')
  atomic(s/'status.json',result)
  source=self.source
  healthy=not self.paused() and not error and bool(self.b.api.allow_mutation) and a is not None and result['data_operational'] and not result['risk']['killed'] and not result['pending_orders'] and all(abs(self.p.covered(k)-self.s.position(k)['qty'])<1e-9 for k in ('S1','S2'))
  from .retention import append_line
  append_line(s/'observations.jsonl',canonical({'at':result['generated_at_utc'],'origin':self.b.origin,'environment':self.b.api.environment,'source_contract_sha256':source['contract_sha256'],'healthy':healthy,'equity':None if a is None else a['equity'],'mark':mark,'exposure_x':risk.get('exposure_x'),'drawdown_pct':risk.get('drawdown_pct')}))
  return result
