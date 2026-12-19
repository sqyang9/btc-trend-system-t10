"""Single-cycle public-data / no-key paper runner. No private exchange adapter exists here."""
from __future__ import annotations
import argparse,datetime,json,hashlib,os,sys,fcntl
from pathlib import Path
import pandas as pd
from runtime_enhanced.identity import resolve
from runtime_enhanced.oms import Store,PaperBroker,Contract,dispatch,recover,canonical
from runtime_enhanced.leg_protection import LegProtection
from runtime_v2.risk import check
from runtime_v2.paper_funding import settle
from runtime_v2.data_quality import inspect_bars

ROOT=Path(__file__).resolve().parents[1]
def cycle(store,broker,signal,contract=None,max_entry_notional=350.,tolerance=5.):
 identity=resolve(signal.get('variant_id'));signal=dict(signal)
 from runtime_enhanced.budget import allocate
 t=signal['targets'];signal['targets']=allocate(t.get('Core',0.),t.get('S1',0.),t.get('S2',0.))
 mark=float(signal['mark']);at=signal['market_close_at'];recover(store,broker)
 if abs(store.account(mark)['qty']-broker.quantity())>1e-8:store.kill('broker_position_mismatch')
 protection=LegProtection(store,broker)
 if any(store.position(k)['qty']>0 for k in ('S1','S2')):protection.recover(mark)
 store.db.execute('CREATE TABLE IF NOT EXISTS cursors(id TEXT PRIMARY KEY,value TEXT)');store.db.commit()
 stopped=set();prev=store.db.execute("SELECT value FROM cursors WHERE id='market_bar'").fetchone()
 if prev:
  for bar in signal.get('bars',[]):
   if pd.Timestamp(bar['timestamp'])>pd.Timestamp(prev['value']):
    for update in signal.get('stop_updates',[]):
     if pd.Timestamp(update['known_at'])<=pd.Timestamp(bar['timestamp']) and store.position(update['leg'])['qty']>0:protection.sync(update['leg'],float(bar['open']),update['stop'])
    stopped.update(protection.on_bar(bar));close_at=pd.Timestamp(bar['timestamp'])+pd.Timedelta(minutes=5)
    if signal.get('require_funding',False):settle(store,close_at,float(bar['close']),signal.get('funding_observations',[]),True)
    check(store,float(bar['close']),str(close_at))
 risk=check(store,mark,at);actions=[]
 if risk['killed']:
  # Stop outstanding increases before flattening; their already-filled part remains real inventory.
  for order in store.pending():
   req=json.loads(order['payload'])
   if req['side']!='buy':continue
   snap=broker.cancel(order['client_id'])
   if snap:
    store.update(order['client_id'],snap);actions.append({'action':'CANCEL_PENDING_INCREASE','client_id':order['client_id'],'confirmed':snap['status']=='CANCELED'})
   elif order['status']=='INTENT':
    store.status(order['client_id'],'CANCELED');actions.append({'action':'CANCEL_UNSENT_INTENT','client_id':order['client_id'],'confirmed':True})
   else:
    store.kill('unresolved_increase_after_kill:'+order['client_id']);actions.append({'action':'CANCEL_UNCONFIRMED_INCREASE','client_id':order['client_id'],'confirmed':False})
  recover(store,broker)
 a=store.account(mark);cap_remaining=3.
 for leg,stop in signal.get('stops',{}).items():
  if store.position(leg)['qty']>0:protection.sync(leg,mark,stop)
 # A newly tightened stop at/above the observable mark must exit now.
 stopped.update(protection.on_bar({'timestamp':at,'open':mark,'low':mark,'close':mark}))
 ordered=sorted(('Core','S1','S2'),key=lambda k:0 if (0. if risk['killed'] or k in stopped else signal['targets'].get(k,0.)*a['equity']/mark)<store.position(k)['qty'] else 1)
 for leg in ordered:
  weight=min(max(0.,float(signal['targets'].get(leg,0))) if leg not in stopped else 0.,cap_remaining);cap_remaining-=weight
  target=0. if risk['killed'] else weight*a['equity']/mark
  pos=store.position(leg);delta=target-pos['qty']
  if abs(delta)*mark<=tolerance:actions.append({'leg':leg,'action':'HOLD'});continue
  side='buy' if delta>0 else 'sell';base=abs(delta)
  if side=='buy':base=min(base,max_entry_notional/mark)
  if contract:base=contract.base(contract.contracts(base,mark))
  if base<=0:actions.append({'leg':leg,'action':'HOLD_BELOW_MINIMUM'});continue
  stop=signal.get('stops',{}).get(leg)
  if side=='buy' and leg in ('S1','S2') and (stop is None or not 0<float(stop)<mark):actions.append({'leg':leg,'action':'BLOCKED_MISSING_VALID_STOP'});continue
  # Persist the quantity target before any split order. Restart resumes the same plan.
  reason='risk_flatten' if risk['killed'] else 'allocation'
  event_at=at if risk['killed'] else signal['signal_at'];aid=identity['revision']+'|'+event_at+'|'+leg+'|'+reason
  store.db.execute('CREATE TABLE IF NOT EXISTS allocation_targets(id TEXT PRIMARY KEY,target REAL,done INTEGER)');store.db.commit()
  record=store.db.execute('SELECT * FROM allocation_targets WHERE id=?',(aid,)).fetchone()
  if record and record['done']:actions.append({'leg':leg,'action':'HOLD_ALREADY_PROCESSED'});continue
  if record:target=record['target']
  else:
   with store.db:store.db.execute('INSERT INTO allocation_targets VALUES(?,?,0)',(aid,target));store.event('allocation_target',{'id':aid,'target_base_qty':target})
  blocked=False
  max_chunks=int(abs(target-pos['qty'])*mark/max_entry_notional)+3
  if max_chunks>10000:actions.append({'leg':leg,'action':'BLOCKED_PLAN_TOO_LARGE'});continue
  for generation in range(max_chunks):
   pos=store.position(leg);delta=target-pos['qty']
   if abs(delta)*mark<=tolerance:break
   side='buy' if delta>0 else 'sell';base=abs(delta)
   if side=='buy':
    current=store.account(mark);allowed=max(0.,(3*current['equity']-current['qty']*mark)/(mark*(1+3*.001)))
    base=min(base,max_entry_notional/mark,allowed)
   if contract:base=contract.base(contract.contracts(base,mark))
   if base*mark<=tolerance:break
   old=next((o for o in store.db.execute('SELECT * FROM orders') if (lambda q:q.get('leg')==leg and q.get('signal_at')==event_at and q.get('reason')==reason and q.get('generation')==generation)(json.loads(o['payload']))),None)
   if old:
    recover(store,broker)
    if old['status'] not in ('FILLED','CANCELED','REJECTED'):blocked=True;actions.append({'leg':leg,'action':'PENDING','client_id':old['client_id']});break
    continue
   state=dict(signal.get('leg_state',{}).get(leg,{}),entry_time=at,entry_bar_open=str(pd.Timestamp(at).floor('4h')))
   req=dict(variant_id=identity['id'],signal_at=event_at,execution_at=at,leg=leg,side=side,base_qty=base,price=mark,reduce_only=side=='sell',data_fresh=bool(signal['data_fresh']),reason=reason,generation=generation,strategy_state=state)
   try:
    cid,_=store.reserve(req,mark,max_entry_notional=max_entry_notional);dispatch(store,broker,cid)
    if leg in ('S1','S2'):protection.sync(leg,mark,stop)
    actions.append({'leg':leg,'action':side.upper(),'client_id':cid,'base_qty':base,'contracts':None if contract is None else contract.contracts(base,mark)})
   except (RuntimeError,ValueError) as e:blocked=True;actions.append({'leg':leg,'action':'BLOCKED','reason':str(e)});break
  if not blocked:
   remaining=abs(target-store.position(leg)['qty'])
   complete=remaining*mark<=tolerance or (contract is not None and contract.base(contract.contracts(remaining,mark))*mark<=tolerance)
   if complete:
    with store.db:store.db.execute('UPDATE allocation_targets SET done=1 WHERE id=?',(aid,))
   else:actions.append({'leg':leg,'action':'TARGET_INCOMPLETE_CAP_OR_FEES','remaining_base_qty':remaining})

 with store.db:
  store.db.execute("INSERT OR REPLACE INTO cursors VALUES('market_bar',?)",(signal['last_5m_open_at'],));store.event('cycle',{'identity':identity,'source':signal.get('source'),'actions':actions,'risk':risk,'data_fresh':signal['data_fresh']})
 return {'generated_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'mode':'PAPER_ONLY','identity':identity,'data_fresh':signal['data_fresh'],'source':signal.get('source'),'signal_at':signal['signal_at'],'market_close_at':at,'account':store.account(mark),'broker_base_qty':broker.quantity(),'pending':store.pending(),'protection':[dict(x) for x in store.db.execute('SELECT * FROM leg_protection')],'actions':actions,'risk':risk,'journal':store.verify(),'funding_model':'public realized rate and trade-close proxy; expected schedule 8h; missing held-position observation kills increases', 'limitations':['simulated fills, not real execution','fees assumed 6 bps; maker/taker not evidenced','historical full funding/tiers incomplete','Core follows its original 4h exit policy; S1/S2 have per-leg stops']}

def build_signal(data_dir=None,store=None):
 if data_dir:os.environ['TREND_CANONICAL_DATA_DIR']=str(Path(data_dir).resolve())
 sys.path[:0]=[str(ROOT),str(ROOT/'dashboard'),str(ROOT/'live_operating_layer')]
 from canonical_market_data import load_canonical_market_data,canonical_market_data_dir
 from v123_formal_launch_and_layer2_weight_audit import base_bundle,simulate_weight_combo,SCENARIOS
 from v132_live_operating_layer import ADOPTED_POSTURE
 from v90_addon_grading_study import current_research_optimal
 from v90_trend_long_mother import TrendLongMotherEngine
 from v85_backtest_engine_v2 import PositionManager,Direction
 from v95_range_rotation_mean_reversion_audit import RangeRotationMeanReversionEngine,make_range_rotation_params
 from s1_gate_background import build_s1_gate_features
 from dashboard.data_layer import data_freshness_report
 resolve();d5,d4=load_canonical_market_data();b=base_bundle(d5,d4,SCENARIOS[0],atrvt_spec=ADOPTED_POSTURE)
 from runtime_enhanced.strategy import augment
 from runtime_enhanced.budget import allocate
 b=augment(b,d5,d4);sim={'capital_accounting_mode':'shared_net_equity_quantity_ledger_v2'};last=d5.iloc[-1];latest=d4.iloc[-1].timestamp
 targets={'Core':float(b['core_target_4h'].iloc[-1]),'S1':0.,'S2':0.};stops={};states={};stop_updates=[]
 engines={'S1':TrendLongMotherEngine(current_research_optimal()),'S2':RangeRotationMeanReversionEngine(make_range_rotation_params())}
 for leg,e in engines.items():
  prepared=e._prepare(d4).set_index('timestamp');last4=prepared.iloc[-1];candidate=e._entry_signal(last4,prepared.iloc[-2]) and latest+pd.Timedelta(hours=4)<pd.Timestamp(last.timestamp)+pd.Timedelta(minutes=5)<=latest+pd.Timedelta(hours=4,minutes=5)
  if leg=='S1':candidate=candidate and bool(build_s1_gate_features(d4,b['s1_gate_contract']).iloc[-1]['s1_gate_pass'])
  if candidate or (store is not None and store.position(leg)['qty']>0):
   targets[leg]=float(b['atr_scale_'+leg.lower()].iloc[-1]);stop=e._entry_stop(last4,float(last['close']));stops[leg]=float(stop)
   states[leg]={'signal_bar_open':str(latest),'entry_atr':float(last4['atr']),'initial_stop':float(stop),'stop_policy':'existing strategy initial/trailing parameters','paper_onboarding':'new actual paper entry; historical position not imported'}
  if store is not None and store.position(leg)['qty']>0:
   from runtime_enhanced.position_state import entry_price
   pos=store.position(leg);anchor=entry_price(pos);state=json.loads(pos['metadata']);entry=pd.Timestamp(state['entry_time']);hist=prepared.copy()
   if entry.floor('4h') in hist.index:
    eligible=d5[(d5.timestamp>=entry)&(d5.timestamp<entry.floor('4h')+pd.Timedelta(hours=4))]
    hist.loc[entry.floor('4h'),'high']=max(anchor,float(eligible.high.max()) if len(eligible) else anchor)
   pm=PositionManager(e.p);pm.open_position(Direction.LONG,anchor,pos['qty'],float(state['entry_atr']),entry,entry.floor('4h'))
   old=store.db.execute("SELECT stop FROM leg_protection WHERE leg=?",(leg,)).fetchone()
   pm.position.stop_loss_price=float(old['stop']) if old else float(state['initial_stop']);e.open_trade_meta={'entry_index':int(hist.index.searchsorted(entry.floor('4h')))}
   cursor=store.db.execute("SELECT value FROM cursors WHERE id='market_bar'").fetchone() if store.db.execute("SELECT name FROM sqlite_master WHERE name='cursors'").fetchone() else None
   cutoff=pd.Timestamp(cursor['value']) if cursor else pd.Timestamp(last.timestamp)
   for n,t in enumerate(hist.index):
    known=t+pd.Timedelta(hours=4)
    if known>cutoff and known>entry:
     e._update_stop_from_completed_history(pm,hist.iloc[:n+1]);stop_updates.append({'leg':leg,'known_at':str(known),'stop':float(pm.position.stop_loss_price)})
   e._update_stop_from_completed_history(pm,hist);stops[leg]=float(pm.position.stop_loss_price)
   if pos['qty']>0:targets[leg]=float(b['atr_scale_'+leg.lower()].iloc[-1])

 targets=allocate(targets['Core'],targets['S1'],targets['S2'],float(b['enhanced_phase_s1_multiplier'].iloc[-1]))
 source=canonical_market_data_dir()/'btc_usdt_swap_5m.csv';fresh=data_freshness_report(d5,d4)
 funding_path=canonical_market_data_dir()/'public_funding.json';funding=[]
 if funding_path.is_file():
  doc=json.loads(funding_path.read_text());fh=hashlib.sha256(funding_path.read_bytes()).hexdigest()
  funding=[{'timestamp':str(pd.to_datetime(int(x['fundingTime']),unit='ms',utc=True)),'rate':float(x['realizedRate']),'evidence':fh} for x in doc['data'] if x.get('realizedRate') not in (None,'')]
 return {'stop_updates':stop_updates,'require_funding':True,'funding_observations':funding,'variant_id':'enhanced_mainline_202605','signal_at':str(latest+pd.Timedelta(hours=4)),'market_close_at':str(last.timestamp+pd.Timedelta(minutes=5)),'last_5m_open_at':str(last.timestamp),'mark':float(last['close']),'data_fresh':not fresh['is_stale'],'targets':targets,'stops':stops,'leg_state':states,'bars':(d5[d5.timestamp>pd.Timestamp(store.db.execute("SELECT value FROM cursors WHERE id='market_bar'").fetchone()['value'])] if store is not None and store.db.execute("SELECT name FROM sqlite_master WHERE name='cursors'").fetchone() and store.db.execute("SELECT value FROM cursors WHERE id='market_bar'").fetchone() else d5.tail(1)).assign(timestamp=lambda x:x.timestamp.astype(str)).to_dict('records'),'source':{'path':str(source),'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'quality':fresh,'accounting':sim['capital_accounting_mode']}}

def main(argv=None):
 p=argparse.ArgumentParser(description='No-key paper cycle. Never connects private APIs or sends notifications.');p.add_argument('--state-root',type=Path,required=True);p.add_argument('--data-dir',type=Path);p.add_argument('--cache-only',action='store_true');p.add_argument('--paper',action='store_true');p.add_argument('--variant',default='enhanced_mainline_202605');p.add_argument('--refresh-public',action='store_true');args=p.parse_args(argv);resolve(args.variant)
 from runtime_enhanced.provenance import verify
 provenance=verify()
 if args.refresh_public and args.cache_only:p.error('choose cache-only or refresh-public')
 if args.refresh_public and (args.data_dir is None or args.data_dir.resolve().is_relative_to(ROOT)):p.error('refresh-public requires a data-dir outside immutable source root')
 args.state_root.mkdir(parents=True,exist_ok=True)
 with (args.state_root/'runner.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  s=Store(args.state_root/'account.sqlite');broker=PaperBroker(args.state_root/'broker.sqlite')
  try:
   if args.refresh_public:
    from runtime_v2.public_feed import refresh
    evidence=args.state_root/'public_updates'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    report=refresh(args.data_dir,evidence)
    expected=json.loads((ROOT/'runtime_v2/public_instrument.json').read_text())['data'][0];actual=report['contract']['data'][0]
    if any(actual.get(k)!=expected.get(k) for k in ('ctVal','ctValCcy','ctType','lotSz','minSz')):raise RuntimeError('public contract specification changed; explicit audit review needed')
   signal=build_signal(args.data_dir,s)
   meta=json.loads((ROOT/'runtime_v2/public_instrument.json').read_text())['data'][0]
   contract=Contract(float(meta['ctVal']),float(meta['lotSz']),float(meta['minSz']),linear=meta['ctType']=='linear');result=cycle(s,broker,signal,contract);result['runtime_provenance']=provenance
   output=args.state_root/'operating_dashboard.json';temp=output.with_suffix('.tmp');temp.write_text(json.dumps(result,ensure_ascii=False,indent=2));os.replace(temp,output);print(json.dumps({'mode':result['mode'],'data_fresh':result['data_fresh'],'actions':result['actions'],'account_equity':result['account']['equity'],'journal':result['journal'],'output':str(output)},ensure_ascii=False));return 0
  finally:s.close();broker.close()
if __name__=='__main__':raise SystemExit(main())
