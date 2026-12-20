"""OKX linear contracts, actual fills and acknowledgement-safe order lifecycle."""
import json,time,datetime,hashlib
from .api import APIError,Client,AuthorizationFault
from .common import finite,iso,utc,Instrument,ROOT
from .store import TERMINAL
INST='BTC-USDT-SWAP'
FILL_RETRY_ATTEMPTS=6
FILL_RETRY_DELAY=1.0
# T8 (AUD-028): the ticker timestamp gate must not turn a transient exchange data
# hiccup into a persistent kill. Retry a few times, then defer to the next cycle;
# only a long-lived anomaly (engine bound) is fatal.
TICKER_RETRY_ATTEMPTS=3
TICKER_RETRY_DELAY=1.0
TICKER_MAX_SKEW_SECONDS=30.0
# T5: 可复启权益下限（唯一常量，等于契约顶层 min_equity_usdt）。
# T1..T4 把"重新 arm"绑在 _cap-_tol(1000-5=995) 与 trial.py 的硬编码 995. 上，后果是：
# 一次 3% 日亏 kill（权益 981.16）之后，即使已完全空仓、状态健康，也永远无法再 arm，
# 恢复路径只能靠从外部往账户打钱。现在下限独立可审计，只决定"能否重新起批次"，
# 不改变 capital_usdt=1000 的试验口径、不改变按实际权益定的仓位规模、
# 也不改变日亏 3% / 回撤 25% / 敞口 3x 的 kill。
MIN_EQUITY_USDT=940.0
class OrderRejected(RuntimeError):
 """Verified request rejection with no matching order. Stop this plan, not the cohort."""
class ReconcileDeferred(RuntimeError):
 """AUD-023: fill evidence is not queryable yet. Retry on later cycles; this is not a fatal cohort error."""
class TickerDeferred(RuntimeError):
 """AUD-028: market ticker timestamp is stale/future after retries. Defer, do not kill."""
class Broker:
 def __init__(self,client,instrument):self.api=client;self.instrument=instrument;self.origin='actual_exchange' if isinstance(client,Client) and client.real_transport else 'simulated_test'
 def runtime_check(self,cfg,store):
  now=time.monotonic()
  if now<getattr(self,'next_check',0):return
  start=utc().timestamp()
  clock=finite(self.api.get('/public/time')[0]['ts'],True)/1000
  end=utc().timestamp()
  if not 0<=end-start<=10 or abs(clock-(start+end)/2)>5:raise AuthorizationFault('CLOCK_DRIFT')
  conf=self.api.get('/account/config')[0]
  binding=hashlib.sha256((self.api.environment+'|'+getattr(self.api,'base',cfg['api_base'])+'|'+conf['uid']).encode()).hexdigest()
  if binding!=store.meta('account_binding'):raise AuthorizationFault('ACCOUNT_CHANGED')
  perms=conf.get('perm','').split(',')
  if conf.get('acctLv') not in ('2','3') or conf.get('posMode')!='net_mode' or 'trade' not in perms or 'withdraw' in perms:
   raise AuthorizationFault('ACCOUNT_MODE_OR_PERMISSIONS')
  lev=self.api.get('/account/leverage-info',instId=INST,mgnMode='cross')
  if not lev or any(finite(x['lever'])!=3 or x.get('posSide')!='net' for x in lev):raise AuthorizationFault('LEVERAGE_CHANGED')
  spec=self.api.get('/public/instruments',instType='SWAP',instId=INST)[0]
  if not Instrument(spec).compatible(self.instrument.meta):raise AuthorizationFault('SPEC_CHANGED')
  self.next_check=now+60
 def quote(self):
  skew=None;attempts=0
  for attempt in range(TICKER_RETRY_ATTEMPTS):
   attempts=attempt+1
   row=self.api.get('/market/ticker',instId=INST)[0];last=finite(row['last'],True);ts=int(row['ts'])/1000
   skew=utc().timestamp()-ts
   if abs(skew)<=TICKER_MAX_SKEW_SECONDS:return last
   if attempts<TICKER_RETRY_ATTEMPTS:time.sleep(TICKER_RETRY_DELAY)
  raise TickerDeferred('ticker stale or future (skew %.1fs after %d attempts)'%(skew,attempts))
 def exit_quantity(self):
  # Never infer a net long from equity or the local ledger alone.
  rows=[p for p in self.api.get('/account/positions') if p['instId']==INST and finite(p['pos'])]
  if not rows:return 0.
  if len(rows)!=1 or rows[0].get('posSide')!='net' or rows[0].get('mgnMode')!='cross':
   raise RuntimeError('ambiguous emergency position')
  return self.instrument.base(finite(rows[0]['pos'],True))
 def account(self,*,reductions=False):
  rows=self.api.get('/account/balance');row=rows[0];details=row['details'];usdt=next((x for x in details if x['ccy']=='USDT'),None)
  if not usdt:raise RuntimeError('USDT equity missing')
  equity=finite(usdt['eq'],True);available=finite(usdt.get('availEq') or usdt.get('availBal') or 'nan')
  # Query every instrument to detect conflicting manual/other-bot positions.
  positions=self.api.get('/account/positions');quantity=0.;foreign=[];mark_px=liq_px=None
  for p in positions:
   size=finite(p['pos'])
   if not size:continue
   if p['instId']!=INST or p.get('posSide')!='net' or p.get('mgnMode')!='cross' or size<0:foreign.append(p['instId']);continue
   if quantity:raise RuntimeError('multiple net BTC rows')
   quantity+=self.instrument.base(size)
   if p.get('markPx') not in (None,''):mark_px=finite(p['markPx'],True)
   if p.get('liqPx') not in (None,'','0',0):liq_px=finite(p['liqPx'],True)
  if self.origin=='actual_exchange' and mark_px is None:
   rows=self.api.get('/public/mark-price',instType='SWAP',instId=INST)
   if not rows or rows[0].get('instId')!=INST or abs(utc().timestamp()-int(rows[0]['ts'])/1000)>30:
    raise ReadUnavailable('MARK_UNAVAILABLE')
   mark_px=finite(rows[0]['markPx'],True)
  # AUD-022: value non-USDT balances in USD, not per-currency native units.
  # Untradeable dust (e.g. 0.5616 SHIB, 0.00088632 XRP) used to abort arm and
  # every 5s runtime cycle. Any non-USDT balance worth >=1 USD still blocks.
  # A missing/empty valuation is refused rather than silently ignored.
  assets=[]
  for x in details:
   if x['ccy']=='USDT':continue
   usd=x.get('eqUsd')
   if usd in (None,'') and reductions:
    assets.append(x['ccy']);continue
   if usd in (None,''):raise RuntimeError('non-USDT asset '+x['ccy']+' has no USD valuation; refusing to ignore an unvalued balance')
   if abs(finite(usd))>=1.:assets.append(x['ccy'])
  if INST in foreign or ((foreign or assets) and not reductions):raise RuntimeError('dedicated account contains unsupported positions/assets; no automatic adoption')
  return {'dedicated_review':bool(foreign or assets),'mark_px':mark_px,'liq_px':liq_px,'equity':equity,'available_equity':available,'base_qty':quantity,'margin_ratio':None if row.get('mgnRatio') in ('',None) else finite(row['mgnRatio']),'at':iso()}
 def fills_for(self,ord_id,side,filled):
  """AUD-023: real-time /trade/fills first; archived /trade/fills-history only as a fallback."""
  merged={}
  for endpoint in ('/trade/fills','/trade/fills-history'):
   cursor=None
   for _ in range(20):
    args={'instType':'SWAP','instId':INST,'ordId':ord_id,'limit':'100'}
    if cursor:args['after']=cursor
    page=self.api.get(endpoint,**args)
    for f in page:merged[f['tradeId']]=f
    if len(page)<100:break
    nxt=page[-1].get('billId')
    if not nxt or nxt==cursor:raise RuntimeError('fill pagination stalled')
    cursor=nxt
   else:raise RuntimeError('fill query bound exceeded; no zero fill assumed')
   if abs(sum(self.instrument.base(f['fillSz']) for f in merged.values())-filled)<=1e-9:break
  rows=list(merged.values())
  if any(f.get('feeCcy')!='USDT' or f.get('ordId')!=ord_id or f.get('side')!=side for f in rows):raise RuntimeError('fill attribution/currency mismatch')
  return rows
 def query_order(self,cid=None,ord_id=None):
  args={'instId':INST,'ordId':ord_id} if ord_id else {'instId':INST,'clOrdId':cid}
  try:rows=self.api.get('/trade/order',**args)
  except APIError as e:
   if e.code=='51603':return None
   raise
  if not rows:return None
  r=rows[0]
  if r.get('instId')!=INST:raise RuntimeError('order instrument mismatch')
  if (cid and r.get('clOrdId') and r['clOrdId']!=cid) or (ord_id and r.get('ordId')!=ord_id):
   raise RuntimeError('exchange order identity mismatch')
  state={'live':'OPEN','partially_filled':'PARTIAL','filled':'FILLED','canceled':'CANCELED','mmp_canceled':'CANCELED'}.get(r['state'])
  if not state:raise RuntimeError('unknown exchange order state')
  filled=self.instrument.base(r.get('accFillSz') or '0')
  if filled:
   # AUD-023: retry rather than kill. A market order is visible to /trade/order
   # before its fills are queryable, and the archived endpoint lags by seconds.
   fills=[];actual=0.
   for attempt in range(FILL_RETRY_ATTEMPTS):
    fills=self.fills_for(r['ordId'],r['side'],filled)
    actual=sum(self.instrument.base(f['fillSz']) for f in fills)
    if abs(actual-filled)<=1e-9:break
    if attempt+1<FILL_RETRY_ATTEMPTS:time.sleep(FILL_RETRY_DELAY)
   if abs(actual-filled)>1e-9:
    raise ReconcileDeferred('fill evidence not yet complete after %d attempts (ordId=%s filled=%s evidence=%s)'%(FILL_RETRY_ATTEMPTS,r['ordId'],filled,actual))
   cost=sum(self.instrument.base(f['fillSz'])*finite(f['fillPx'],True) for f in fills);fee=-sum(finite(f['fee']) for f in fills)
   first=min(int(f.get('fillTime') or f['ts']) for f in fills);first_at=datetime.datetime.fromtimestamp(first/1000,datetime.timezone.utc).isoformat()
  else:cost=0.;fee=0.;first_at=None;fills=[]
  return {'requested':self.instrument.base(r['sz']) if r.get('sz') else None,'filled':filled,'cost':cost,'fee_cost':fee,'status':state,'ord_id':r['ordId'],'first_fill_at':first_at,'fill_evidence_count':len(fills),'side':r['side']}
 def dispatch(self,store,cid):
  row=store.order(cid)
  if row['status']!='INTENT':return self.recover_order(store,cid)
  # Persist SENT before network; accepted+lost response can never blindly resubmit.
  store.status(cid,'SENT')
  try:ack=self.api.post('/trade/order',json.loads(row['body']))
  except AuthorizationFault:
   store.status(cid,'UNKNOWN')
   raise
  except (TimeoutError,APIError) as exc:
   store.status(cid,'UNKNOWN')
   found=self.recover_order(store,cid)
   if found:return found
   if isinstance(exc,APIError) and exc.code in {'51000','51008','51100','51121'}:
    store.status(cid,'REJECTED')
    with store.db:
     store.event('request_rejected',{'cid':cid,'code':exc.code})
     if row['side']=='buy':store.db.execute('UPDATE plans SET done=1 WHERE id=?',(json.loads(row['intent']).get('plan'),))
    raise OrderRejected('order rejected '+exc.code)
   return None
  if ack and ack[0].get('ordId'):
   with store.db:store.db.execute('UPDATE orders SET ord_id=? WHERE cid=?',(ack[0]['ordId'],cid))
  return self.recover_order(store,cid)
 def recover_order(self,store,cid):
  row=store.order(cid);body=json.loads(row['body']);snap=self.query_order(cid=cid,ord_id=row.get('ord_id') or body.get('ordId') or None)
  if snap:
   if snap['side']!=row['side']:raise RuntimeError('client ID points to a different side')
   store.update(cid,snap)
  elif row['status']=='INTENT':
   # SENT is committed before POST. An orphan INTENT never left this process.
   store.status(cid,'CANCELED')
  elif row['status']!='REVIEW':
   key='order_misses_'+cid
   misses=store.meta(key,0)+1
   with store.db:store.set(key,misses)
   if misses>=6:
    store.status(cid,'REVIEW')
    store.kill('unconfirmed_order_requires_review')
   elif row['status']!='UNKNOWN':store.status(cid,'UNKNOWN')
  return snap
 def recover(self,store):
  for row in store.pending():self.recover_order(store,row['cid'])
  return store.pending()
 def cancel(self,store,cid):
  row=store.order(cid)
  if row['status'] in TERMINAL:return row['status']
  if row['status']=='REVIEW':return 'REVIEW'
  if row['status']=='INTENT':store.status(cid,'CANCELED');return 'CANCELED'
  args={'instId':INST,'ordId':row['ord_id']} if row['ord_id'] else {'instId':INST,'clOrdId':cid}
  try:self.api.post('/trade/cancel-order',args)
  except (TimeoutError,APIError):pass
  # An acknowledgement is not cancellation proof.
  snap=self.recover_order(store,cid)
  return snap['status'] if snap else 'UNKNOWN'
 def algo_details(self,cid):
  try:rows=self.api.get('/trade/order-algo',algoClOrdId=cid)
  except APIError as e:
   if e.code in ('51603','51400'):return None
   raise
  return rows[0] if rows else None
 def pending_inventory(self):
  normal=self.api.get('/trade/orders-pending',limit='100');algos=[]
  if len(normal)>=100:raise RuntimeError('pending order scan truncated')
  for kind in ('conditional','oco','trigger','move_order_stop'):
   rows=self.api.get('/trade/orders-algo-pending',ordType=kind,limit='100')
   if len(rows)>=100:raise RuntimeError('pending algo scan truncated')
   algos.extend(rows)
  return normal,algos

def preflight(client,cfg,require_flat=True,store=None):
 t0=utc().timestamp();rows=client.get('/public/time');t1=utc().timestamp();clock=int(rows[0]['ts'])/1000;drift=abs(clock-(t0+t1)/2)
 if drift>5 or t1-t0>10:raise RuntimeError('server clock/latency unsuitable for authenticated requests')
 spec=client.get('/public/instruments',instType='SWAP',instId=INST)[0];instrument=Instrument(spec);reference=json.loads((ROOT/'runtime_v2/public_instrument.json').read_text())['data'][0]
 if not instrument.compatible(reference):raise RuntimeError('contract specification changed; review quantity/price precision before activating')
 b=Broker(client,instrument)
 conf=client.get('/account/config')[0]
 if conf.get('acctLv') not in ('2','3') or conf.get('posMode')!='net_mode':raise RuntimeError('use futures/multi-currency account with net mode; preflight will not change account mode')
 if 'trade' not in conf.get('perm','').split(','):raise RuntimeError('API trade permission absent')
 if 'withdraw' in conf.get('perm','').split(','):raise RuntimeError('use a dedicated read+trade key without withdrawal permission')
 leverage=client.get('/account/leverage-info',instId=INST,mgnMode='cross')
 if not leverage or any(finite(x['lever'])!=3 or x.get('posSide')!='net' for x in leverage):raise RuntimeError('set BTC-USDT-SWAP cross leverage3 and net mode on OKX first')
 exiting=not require_flat and store and store.meta('kill_reasons',[])
 account={'base_qty':b.exit_quantity()} if exiting else b.account(reductions=bool(store and not require_flat))
 normal,algos=b.pending_inventory()
 _least=float(instrument.size*instrument.step)
 if require_flat and (account['base_qty']>_least+1e-12 or normal or algos):raise RuntimeError('first onboarding must be flat with no pending orders/algos; never import historical positions')
 _cap=cfg['capital_usdt'];_floor=MIN_EQUITY_USDT
 if require_flat and (account['equity']<_floor or account['equity']>=_cap*2):raise RuntimeError('flat account equity must be >=%.0fUSDT (min_equity_usdt) and <2x configured capital; never import a much larger account'%_floor)
 if not require_flat and store:
  if exiting:
   normal=[x for x in normal if x.get('instId',INST)==INST]
   algos=[x for x in algos if x.get('instId',INST)==INST]
  known={x['cid'] for x in store.db.execute('SELECT cid FROM orders')};known_algo={x['cid'] for x in store.db.execute('SELECT cid FROM algos')};known_ids={x['ord_id'] for x in store.db.execute("SELECT ord_id FROM orders WHERE ord_id!=''")}
  if any(x.get('clOrdId') not in known and x.get('ordId') not in known_ids and x.get('algoClOrdId') not in known_algo for x in normal) or any(x.get('algoClOrdId') not in known_algo for x in algos):raise RuntimeError('unowned pending order/algo detected')
 fee=client.get('/account/trade-fee',instType='SWAP',instFamily='BTC-USDT')[0]
 if fee.get('feeGroup'):
  group=str(spec.get('groupId',''));matched=[x for x in fee['feeGroup'] if group and str(x.get('groupId'))==group]
  if len(matched)!=1:raise RuntimeError('instrument fee group cannot be uniquely matched; do not use coin-margined or unknown fee')
  taker=finite(matched[0]['taker']);maker=finite(matched[0]['maker'])
 else:
  taker=finite(fee.get('takerU') or 'nan');maker=finite(fee.get('makerU') or 'nan')
 # Legacy taker/maker are coin-margined; they are not a fallback for USDT contracts.
 tiers=client.get('/public/position-tiers',instType='SWAP',tdMode='cross',instFamily='BTC-USDT')
 if not tiers:raise RuntimeError('margin tiers missing')
 mark=finite(client.get('/public/mark-price',instType='SWAP',instId=INST)[0]['markPx'],True)
 report={'at':iso(),'environment':client.environment,'origin':b.origin,'account_binding':hashlib.sha256((client.environment+'|'+getattr(client,'base',cfg['api_base'])+'|'+conf['uid']).encode()).hexdigest(),'read_only':not client.allow_mutation,'ready_for_first_onboarding':require_flat,'clock_drift_seconds':drift,'account':account,'instrument':spec,'taker_rate_signed':taker,'maker_rate_signed':maker,'funding':'actual private bills used by runtime; full historical backtest funding remains missing','margin_tiers_count':len(tiers),'mark':mark,'pending_normal_count':len(normal),'pending_algo_count':len(algos),'note':'successful read-only preflight does not place orders or prove live execution'}
 return b,report
