"""Deterministic fault injection; no network/private credentials. Never live evidence."""
import unittest,tempfile,json,datetime,hashlib,base64,hmac
from pathlib import Path
from unittest.mock import patch
import requests
from .common import Instrument,VARIANT,REVISION,utc,iso,atomic,config
from .api import Client,Credentials,APIError,signature
from . import broker as brokermod
from .broker import Broker,preflight,ReconcileDeferred
from .store import Store
from .engine import Engine,guard,signal_fresh
from .protection import Protection
SPEC={'instId':'BTC-USDT-SWAP','ctType':'linear','ctValCcy':'BTC','settleCcy':'USDT','state':'live','ctVal':'0.01','lotSz':'0.01','minSz':'0.01','tickSz':'0.1'}
class FakeAPI:
 environment='demo';allow_mutation=True
 def __init__(self):self.equity=10000.;self.qty=0.;self.mark=80000.;self.orders={};self.fills={};self.algos={};self.posts=[];self.timeout_after_accept=False;self.timeout_before_accept=False;self.cancel_ack_only=False;self.amend_ack_only=False;self.fill_fraction=1.;self.negative_fee=False;self.bad_fill_evidence=False;self.fills_realtime=None;self.fills_history=None;self.foreign=[];self.assets=[];self.perm='read_only,trade';self.pos_mode='net_mode';self.lever='3';self.clock_offset=0.;self.bills=[];self.fail_stop=False
 def get(self,path,**p):
  if path=='/public/time':return [{'ts':str(int((utc().timestamp()+self.clock_offset)*1000))}]
  if path=='/public/instruments':return [dict(SPEC)]
  if path=='/account/config':return [{'acctLv':'2','posMode':self.pos_mode,'perm':self.perm,'uid':'test_account'}]
  if path=='/account/leverage-info':return [{'lever':self.lever,'posSide':'net'}]
  if path=='/account/trade-fee':return [{'takerU':'-0.0006','makerU':'-0.0002'}]
  if path=='/public/position-tiers':return [{'imr':'0.01','mmr':'0.005'}]
  if path=='/public/mark-price':return [{'markPx':str(self.mark)}]
  if path=='/market/ticker':return [{'last':str(self.mark),'ts':str(int(utc().timestamp()*1000))}]
  if path=='/account/balance':return [{'details':[{'ccy':'USDT','eq':str(self.equity),'availEq':str(self.equity)},*self.assets],'mgnRatio':'10'}]
  if path=='/account/positions':return ([{'instId':'BTC-USDT-SWAP','pos':'%.8f'%(self.qty/.01),'posSide':'net','mgnMode':'cross'}] if self.qty else [])+self.foreign
  if path=='/account/bills':return list(self.bills)
  if path=='/trade/order':
   r=next((r for r in self.orders.values() if r['ordId']==p['ordId']),None) if p.get('ordId') else self.orders.get(p['clOrdId'])
   if r is None:raise APIError('51603')
   return [dict(r)]
  if path=='/trade/fills':return [] if self.bad_fill_evidence else (self.fills if self.fills_realtime is None else self.fills_realtime).get(p['ordId'],[])
  if path=='/trade/fills-history':return [] if self.bad_fill_evidence else (self.fills if self.fills_history is None else self.fills_history).get(p['ordId'],[])
  if path=='/trade/orders-pending':return [dict(r) for r in self.orders.values() if r['state'] in ('live','partially_filled')]
  if path=='/trade/orders-algo-pending':return [dict(r) for r in self.algos.values() if r['state']=='live' and p['ordType']=='conditional']
  if path=='/trade/order-algo':
   r=self.algos.get(p['algoClOrdId'])
   if r is None:raise APIError('51603')
   return [dict(r)]
  raise AssertionError('unhandled fake read '+path)
 def post(self,path,body):
  self.posts.append((path,body))
  if not self.allow_mutation:raise PermissionError('read only')
  if self.timeout_before_accept:raise TimeoutError('outcome unknown')
  if path=='/trade/order':
   cid=body['clOrdId'];q=float(body['sz'])*.01*self.fill_fraction;oid='order'+str(len(self.orders)+1);fee=q*self.mark*.0006*(-1 if self.negative_fee else 1)
   if body['side']=='sell' and (not body['reduceOnly'] or q>self.qty+1e-9):raise APIError('51100')
   self.qty+=q if body['side']=='buy' else -q;self.equity-=fee
   self.orders[cid]={'instId':'BTC-USDT-SWAP','clOrdId':cid,'ordId':oid,'accFillSz':str(q/.01),'side':body['side'],'state':'filled' if self.fill_fraction==1 else 'partially_filled' if q else 'live','sz':body['sz']}
   self.fills[oid]=[{'ordId':oid,'tradeId':'trade'+oid,'billId':'bill'+oid,'instId':'BTC-USDT-SWAP','fillSz':str(q/.01),'fillPx':str(self.mark),'fee':str(-fee),'feeCcy':'USDT','side':body['side'],'fillTime':str(int(utc().timestamp()*1000))}] if q else []
   if self.fill_fraction==1:
    for attach in body.get('attachAlgoOrds',[]):
     if not self.fail_stop:self.algos[attach['attachAlgoClOrdId']]={'instId':'BTC-USDT-SWAP','algoId':'algo'+oid,'algoClOrdId':attach['attachAlgoClOrdId'],'side':'sell','sz':body['sz'],'slTriggerPx':attach['slTriggerPx'],'slTriggerPxType':'last','state':'live','reduceOnly':'true'}
   if self.timeout_after_accept:raise TimeoutError('accepted then lost')
   return [{'sCode':'0','ordId':oid}]
  if path=='/trade/cancel-order':
   r=next((r for r in self.orders.values() if r['ordId']==body['ordId']),None) if body.get('ordId') else self.orders.get(body['clOrdId'])
   if r and r['state']!='filled' and not self.cancel_ack_only:r['state']='canceled'
   return [{'sCode':'0'}]
  if path in ('/trade/cancel-algos','/trade/amend-algos'):
   for b in (body if path.endswith('cancel-algos') else [body]):
    r=next(x for x in self.algos.values() if x['algoId']==b['algoId'])
    if path.endswith('cancel-algos'):
     if not self.cancel_ack_only:r['state']='canceled'
    elif not self.amend_ack_only:r.update(sz=b['newSz'],slTriggerPx=b['newSlTriggerPx'])
   return [{'sCode':'0'}]
  if path=='/trade/order-algo':
   if self.fail_stop:raise APIError('51000')
   self.algos[body['algoClOrdId']]={**body,'algoId':'fallback'+str(len(self.algos)),'state':'live'};return [{'sCode':'0'}]
  raise AssertionError('unhandled fake mutation '+path)
 def trigger(self,cid):
  a=self.algos[cid];q=float(a['sz'])*.01;oid='stopchild'+str(len(self.orders)+1);self.qty-=q;self.equity-=q*self.mark*.0006;a.update(state='effective',ordIdList=[oid]);key='native'+oid;self.orders[key]={'instId':'BTC-USDT-SWAP','clOrdId':key,'ordId':oid,'accFillSz':a['sz'],'side':'sell','state':'filled','sz':a['sz'],'algoClOrdId':cid};self.fills[oid]=[{'ordId':oid,'tradeId':'trade'+oid,'billId':'bill'+oid,'fillSz':a['sz'],'fillPx':str(self.mark),'fee':str(-q*self.mark*.0006),'feeCcy':'USDT','side':'sell','fillTime':str(int(utc().timestamp()*1000))}]
class Base(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.cfg={'environment':'demo','api_base':'https://www.okx.com','capital_usdt':10000.,'exclusive_account':True,'state_dir':str(self.root/'state'),'data_dir':str(self.root/'data')};self.api=FakeAPI();self.b=Broker(self.api,Instrument(SPEC));self.s=Store(self.root/'live.sqlite','demo');self.e=Engine(self.s,self.b,self.cfg)
  with self.s.db:self.s.set('entry_enabled',True)
  self._saved_delay=brokermod.FILL_RETRY_DELAY;brokermod.FILL_RETRY_DELAY=0.
 def tearDown(self):brokermod.FILL_RETRY_DELAY=self._saved_delay;self.s.close();self.tmp.cleanup()
 def buy(self,leg='Core',qty=.001):return self.e.submit(leg,'buy',qty,'test-'+leg,self.s.db.execute('SELECT count(*) FROM orders').fetchone()[0],{'entry_atr':1000.,'initial_stop':70000.,'signal_bar_open':iso()},70000. if leg!='Core' else None)
class FillEvidenceFaults(Base):
 def test_archive_lag_uses_realtime_fills(self):
  # AUD-023 regression: on 2026-10-08 the fill was readable from /trade/fills while
  # /trade/fills-history was still empty; the old code killed and force-flattened.
  self.api.fills_history={}
  cid=self.buy();self.assertEqual(self.s.order(cid)['status'],'FILLED');self.assertAlmostEqual(self.s.quantity(),.001)
 def test_realtime_empty_falls_back_to_archive(self):
  self.api.fills_realtime={}
  cid=self.buy();self.assertEqual(self.s.order(cid)['status'],'FILLED');self.assertAlmostEqual(self.s.quantity(),.001)
 def test_incomplete_evidence_defers_not_fatal(self):
  self.api.bad_fill_evidence=True
  with self.assertRaises(ReconcileDeferred) as ctx:self.buy()
  self.assertIn('fill evidence not yet complete',str(ctx.exception))
  self.assertEqual(self.s.quantity(),0);self.assertEqual(self.s.pending()[0]['status'],'SENT')
  self.assertFalse(self.s.meta('kill_reasons',[]))
 def test_deferral_counter_resets_after_recovery(self):
  self.api.bad_fill_evidence=True
  with self.assertRaises(ReconcileDeferred):self.buy()
  self.e.cycle(None);self.assertEqual(self.s.meta('reconcile_deferrals'),1)
  self.api.bad_fill_evidence=False
  r=self.e.cycle(None);self.assertFalse(r['risk']['killed']);self.assertEqual(self.s.meta('reconcile_deferrals'),0)
  self.assertAlmostEqual(self.s.quantity(),.001)
 def test_cycle_defers_without_kill_then_kills_after_bound(self):
  from .engine import RECONCILE_DEFER_LIMIT
  self.api.bad_fill_evidence=True
  with self.assertRaises(ReconcileDeferred):self.buy()
  for i in range(RECONCILE_DEFER_LIMIT-1):
   r=self.e.cycle(None)
   self.assertFalse(r['risk']['killed'],'killed early at cycle %d'%i)
   self.assertIn('WAIT_FILL_RECONCILIATION',r['actions'])
  r=self.e.cycle(None)
  self.assertTrue(r['risk']['killed']);self.assertTrue(self.s.meta('kill_reasons'))
class ExecutionFaults(Base):
 def test_core_actual_position_and_fees(self):
  cid=self.buy();self.assertAlmostEqual(self.s.quantity(),.001);self.assertAlmostEqual(self.s.order(cid)['fee'],.048);self.assertAlmostEqual(self.e.aligned_account()['equity'],9999.952)
 def test_sleeve_attachment_verified(self):self.buy('S1');self.e.p.assert_covered();self.assertAlmostEqual(self.e.p.covered('S1'),.001)
 def test_stop_amend_confirmed(self):self.buy('S2');self.e.p.tighten('S2',71000.);self.assertEqual(self.s.active_algos('S2')[0]['stop'],71000.)
 def test_native_amend_body_is_object(self):
  self.buy('S2');self.e.p.tighten('S2',71000.);body=[x[1] for x in self.api.posts if x[0]=='/trade/amend-algos'][0];self.assertIsInstance(body,dict);self.assertFalse(body['cxlOnFail'])
 def test_amend_ack_is_not_state(self):
  self.buy('S2');self.api.amend_ack_only=True
  with self.assertRaises(RuntimeError):self.e.p.tighten('S2',71000.)
  self.assertEqual(self.s.active_algos('S2')[0]['stop'],70000.)
 def test_cancel_ack_not_confirmation(self):
  self.buy('S2');self.api.cancel_ack_only=True
  with self.assertRaises(RuntimeError):self.e.submit('S2','sell',.001,'sell',0)
  # Filled reduction must remain booked even when residual stop cancellation fails.
  self.assertAlmostEqual(self.s.position('S2')['qty'],0)
  with self.assertRaises(RuntimeError):self.e.p.assert_covered()
 def test_partial_reduce_stop_sized_after_fill(self):
  self.buy('S2',.002);self.e.submit('S2','sell',.001,'reduce',0);self.assertAlmostEqual(self.e.p.covered('S2'),.001);self.assertAlmostEqual(self.s.position('S2')['qty'],.001)
 def test_full_reduce_cancels_stop(self):
  self.buy('S1');self.e.submit('S1','sell',.001,'close',0);self.assertEqual(self.e.p.covered('S1'),0);self.assertAlmostEqual(self.api.qty,0)
 def test_native_child_attributed_once(self):
  self.buy('Core');self.buy('S1');cid=self.s.active_algos('S1')[0]['cid'];self.api.trigger(cid);self.e.p.poll();self.e.p.poll();self.assertAlmostEqual(self.s.position('S1')['qty'],0);self.assertAlmostEqual(self.s.position('Core')['qty'],.001);self.e.aligned_account()
 def test_timeout_after_accept_no_duplicate(self):
  self.api.timeout_after_accept=True;self.buy();self.b.recover(self.s);self.assertEqual(len(self.api.orders),1);self.assertEqual(len([x for x in self.api.posts if x[0]=='/trade/order']),1)
 def test_timeout_before_accept_blocks_future_increases(self):
  self.api.timeout_before_accept=True
  with self.assertRaises(RuntimeError):self.buy()
  self.assertTrue(self.s.meta('kill_reasons'));self.assertEqual(len(self.api.orders),0)
 def test_missing_fill_evidence_does_not_zero_fill(self):
  self.api.bad_fill_evidence=True
  with self.assertRaises(RuntimeError):self.buy()
  self.assertEqual(self.s.quantity(),0);self.assertEqual(self.s.pending()[0]['status'],'SENT')
 def test_rebate_signed_not_absolute_fee(self):
  self.api.negative_fee=True;cid=self.buy();self.assertLess(self.s.order(cid)['fee'],0);self.assertGreater(self.api.equity,10000.)
 def test_partial_canceled_entry_fallback_protection(self):
  self.api.fill_fraction=.5;self.buy('S1',.002);self.assertAlmostEqual(self.s.position('S1')['qty'],.001);self.e.p.assert_covered()
 def test_unknown_fallback_never_reposts(self):
  self.buy('S1');row=self.s.active_algos('S1')[0];self.api.algos[row['cid']]['state']='canceled';self.e.p.poll();self.api.timeout_before_accept=True
  with self.assertRaises(RuntimeError):self.e.p.emergency_cover('S1',70000.)
  count=len(self.api.posts)
  with self.assertRaises(RuntimeError):self.e.p.emergency_cover('S1',70000.)
  self.assertEqual(len(self.api.posts),count)
 def test_cannot_reverse_leg(self):
  cid=self.buy();snap=self.b.query_order(cid=cid);snap['filled']=.002
  with self.assertRaises(RuntimeError):self.s.update(cid,snap)
 def test_repeated_snapshot_idempotent(self):
  cid=self.buy();self.b.recover_order(self.s,cid);self.b.recover_order(self.s,cid);self.assertAlmostEqual(self.s.quantity(),.001)
 def test_foreign_quantity_never_adopted(self):
  self.api.qty=.001
  with self.assertRaises(RuntimeError):self.e.aligned_account()
 def test_foreign_pending_blocks(self):
  self.api.orders['foreign']={'state':'live','clOrdId':'foreign','ordId':'foreign'}
  with self.assertRaises(RuntimeError):self.e.owned_pending()
 def test_legacy_drawdown_kill_persists_restart(self):
  self.buy();guard(self.s,self.b.account(),80000.);self.api.equity=7000.;self.s.kill('drawdown_25pct');r=guard(self.s,self.b.account(),80000.);self.assertTrue(r['killed']);self.assertEqual(self.s.meta('kill_reasons'),['drawdown_25pct']);path=self.root/'live.sqlite';self.s.close();self.s=Store(path,'demo');self.assertEqual(self.s.meta('kill_reasons'),['drawdown_25pct'])
 def test_kill_flatten_all_three(self):
  for leg in ('Core','S1','S2'):self.buy(leg)
  self.s.kill('test risk');self.e.flatten();self.assertAlmostEqual(self.api.qty,0);self.assertEqual(self.s.quantity(),0);self.assertFalse(self.s.active_algos())
 def test_read_only_never_places(self):
  self.api.allow_mutation=False;r=self.e.cycle(None);self.assertFalse(self.api.posts);self.assertEqual(r['origin'],'simulated_test')
 def test_identity_demo_live_state_rejected(self):
  with self.assertRaises(RuntimeError):Store(self.root/'live.sqlite','live')
 def test_journal_tampering_rejected(self):
  self.buy()
  with self.s.db:self.s.db.execute("UPDATE journal SET payload='{}' WHERE seq=1")
  with self.assertRaises(RuntimeError):self.s.verify()
 def test_actual_cap_blocks_increase(self):
  self.api.equity=20.;self.buy(qty=.001);self.assertLessEqual(self.api.qty*self.api.mark/self.api.equity,3.00000001)
 def test_buy_under_kill_blocked(self):
  self.s.kill('test')
  with self.assertRaises(RuntimeError):self.buy()
 def test_orders_do_not_use_historical_equity(self):
  self.api.equity=100.;self.buy(qty=.001);self.assertLessEqual(self.api.qty*self.api.mark,350.)
 def test_plan_payload_collision_rejected(self):
  cid=self.buy();r=self.s.order(cid)
  with self.assertRaises(RuntimeError):self.s.reserve(cid,'Core','buy',.001,{'different':True},json.loads(r['intent']))
class PreflightFaults(Base):
 def test_good_preflight_read_only(self):
  self.api.allow_mutation=False;b,r=preflight(self.api,self.cfg);self.assertTrue(r['read_only']);self.assertFalse(self.api.posts);self.assertEqual(r['origin'],'simulated_test')
 def test_clock_drift(self):
  self.api.clock_offset=30
  with self.assertRaises(RuntimeError):preflight(self.api,self.cfg)
 def test_wrong_position_mode(self):
  self.api.pos_mode='long_short_mode'
  with self.assertRaises(RuntimeError):preflight(self.api,self.cfg)
 def test_wrong_leverage(self):
  self.api.lever='10'
  with self.assertRaises(RuntimeError):preflight(self.api,self.cfg)
 def test_withdraw_key_blocked(self):
  self.api.perm='read_only,trade,withdraw'
  with self.assertRaises(RuntimeError):preflight(self.api,self.cfg)
 def test_wrong_capital(self):
  self.api.equity=20000
  with self.assertRaises(RuntimeError):preflight(self.api,self.cfg)
 def test_existing_position(self):
  self.api.qty=.001
  with self.assertRaises(RuntimeError):preflight(self.api,self.cfg)
 def test_non_usdt_collateral(self):
  self.api.assets=[{'ccy':'ETH','eq':'1','eqUsd':'1'}]
  with self.assertRaises(RuntimeError):preflight(self.api,self.cfg)
 def test_untradeable_dust_ignored(self):
  # Actual OKX dust measured 2026-10-08 on the dedicated account.
  self.api.allow_mutation=False
  self.api.assets=[{'ccy':'XRP','eq':'0.00088632','eqUsd':'0.001244304648'},{'ccy':'SHIB','eq':'0.5616','eqUsd':'0.0000030416256'}]
  b,r=preflight(self.api,self.cfg);self.assertTrue(r['read_only']);self.assertEqual(r['pending_normal_count'],0);self.assertEqual(r['pending_algo_count'],0)
 def test_dust_without_usd_valuation_fails_closed(self):
  self.api.assets=[{'ccy':'ETH','eq':'1'}]
  with self.assertRaises(RuntimeError):preflight(self.api,self.cfg)
 def test_usd_threshold_boundary(self):
  self.api.assets=[{'ccy':'BTC','eq':'0.00001','eqUsd':'0.99'}];preflight(self.api,self.cfg)
  self.api.assets=[{'ccy':'BTC','eq':'0.00001','eqUsd':'1.0'}]
  with self.assertRaises(RuntimeError):preflight(self.api,self.cfg)
 def test_foreign_inst(self):
  self.api.foreign=[{'instId':'ETH-USDT-SWAP','pos':'1','posSide':'net','mgnMode':'cross'}]
  with self.assertRaises(RuntimeError):preflight(self.api,self.cfg)
class TransportTests(unittest.TestCase):
 def test_hmac_exact_path_body(self):
  expected=base64.b64encode(hmac.new(b'test',b'2026GET/api/v5/account/balance?ccy=USDT',hashlib.sha256).digest()).decode();self.assertEqual(signature('test','2026','GET','/api/v5/account/balance?ccy=USDT'),expected)
 def test_credentials_redacted(self):self.assertNotIn('secret_value',repr(Credentials('key_value','secret_value','pass_value')))
 def test_no_mutation_default(self):
  c=Client(credentials=Credentials('test','test','test'))
  with self.assertRaises(PermissionError):c.post('/trade/order',{})
 def test_no_host_exfiltration(self):
  with self.assertRaises(ValueError):Client(base='https://example.org',credentials=Credentials('test','test','test'))
 def test_no_transfer_endpoint(self):
  c=Client(credentials=Credentials('test','test','test'),allow_mutation=True)
  with self.assertRaises(PermissionError):c.post('/asset/transfer',{})
 def test_demo_header_sign_and_query(self):
  class Resp:
   status_code=200
   def json(self):return {'code':'0','data':[]}
  class Session:
   def request(self,*a,**k):self.args=a;self.kw=k;return Resp()
  s=Session();c=Client(credentials=Credentials('test','test','test'),session=s);c.get('/account/balance',ccy='USDT');self.assertIn('?ccy=USDT',s.args[1]);self.assertEqual(s.kw['headers']['x-simulated-trading'],'1');self.assertFalse(s.kw['allow_redirects']);self.assertFalse(c.real_transport)
 def test_mutation_not_retried(self):
  class Session:
   count=0
   def request(self,*a,**k):self.count+=1;raise requests.Timeout('secret must not leak')
  s=Session();c=Client(credentials=Credentials('test','test','test'),allow_mutation=True,session=s)
  with self.assertRaises(TimeoutError) as e:c.post('/trade/order',{})
  self.assertEqual(s.count,1);self.assertNotIn('secret',str(e.exception))
 def test_http_redirect_rejected(self):
  class Session:
   def request(self,*a,**k):return type('Resp',(),{'status_code':302})()
  c=Client(credentials=Credentials('test','test','test'),session=Session())
  with self.assertRaises(APIError):c.get('/account/config')
class UnitTests(unittest.TestCase):
 def test_contract_units(self):
  i=Instrument(SPEC);self.assertEqual(i.sz(.00015),'0.01');self.assertAlmostEqual(i.base('.01'),.0001)
 def test_inverse_blocked(self):
  with self.assertRaises(ValueError):Instrument(dict(SPEC,ctType='inverse'))
 def test_below_minimum(self):self.assertEqual(Instrument(SPEC).contracts(.00001),0)
 def test_price_tick(self):self.assertEqual(Instrument(SPEC).price(70000.15),'70000.1')
 def test_signal_stale(self):self.assertFalse(signal_fresh({'generated_at_utc':iso()}))
 def test_atomic_output(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'x.json';atomic(p,{'test':1});self.assertEqual(json.loads(p.read_text()),{'test':1});self.assertEqual(p.stat().st_mode&0o777,0o600)
if __name__=='__main__':unittest.main()
