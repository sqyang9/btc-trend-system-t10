
from unittest.mock import patch
from .test_faults import Base
from .broker import preflight
from .api import ReadUnavailable, APIError
from . import engine as E
from .common import iso, utc
import json, datetime

class Exit(Base):
 def test_dust_restart_and_bills(self):
  self.buy();self.buy('S1');self.s.kill('stop');self.api.assets=[dict(ccy='XYZ',eqUsd='1')]
  with self.s.db:self.s.set('last_bills_at',1)
  with patch.object(self.e,'record_bills',side_effect=AssertionError),patch.object(self.b,'quote',side_effect=ReadUnavailable('50011')):
   r=self.e.cycle()
  self.assertAlmostEqual(self.api.qty,0)
  self.assertIn('FLAT_CONFIRMED',r['actions'])
  self.assertTrue(all(b['reduceOnly'] for p,b in self.api.posts if p=='/trade/order' and b['side']=='sell'))
  preflight(self.api,self.cfg,False,self.s)
 def test_foreign_surplus_not_adopted(self):
  self.buy();self.s.kill('stop');self.api.qty+=.001
  r=self.e.cycle();self.assertAlmostEqual(self.api.qty,.001);self.assertNotIn('FLAT_CONFIRMED',r['actions'])
 def test_shortfall_is_not_fake_fill(self):
  self.buy();self.s.kill('stop');self.api.qty=.0006
  r=self.e.cycle();self.assertAlmostEqual(self.api.qty,0);self.assertAlmostEqual(self.s.quantity(),.0004)
  self.assertNotIn('FLAT_CONFIRMED',r['actions'])
 def test_snapshot_io_failure(self):
  self.buy();self.s.kill('stop')
  with patch.object(self.e,'write_carry_over',side_effect=OSError):self.e.cycle()
  self.assertAlmostEqual(self.api.qty,0)
 def test_conflicting_pending(self):
  self.buy();self.s.kill('stop');self.api.orders['z']=dict(instId='BTC-USDT-SWAP',state='live',clOrdId='foreign')
  self.e.cycle();self.assertAlmostEqual(self.api.qty,.001)
 def test_readonly(self):
  self.buy();self.s.kill('stop');self.api.allow_mutation=False
  self.e.cycle();self.assertAlmostEqual(self.api.qty,.001)



class Bills(Base):
 def test_bound(self):
  self.buy()
  with patch.object(self.e,'record_bills',side_effect=ReadUnavailable('50011')),patch.object(E,'READ_DEFER_LIMIT',3):
   for n in (1,2,3):
    r=self.e.cycle()
    self.assertEqual(self.s.meta('read_deferrals'),n);self.assertEqual(r['risk']['killed'],n==3)
   self.assertIn('FLAT_CONFIRMED',self.e.cycle()['actions'])
 def test_counter_resets(self):
  with patch.object(self.e,'record_bills',side_effect=ReadUnavailable('50011')):self.e.cycle()
  self.e.cycle();self.assertEqual(self.s.meta('read_deferrals'),0)



class Outcomes(Base):
 def test_lost_business_reply(self):
  orig=self.api.post
  def lost(path,body):
   orig(path,body);raise APIError('50004')
  with patch.object(self.api,'post',lost):cid=self.buy()
  self.assertEqual(self.s.order(cid)['status'],'FILLED');self.assertEqual(len(self.api.orders),1)
 def test_verified_reject(self):
  self.buy()
  with patch.object(self.api,'post',side_effect=APIError('51008')),self.assertRaises(E.OrderRejected):self.buy('S1')
  self.e.cycle()
  self.assertFalse(self.s.meta('kill_reasons'));self.assertFalse(self.s.pending());self.assertAlmostEqual(self.api.qty,.001)
 def test_unknown_quarantine_and_late_ack(self):
  self.buy();self.api.timeout_before_accept=True
  with patch('time.sleep'),self.assertRaises(RuntimeError):self.buy()
  self.api.timeout_before_accept=False
  for _ in range(3):self.e.cycle()
  row=self.s.pending()[0];self.assertEqual(row['status'],'REVIEW');self.assertAlmostEqual(self.api.qty,0)
  self.assertEqual(len(self.api.orders),2)
  self.api.post('/trade/order',json.loads(row['body']))
  self.e.cycle()
  self.assertFalse(self.s.pending());self.assertAlmostEqual(self.api.qty,0)
 def test_orphan(self):
  self.s.reserve('orphan','Core','buy',.001,{},{});self.b.recover(self.s)
  self.assertFalse(self.s.pending());self.assertFalse(self.api.posts)



class Stops(Base):
 def setup_stop(self,state):
  self.buy('S1',.002);cid=self.s.active_algos('S1')[0]['cid']
  self.api.algos[cid]['state']=state
  return cid
 def test_pause(self):
  self.setup_stop('pause');r=self.e.cycle();self.assertFalse(r['risk']['killed']);self.e.p.assert_covered()
 def test_failure(self):
  self.setup_stop('order_failed');self.e.cycle();self.e.p.assert_covered()
  self.assertEqual(len([p for p,b in self.api.posts if p=='/trade/order-algo']),1)
 def test_partial(self):
  cid=self.setup_stop('live');a=self.api.algos[cid];a['sz']='0.1'
  self.api.trigger(cid);a.update(sz='0.2',state='partially_effective')
  self.e.cycle();self.e.cycle();self.assertAlmostEqual(self.s.quantity(),.001);self.e.p.assert_covered()
 def test_missing_not_counted(self):
  cid=self.setup_stop('live');del self.api.algos[cid]
  r=self.e.cycle();self.assertIn('PROTECTION_REVIEW',r['actions']);self.assertEqual(self.e.p.covered('S1'),0)
 def test_reject_preserves_protection(self):
  self.setup_stop('live')
  with patch.object(self.api,'post',side_effect=APIError('51008')),self.assertRaises(E.OrderRejected):
   self.e.submit('S1','sell',.002,'sell',0)
  self.e.p.assert_covered()
 def test_amend_failure_no_kill(self):
  self.setup_stop('live');self.api.amend_ack_only=True
  with self.assertRaises(E.ProtectionPending):self.e.p.tighten('S1',71000)
  self.e.p.assert_covered()



 def test_restore_does_not_loosen(self):
  cid=self.setup_stop('live');self.e.p.tighten('S1',71500)
  self.api.algos[cid]['state']='pause'
  self.e.cycle();self.assertEqual(self.s.active_algos('S1')[0]['stop'],71500)



from . import cli
from . import test_acceptance as fixtures
class Pause(Base):
 signal=fixtures.CycleTests.signal
 def test_pause_trim(self):
  self.buy();self.api.equity=80/3.05
  with self.s.db:self.s.set('entry_enabled',False)
  self.e.cycle();self.assertLess(self.api.qty,.001)
 def test_exit_and_explicit_resume(self):
  self.buy();state=self.root/'state';cli.control(state);cli.apply_control(state,self.e,None)
  self.e.cycle(self.signal(0));self.assertAlmostEqual(self.api.qty,0)
  sig=self.signal();r=self.e.cycle(sig);self.assertAlmostEqual(self.api.qty,0)
  with self.s.db:self.s.set('armed_once',True)
  cli.control(state,True);cli.control(state);cli.apply_control(state,self.e,sig,r)
  self.assertTrue(self.e.paused())
  cli.control(state,True);cli.apply_control(state,self.e,sig,r);self.assertFalse(self.e.paused())
 def test_paused_tighten_no_increase(self):
  self.buy('S1');sig=self.signal();sig['sleeves']['S1']['trailing_stop']=71500
  cli.control(self.root/'state');self.e.cycle(sig)
  self.assertEqual(self.s.active_algos()[0]['stop'],71500);self.assertAlmostEqual(self.api.qty,.001)
 def test_no_kill_reset(self):
  self.buy();self.s.kill('risk');state=self.root/'state'
  with self.s.db:self.s.set('armed_once',True)
  cli.control(state);cli.control(state,True);sig=self.signal()
  cli.apply_control(state,self.e,sig,self.e.cycle(sig));self.assertTrue(self.e.paused())



class EntryWindow(Base):
 signal=fixtures.CycleTests.signal
 def at(self,seconds,target):
  sig=self.signal(target)
  t=datetime.datetime.fromisoformat(sig['signal_at'])+datetime.timedelta(seconds=seconds)
  sig['generated_at_utc']=sig['data_close_at']=str(t)
  with patch.object(E,'utc',return_value=t):return self.e.cycle(sig)
 def test_late_blocks_new_and_existing(self):
  self.buy();self.buy('S1');r=self.at(301,1)
  self.assertIn('Core_ENTRY_WINDOW_CLOSED',r['actions']);self.assertAlmostEqual(self.api.qty,.002)
 def test_late_still_exits(self):
  self.buy();self.at(14399,0);self.assertAlmostEqual(self.api.qty,0)
 def test_boundary(self):
  self.api.equity=900;self.at(300,1);self.assertGreater(self.api.qty,0)
 def test_submit_recheck(self):
  self.assertIsNone(self.e.submit('Core','buy',.001,'late',0,{'entry_bar_open':str(utc()-datetime.timedelta(seconds=301))}))



from .api import AuthorizationFault
class Recheck(Base):
 def setUp(self):
  super().setUp()
  _,r=preflight(self.api,self.cfg,False,self.s)
  with self.s.db:self.s.set('account_binding',r['account_binding'])
 def test_drift_at_runtime(self):
  self.b.runtime_check(self.cfg,self.s)
  self.api.clock_offset=100
  with patch('time.monotonic',return_value=self.b.next_check+1),self.assertRaises(AuthorizationFault):self.b.runtime_check(self.cfg,self.s)
 def test_leverage_and_permissions(self):
  self.api.lever='2'
  with self.assertRaises(AuthorizationFault):self.b.runtime_check(self.cfg,self.s)
  self.api.lever='3';self.api.perm='trade,withdraw'
  with self.assertRaises(AuthorizationFault):self.b.runtime_check(self.cfg,self.s)
 def test_auth_blocks_without_defer(self):
  with patch.object(self.e,'owned_pending',side_effect=AuthorizationFault('50113')):r=self.e.cycle()
  self.assertTrue(self.e.paused());self.assertFalse(r['risk']['killed']);self.assertFalse(self.s.meta('read_deferrals'))
 def test_transport(self):
  from .test_t4_fixes import _Resp,ApiTransportClassification
  for code in (401,403,200):
   c=ApiTransportClassification().client([_Resp(code,{'code':'50113','data':[]})])
   with self.assertRaises(AuthorizationFault):c.get('/account/config')
   self.assertEqual(c.session.calls,1)



class MarkPrice(Base):
 def test_venue_fields(self):
  self.buy();get=self.api.get
  def venue(path,**args):
   rows=get(path,**args)
   if path=='/account/positions' and rows:rows[0].update(markPx='100000',liqPx='73000')
   return rows
  with patch.object(self.api,'get',venue):
   r=self.e.cycle()['risk']
   self.assertEqual(r['risk_price'],100000);self.assertAlmostEqual(r['liquidation_distance_pct'],27)
   self.api.equity=100/3.05;self.e.cycle()
   self.assertAlmostEqual(self.api.qty,.0009)
 def test_mark_kill(self):
  self.buy()
  r=E.guard(self.s,dict(base_qty=.001,equity=30.,mark_px=100000.),80000.)
  self.assertTrue(r['killed']);self.assertIsNone(r['liquidation_distance_pct'])



class PriceProtection(Base):
 def test_buy_cap(self):
  self.buy('S1',.01);body=self.api.posts[0][1]
  self.assertEqual(body['ordType'],'ioc')
  self.assertLessEqual(float(body['px']),80080);self.assertLessEqual(float(body['sz'])*.01*float(body['px']),350)
  self.e.p.assert_covered()
  self.api.mark=80100;self.assertIsNone(self.buy('S1'))
  self.s.kill('test');self.e.cycle()
  sell=[b for p,b in self.api.posts if p=='/trade/order' and b['side']=='sell'][0]
  self.assertTrue(sell['reduceOnly']);self.assertEqual(sell['ordType'],'market')
 def test_no_zero_fill_loop(self):
  self.api.fill_fraction=0
  with patch('time.sleep'):
   for _ in range(2):fixtures.CycleTests.near_close(self)
  self.assertEqual(len(self.api.orders),1);self.assertFalse(self.s.meta('kill_reasons'))
 signal=fixtures.CycleTests.signal



class Seed(Base):
 def test_old_gap(self):
  from reproduce import synthetic_candles
  from .signals import load
  from runtime_v2.data_quality import inspect_bars
  bars=synthetic_candles().drop(index=10)
  now=bars.timestamp.iloc[-1]+datetime.timedelta(minutes=5)
  self.assertTrue(inspect_bars(bars,5,now=now)['valid'])
  bars.to_csv(self.root/'btc_usdt_swap_5m.csv',index=False)
  with self.assertRaisesRegex(RuntimeError,'gap_in_window'):load(self.root,now)



from .watchdog import inspect
from .common import atomic
class Monitor(Base):
 def test_stale_dead_disk(self):
  state=self.root/'state'
  self.assertIn('STATUS_MISSING_OR_INVALID',inspect(state)['alarms'])
  self.buy()
  sig=fixtures.CycleTests.signal(self);atomic(state/'signal.json',sig)
  with patch('shutil.disk_usage') as disk:
   disk.return_value.free=0;disk.return_value.total=100
   alarms=inspect(state,utc()+datetime.timedelta(seconds=700))['alarms']
  for code in ('LOW_DISK','HEARTBEAT_LOST','STALE_SIGNAL'):self.assertIn(code,alarms)
 def test_persistent_pause_without_forced_liquidation(self):
  self.buy();self.e.cycle()
  with self.s.db:self.s.set('stale_since',utc().timestamp()-901)
  self.e.cycle();self.e.cycle(fixtures.CycleTests.signal(self))
  self.assertTrue(self.e.paused());self.assertAlmostEqual(self.api.qty,.001)
 def test_bad_signal_and_kill(self):
  self.buy();state=self.root/'state';(state/'signal.json').write_text('{')
  self.s.kill('stop');self.e.cycle(cli.read_signal(state))
  self.assertAlmostEqual(self.api.qty,0)
  result=inspect(state)
  self.assertIn('PERSISTENT_KILL',result['alarms']);self.assertNotIn('equity',json.dumps(result))



class Retention(Base):
 def test_bound(self):
  from .retention import append_line,recent_lines,rotate_updates
  p=self.root/'events.jsonl'
  for i in range(8):append_line(p,str(i),limit=1)
  self.assertEqual([int(x) for x in recent_lines(p)],list(range(3,8)))
  for i in range(4):
   d=self.root/('20261220T00000000000%dZ'%i);d.mkdir()
   for name in ['publication.json','confirmed_response.json']: (d/name).touch()
   if i:(d/'.rotatable').touch()
  rotate_updates(self.root,keep=1)
  self.assertEqual(len(list(self.root.glob('*Z'))),2)
  self.assertTrue((self.root/'20261220T000000000000Z').exists())



class Backup(Base):
 def test_backup_readback(self):
  from .backup import snapshot
  from .store import Store
  from .common import sha
  self.buy();self.s.kill('test')
  target=snapshot(self.root,'demo','source')
  self.assertEqual(sha(target),json.loads(target.with_suffix('.json').read_text())['sha256'])
  other=Store(target,'demo')
  try:
   self.assertEqual(self.s.verify(),other.verify());self.assertAlmostEqual(other.quantity(),.001)
   self.assertEqual(other.meta('kill_reasons'),['test'])
  finally:other.close()
 def test_missing(self):
  from .backup import require_ledger
  with self.assertRaises(RuntimeError):require_ledger(self.root/'missing')
  self.assertFalse((self.root/'missing').exists())
 def test_bad_chain(self):
  from .backup import snapshot
  with self.s.db:self.s.db.execute("UPDATE journal SET hash='broken'")
  with self.assertRaises(RuntimeError):snapshot(self.root,'demo','source')
  self.assertFalse(list((self.root/'recovery').glob('slot*')))



class LocalDashboard(Base):
 def test_access(self):
  from .status_server import permitted
  h={'Host':'127.0.0.1:8811','Authorization':'fixture'}
  self.assertTrue(permitted(h,8811,b'fixture'))
  for k,v in [('Host','evil.test:8811'),('Origin','http://evil.test'),('Sec-Fetch-Site','cross-site'),('Authorization','')]:
   self.assertFalse(permitted({**h,k:v},8811,b'fixture'))



class Funding(Base):
 def test_cost_sign_and_mark(self):
  from runtime_enhanced.ledger import Account
  a=Account();a.trade_to('Core',.1,80000,utc())
  self.assertAlmostEqual(a.settle_funding(.0001,90000,utc())['cost'],.9)
  self.assertAlmostEqual(a.settle_funding(-.0001,80000,utc())['cost'],-.8)
  self.assertAlmostEqual(a.funding,.1)
 def test_calendar(self):
  import pandas as pd
  from reproduce import read_funding
  p=self.root/'rates.csv';idx=pd.date_range('2026-01-01',periods=3,tz='UTC',freq='8h')
  frame=pd.DataFrame(dict(timestamp=idx,rate=.0001,mark=80000))
  frame.to_csv(p,index=False)
  self.assertEqual(len(read_funding(p,8,idx[0],idx[-1])),3)
  for bad in (frame.drop(index=1),frame.iloc[[0,0,2]],frame.assign(rate=float('nan'))):
   bad.to_csv(p,index=False)
   with self.assertRaises(ValueError):read_funding(p,8,idx[0],idx[-1])



class Anchors(Base):
 def test_add_and_carry_do_not_loosen(self):
  self.buy('S1');self.e.p.tighten('S1',72000);self.buy('S1')
  self.assertEqual([x['stop'] for x in self.s.active_algos('S1')],[72000.,72000.])
  self.e.write_carry_over({'sleeves':{'S1':{'trailing_stop':71000}}})
  self.assertEqual(json.loads((self.root/'state'/'carry_over.json').read_text())['legs'][0]['snapshot_stop'],72000)
 def test_new_origin(self):
  self.buy('S1');self.e.p.tighten('S1',72000);self.e.submit('S1','sell',.001,'exit',1)
  self.buy('S1');self.assertEqual(self.s.active_algos('S1')[0]['stop'],70000)



class AccountContamination(Base):
 def test_foreign_asset_does_not_force_sell(self):
  self.buy();self.api.assets=[{'ccy':'ABC','eqUsd':'1.1'}]
  r=self.e.cycle();self.assertFalse(r['risk']['killed']);self.assertTrue(self.e.paused())
  self.assertAlmostEqual(self.api.qty,.001)
  self.assertIsNone(self.buy());self.api.equity=80/3.05;self.e.cycle()
  self.assertLess(self.api.qty,.001);self.assertGreater(self.api.qty,0)
 def test_unrelated_pending_order(self):
  self.buy();self.s.kill('test')
  self.api.orders['other']=dict(instId='ETH-USDT-SWAP',state='live',clOrdId='other',ordId='otherID')
  self.e.cycle();self.assertAlmostEqual(self.api.qty,0);self.assertEqual(self.api.orders['other']['state'],'live')



class Provenance(Base):
 def test_offline_manifest(self):
  from . import provenance as prov
  self.assertFalse(prov.verify()['execution_allowed'])
  with patch.object(prov,'sha',return_value='changed'),self.assertRaises(RuntimeError):prov.verify()
 def test_private_disabled(self):
  from .api import Client
  with self.assertRaises(PermissionError):Client().get('/account/config')
 def test_report_does_not_read_source(self):
  with patch('okx_launch_l1.provenance.verify',side_effect=AssertionError):
   self.assertFalse(self.e.cycle()['risk']['killed'])

