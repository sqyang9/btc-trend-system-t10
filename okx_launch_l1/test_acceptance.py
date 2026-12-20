"""Additional launch failures and true cycle tests; synthetic fixtures, never real evidence."""
import unittest,json,datetime,tempfile,hashlib,os
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from .test_faults import Base,FakeAPI,SPEC
from .common import utc,iso,atomic,sha,ROOT,VARIANT,REVISION,Instrument
from .broker import preflight
from .engine import guard
from .signals import parameters
from .data import refresh
from .soak import measure
class CycleTests(Base):
 def signal(self,core=1.,candidate=False):
  now=utc();floor=now.replace(hour=now.hour//4*4,minute=0,second=0,microsecond=0)
  return {'variant':VARIANT,'revision':REVISION,'signal_at':str(floor),'generated_at_utc':iso(),'data_close_at':iso(),'quality':{'valid':True},'core_target':core,'phase_multiplier':1.,'parameter_sha256':hashlib.sha256(json.dumps(parameters(),sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest(),'position_origins':{k:json.loads(self.s.position(k)['metadata']).get('origin_cid') for k in ('S1','S2')},'sleeves':{k:{'entry_candidate':candidate,'atr_scale':.5,'initial_stop':70000.,'trailing_stop':None,'entry_atr':1000.,'signal_bar_open':str(floor-datetime.timedelta(hours=4))} for k in ('S1','S2')}}
 def near_close(self):
  sig=self.signal()
  t=datetime.datetime.fromisoformat(sig['signal_at'])+datetime.timedelta(seconds=30)
  sig['generated_at_utc']=sig['data_close_at']=str(t)
  with patch('okx_launch_l1.engine.utc',return_value=t):return self.e.cycle(sig)
 def test_actual_equity_cycle_repeat_no_orders(self):
  self.api.equity=900.;r=self.near_close();self.assertIsNone(r['error']);self.assertAlmostEqual(self.s.position('Core')['qty'],.0112);n=len(self.api.orders);self.e.cycle(self.signal());self.assertEqual(len(self.api.orders),n)
 def test_three_legs_then_repeat_and_native_child(self):
  self.api.equity=900.;sig=self.signal(candidate=True)
  t=datetime.datetime.fromisoformat(sig['signal_at'])+datetime.timedelta(seconds=30);sig['generated_at_utc']=sig['data_close_at']=str(t)
  with patch('okx_launch_l1.engine.utc',return_value=t):
   result=self.e.cycle(sig)
  self.assertIsNone(result['error']);self.assertGreater(self.s.position('S1')['qty'],0);self.assertGreater(self.s.position('S2')['qty'],0);self.e.p.assert_covered();n=len(self.api.orders)
  sig['position_origins']={k:json.loads(self.s.position(k)['metadata']).get('origin_cid') for k in ('S1','S2')}
  with patch('okx_launch_l1.engine.utc',return_value=t):self.e.cycle(sig)
  self.assertEqual(len(self.api.orders),n)
  core=self.s.position('Core')['qty'];
  for row in self.s.active_algos('S2'):self.api.trigger(row['cid'])
  self.e.p.poll();self.assertAlmostEqual(self.s.position('Core')['qty'],core);self.assertEqual(self.s.position('S2')['qty'],0)
 def test_flat_reentry_resizes_with_current_equity(self):
  self.api.equity=900.;self.near_close();self.e.submit('Core','sell',self.s.quantity(),'flat',999);self.api.equity=800.
  sig=self.signal();sig['signal_at']=str(datetime.datetime.fromisoformat(sig['signal_at'])+datetime.timedelta(hours=24))
  t=datetime.datetime.fromisoformat(sig['signal_at'])+datetime.timedelta(seconds=30);sig['generated_at_utc']=sig['data_close_at']=str(t)
  with patch('okx_launch_l1.engine.utc',return_value=t):r=self.e.cycle(sig)
  self.assertIsNone(r['error']);self.assertFalse(r['risk']['killed']);self.assertAlmostEqual(self.s.position('Core')['qty']*self.api.mark,800.,delta=8.)
 def test_new_cohort_core_one_x_current_balance(self):
  self.api.equity=600.;self.near_close();self.assertAlmostEqual(self.s.position('Core')['qty']*self.api.mark,600.,delta=8.)
 def test_stale_blocks_entry(self):
  sig=self.signal();sig['generated_at_utc']=str(utc()-datetime.timedelta(hours=1));self.e.cycle(sig);self.assertFalse(self.api.orders)
 def test_changed_parameter_identity_kills(self):
  sig=self.signal();sig['parameter_sha256']='bad';r=self.e.cycle(sig);self.assertTrue(r['risk']['killed']);self.assertFalse(self.api.orders)
 def test_external_transfer_bill_is_seen(self):
  self.api.bills=[{'billId':'b1','ts':str(int(utc().timestamp()*1000)+1),'type':'1','instType':'','ccy':'USDT'}];self.e.cycle(self.signal());self.assertTrue(self.s.meta('kill_reasons'));self.assertFalse(self.api.orders)
 def test_explicitly_unprotected_owned_sleeve_can_flatten(self):
  self.buy('S1');row=self.s.active_algos('S1')[0];self.api.algos[row['cid']]['state']='canceled';self.e.p.poll();self.s.kill('protection lost');self.e.flatten();self.assertEqual(self.s.quantity(),0);self.assertEqual(self.api.qty,0)
 def test_unknown_protection_blocks_double_fallback(self):
  self.api.fail_stop=True
  with self.assertRaises(RuntimeError):self.buy('S2')
  self.assertFalse([x for x in self.api.posts if x[0]=='/trade/order-algo'])
 def test_non_reduce_only_protection_is_not_accepted(self):
  self.buy('S1');row=self.s.active_algos('S1')[0];self.api.algos[row['cid']]['reduceOnly']='false'
  with self.assertRaises(RuntimeError):self.e.p.poll()
 def test_sleeve_send_rechecks_entry_window(self):
  state={'entry_atr':1000.,'initial_stop':70000.,'entry_bar_open':str(utc()-datetime.timedelta(minutes=6))}
  cid=self.e.submit('S1','buy',.001,'late',0,state,70000.);self.assertIsNone(cid);self.assertFalse(self.api.orders)
 def test_long_downtime_bill_gap_not_zeroed(self):
  with self.s.db:self.s.set('last_bills_at',utc().timestamp()-7*86400)
  with self.assertRaises(RuntimeError):self.e.record_bills()
 def test_cost_revision_without_qty_is_rejected(self):
  cid=self.buy();snap=self.b.query_order(cid);snap['cost']+=1
  with self.assertRaises(RuntimeError):self.s.update(cid,snap)
 def test_group_fee_is_matched(self):
  old=self.api.get
  def get(path,**kw):
   if path=='/public/instruments':return [{**SPEC,'groupId':'4'}]
   if path=='/account/trade-fee':return [{'feeGroup':[{'groupId':'1','taker':'-0.2','maker':'-0.1'},{'groupId':'4','taker':'-0.0005','maker':'0.0001'}]}]
   return old(path,**kw)
  self.api.get=get;_,r=preflight(self.api,self.cfg);self.assertEqual(r['taker_rate_signed'],-.0005);self.assertEqual(r['maker_rate_signed'],.0001)
 def test_coin_margined_fee_not_usdt_fallback(self):
  old=self.api.get;self.api.get=lambda path,**kw:[{'taker':'-0.0001','maker':'-0.0001'}] if path=='/account/trade-fee' else old(path,**kw)
  with self.assertRaises(ValueError):preflight(self.api,self.cfg)
 def test_contract_precision_drift_blocked(self):
  old=self.api.get;self.api.get=lambda path,**kw:[{**SPEC,'ctVal':'0.1'}] if path=='/public/instruments' else old(path,**kw)
  with self.assertRaises(RuntimeError):preflight(self.api,self.cfg)
class SignalSafety(unittest.TestCase):
 def rollover(self):
  floor=utc().replace(hour=utc().hour//4*4,minute=0,second=0,microsecond=0);t=floor+datetime.timedelta(seconds=30)
  return t,{'variant':VARIANT,'revision':REVISION,'quality':{'valid':True},'signal_at':str(floor-datetime.timedelta(hours=4)),'generated_at_utc':str(floor-datetime.timedelta(minutes=5)),'data_close_at':str(floor-datetime.timedelta(minutes=5))}
 def test_normal_rollover_operational_but_cannot_trade(self):
  from .engine import signal_operational,signal_fresh
  t,sig=self.rollover();self.assertTrue(signal_operational(sig,t));self.assertFalse(signal_fresh(sig,t))
 def test_rollover_wait_bounded(self):
  from .engine import signal_operational
  t,sig=self.rollover();self.assertFalse(signal_operational(sig,t+datetime.timedelta(seconds=121)))
 def test_rollover_cannot_hide_old_data(self):
  from .engine import signal_operational
  t,sig=self.rollover();sig['data_close_at']=str(t-datetime.timedelta(minutes=11));self.assertFalse(signal_operational(sig,t))

 def test_documented_regional_hosts_supported(self):
  from .api import Client
  for host in ('https://www.okx.com','https://us.okx.com','https://eea.okx.com'):self.assertEqual(Client(base=host).base,host)
  with self.assertRaises(ValueError):Client(base='https://us.okx.com.attacker.invalid')
 def test_completed_correction_invalidates_cache(self):
  from .signals import feature_fingerprint
  df=pd.DataFrame({'timestamp':pd.date_range('2026-10-01T07:55:00Z',periods=2,freq='5min'),'volume':[1.,1.]});close=pd.Timestamp('2026-10-01T08:00:00Z');before=feature_fingerprint(df,close);df.loc[0,'volume']=2.;self.assertNotEqual(feature_fingerprint(df,close),before)
 def test_forming_append_does_not_change_completed_cache(self):
  from .signals import feature_fingerprint
  df=pd.DataFrame({'timestamp':pd.date_range('2026-10-01T07:55:00Z',periods=2,freq='5min'),'volume':[1.,1.]});close=pd.Timestamp('2026-10-01T08:00:00Z');before=feature_fingerprint(df,close);df.loc[1,'volume']=2.;self.assertEqual(feature_fingerprint(df,close),before)
 def test_live_native_probe_rejected_before_network(self):
  from .stop_probe import run
  api=FakeAPI();api.environment='live'
  with self.assertRaises(PermissionError):run(api,{'environment':'live'},{})
class CloudTests(unittest.TestCase):
 def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
 def tearDown(self):self.tmp.cleanup()
 def observations(self,span=86400,origin='actual_exchange',gap=30,healthy=True):
  now=utc();rows=[]
  for sec in range(0,span+1,gap):rows.append({'at':str(now-datetime.timedelta(seconds=span-sec)),'origin':origin,'environment':'demo','source_contract_sha256':'s','healthy':healthy})
  (self.root/'observations.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows));return now
 def test_true24h_window_logic(self):self.assertTrue(measure(self.root,'s',now=self.observations())['passed'])
 def test_short_run_not24h(self):self.assertFalse(measure(self.root,'s',now=self.observations(span=3600))['passed'])
 def test_mock_not_actual(self):self.assertFalse(measure(self.root,'s',now=self.observations(origin='simulated_test'))['passed'])
 def test_gap_fails(self):self.assertFalse(measure(self.root,'s',now=self.observations(gap=300))['passed'])
 def test_killed_fails(self):self.assertFalse(measure(self.root,'s',now=self.observations(healthy=False))['passed'])
 def test_wrong_source_fails(self):self.assertFalse(measure(self.root,'other',now=self.observations())['passed'])
 def test_private_file_explicit_permissions(self):
  from .credential_file import load
  path=self.root/'key.env';path.write_text('OKX_API_KEY=fixture\nOKX_API_SECRET=fixture\nOKX_API_PASSPHRASE=fixture\n');path.chmod(0o644)
  with self.assertRaises(PermissionError):load(path)
 def test_symlink_credential_rejected(self):
  from .credential_file import load
  path=self.root/'key.env';path.write_text('');path.chmod(0o600);link=self.root/'link';link.symlink_to(path)
  with self.assertRaises(ValueError):load(link)
 def test_data_failure_retains_approved_seed(self):
  seed=ROOT/'project_governance/evidence/CHG-20261001-026/canonical_data/btc_usdt_swap_5m.csv'
  # No fixture needs bundled audit evidence: generate a contiguous181-day feed.
  now=pd.Timestamp('2026-10-01T08:05:00Z');idx=pd.date_range(end=now-pd.Timedelta(minutes=5),periods=181*288,freq='5min');df=pd.DataFrame({'timestamp':idx,'open':100.,'high':101.,'low':99.,'close':100.,'volume':1.});dest=self.root/'btc_usdt_swap_5m.csv';df.to_csv(dest,index=False);before=sha(dest)
  class Bad:
   def get(self,*a,**kw):return []
  with self.assertRaises(RuntimeError):refresh(Bad(),self.root,self.root/'state',now=now)
  self.assertEqual(sha(dest),before)
if __name__=='__main__':unittest.main()
