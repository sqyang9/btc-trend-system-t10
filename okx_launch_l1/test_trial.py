"""Mock-only direct-live authorization faults; no network, keys, orders or live proof."""
import unittest,json,datetime,tempfile,hashlib,fcntl,copy
from pathlib import Path
from contextlib import closing
from unittest.mock import patch
from .trial import validate_scope,validate_preflight,validate_signal,validate_authorization,arm_trial,MODE,WAIVED
from .common import atomic,iso,utc,canonical,VARIANT,REVISION
from .signals import parameters
from .store import Store
from .broker import Broker,MIN_EQUITY_USDT
from .common import Instrument
from .test_faults import FakeAPI,SPEC
class DirectTrial(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.state=Path(self.tmp.name)/'state';self.state.mkdir();self.data=Path(self.tmp.name)/'data';self.data.mkdir()
  self.cfg={'environment':'live','capital_usdt':1000.,'exclusive_account':True,'api_base':'https://www.okx.com','state_dir':str(self.state),'data_dir':str(self.data)}
  self.api=FakeAPI();self.api.environment='live';self.api.allow_mutation=False;self.api.equity=1000.;self.b=Broker(self.api,Instrument(SPEC))
  self.source={'contract_sha256':'MOCK_UNIT_SOURCE_NOT_LIVE_ACCEPTANCE'}
  # A schema fixture for gate testing; preflight is patched, no exchange called.
  self.report={'origin':'actual_exchange','environment':'live','read_only':True,'ready_for_first_onboarding':True,'account':{'equity':1000.,'base_qty':0.},'pending_normal_count':0,'pending_algo_count':0,'account_binding':'MOCK_ONLY_BINDING','taker_rate_signed':-.0006}
  now=utc();floor=now.replace(hour=now.hour//4*4,minute=0,second=0,microsecond=0)
  self.sig={'variant':VARIANT,'revision':REVISION,'quality':{'valid':True},'signal_at':str(floor),'generated_at_utc':iso(),'data_close_at':iso(),'parameter_sha256':hashlib.sha256(canonical(parameters()).encode()).hexdigest()}
  atomic(self.state/'signal.json',self.sig)
 def tearDown(self):self.tmp.cleanup()
 def arm(self):
  with patch('okx_launch_l1.trial.preflight',return_value=(self.b,self.report)) as pre:
   receipt=arm_trial(self.api,self.cfg,self.source);self.assertEqual(pre.call_count,1)
  return receipt
 def store(self):return closing(Store(self.state/'live.sqlite','live'))
 def test_scope_exact1000(self):validate_scope(self.cfg)
 def test_capital_above1000_rejected(self):
  self.cfg['capital_usdt']=1001.
  with self.assertRaises(PermissionError):validate_scope(self.cfg)
 def test_different_lower_capital_rejected(self):
  self.cfg['capital_usdt']=500.
  with self.assertRaises(PermissionError):validate_scope(self.cfg)
 def test_demo_scope_rejected(self):
  self.cfg['environment']='demo'
  with self.assertRaises(PermissionError):validate_scope(self.cfg)
 def test_shared_account_rejected(self):
  self.cfg['exclusive_account']=False
  with self.assertRaises(PermissionError):validate_scope(self.cfg)
 def test_nonfinite_capital_rejected(self):
  self.cfg['capital_usdt']=float('nan')
  with self.assertRaises(ValueError):validate_scope(self.cfg)
 def test_fake_preflight_not_actual(self):
  self.report['origin']='simulated_test'
  with self.assertRaises(PermissionError):validate_preflight(self.report)
 def test_demo_preflight_rejected(self):
  self.report['environment']='demo'
  with self.assertRaises(PermissionError):validate_preflight(self.report)
 def test_mutable_preflight_rejected(self):
  self.report['read_only']=False
  with self.assertRaises(PermissionError):validate_preflight(self.report)
 def test_restart_preflight_cannot_onboard(self):
  self.report['ready_for_first_onboarding']=False
  with self.assertRaises(PermissionError):validate_preflight(self.report)
 def test_actual_equity_slightly_above1000_accepted(self):
  # T4: 旧闸门把任何盈利都判成非法账户，使系统自带的恢复路径
  #（kill 后 create a NEW cohort）在盈利之后永远不可达。
  self.report['account']['equity']=1013.83;validate_preflight(self.report)
 def test_actual_equity_at_twice_capital_rejected(self):
  self.report['account']['equity']=2000.
  with self.assertRaises(PermissionError):validate_preflight(self.report)
 def test_actual_equity_far_above_capital_rejected(self):
  self.report['account']['equity']=10000.
  with self.assertRaises(PermissionError):validate_preflight(self.report)
 def test_actual_equity_below_min_equity_rejected(self):
  self.report['account']['equity']=MIN_EQUITY_USDT-0.01
  with self.assertRaises(PermissionError):validate_preflight(self.report)
 def test_actual_equity_at_min_equity_accepted(self):
  self.report['account']['equity']=MIN_EQUITY_USDT;validate_preflight(self.report)
 def test_below_old1000_tolerance_still_accepted(self):
  # T5: 994.99 在旧的 |eq-cap|<=tol 闸门下被拒，现在只受 min_equity_usdt 约束。
  self.report['account']['equity']=994.99;validate_preflight(self.report)
 def test_live_t5_account_size_can_arm(self):
  # 实测现场：2026-10-15 日亏 3% kill、完全空仓后权益 981.16。
  # 旧闸门要求 >=995 → 只能靠从外部打钱才能重启；T5 明确允许在没有外部资金的情况下复启。
  self.report['account']['equity']=981.16;validate_preflight(self.report)
 def test_small_balance_precision_tolerance(self):
  self.report['account']['equity']=999.5;validate_preflight(self.report)
 def test_initial_position_rejected(self):
  self.report['account']['base_qty']=.001
  with self.assertRaises(PermissionError):validate_preflight(self.report)
 def test_untradeable_dust_is_not_a_position(self):
  # T4: 实测尘埃 9.99999999999994e-05 连 Instrument.contracts() 都归零，
  # 系统自己卖不掉，因此 arm 闸门必须把它当成空仓。
  self.report['account']['base_qty']=9.99999999999994e-05;validate_preflight(self.report)
 def test_pending_normal_rejected(self):
  self.report['pending_normal_count']=1
  with self.assertRaises(PermissionError):validate_preflight(self.report)
 def test_pending_algo_rejected(self):
  self.report['pending_algo_count']=1
  with self.assertRaises(PermissionError):validate_preflight(self.report)
 def test_stale_signal_rejected(self):
  self.sig['generated_at_utc']=str(utc()-datetime.timedelta(hours=1));atomic(self.state/'signal.json',self.sig)
  with self.assertRaises(RuntimeError):self.arm()
  self.assertFalse(self.api.posts)
 def test_old4h_signal_rejected(self):
  self.sig['signal_at']=str(datetime.datetime.fromisoformat(self.sig['signal_at'])-datetime.timedelta(hours=4));atomic(self.state/'signal.json',self.sig)
  with self.assertRaises(RuntimeError):self.arm()
 def test_stale_data_rejected(self):
  self.sig['data_close_at']=str(utc()-datetime.timedelta(minutes=11));atomic(self.state/'signal.json',self.sig)
  with self.assertRaises(RuntimeError):validate_signal(self.state)
 def test_parameter_drift_rejected(self):
  self.sig['parameter_sha256']='changed';atomic(self.state/'signal.json',self.sig)
  with self.assertRaises(RuntimeError):self.arm()
 def test_arm_does_not_read_demo_receipts_or_send_orders(self):
  r=self.arm();self.assertFalse(self.api.posts);self.assertFalse(self.api.allow_mutation);self.assertFalse((self.state/'demo_acceptance.json').exists());self.assertNotIn('demo_receipt_sha256',r)
  self.assertEqual(r['acceptance_waivers'],{k:'SKIPPED_BY_USER_NOT_VERIFIED' for k in WAIVED})
  with self.store() as s:validate_authorization(self.cfg,r,s)
 def test_actual_equity_used_as_risk_anchor(self):
  self.report['account']['equity']=981.16;r=self.arm()
  with self.store() as s:self.assertEqual(s.meta('peak_equity'),981.16);self.assertEqual(s.meta('day_equity'),981.16);self.assertEqual(r['capital_usdt'],1000.)
 def test_kill_restart_path_does_not_require_external_funds(self):
  # T5 的核心保障：一个真实规模的账户（已 kill、空仓、981.16）必须能走完 arm。
  self.report['account']['equity']=981.16
  r=self.arm()
  self.assertEqual(r['actual_start_equity_usdt'],981.16)
  self.assertGreaterEqual(r['actual_start_equity_usdt'],MIN_EQUITY_USDT)
  with self.store() as s:
   self.assertTrue(s.meta('armed_once'));self.assertFalse(s.meta('kill_reasons'))
 def test_min_equity_usdt_is_single_source(self):
  # 常量必须是唯一来源：既不被 capital_usdt 推导，也不与 995 之类的历史值并存。
  from .broker import MIN_EQUITY_USDT
  self.assertGreater(MIN_EQUITY_USDT,0.)
  self.assertLess(MIN_EQUITY_USDT,1000.)
  self.assertEqual(MIN_EQUITY_USDT,940.0)
 def test_second_arm_rejected(self):
  self.arm()
  with self.assertRaises(PermissionError):self.arm()
 def test_paused_cohort_not_rearmed(self):
  atomic(self.state/'pause.json',{'entry_disabled':True})
  with self.assertRaises(PermissionError):self.arm()
 def test_killed_cohort_not_reset(self):
  with self.store() as s:s.kill('original daily_loss_3pct')
  with self.assertRaises(PermissionError):self.arm()
  with self.store() as s:self.assertTrue(s.meta('kill_reasons'))
 def test_worker_lock_excludes_concurrent_arm(self):
  with (self.state/'worker.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   with self.assertRaises(BlockingIOError):self.arm()
 def test_waiver_cannot_be_forged_pass(self):
  r=self.arm();r['acceptance_waivers'][WAIVED[0]]='PASSED'
  with self.store() as s:
   with self.assertRaises(PermissionError):validate_authorization(self.cfg,r,s)
 def test_old_activation_mode_rejected(self):
  r=self.arm();r.pop('activation_mode')
  with self.store() as s:
   with self.assertRaises(PermissionError):validate_authorization(self.cfg,r,s)
 def test_edited_auth_differs_from_durable_cohort(self):
  r=self.arm();r['source_contract_sha256']='other'
  with self.store() as s:
   with self.assertRaises(PermissionError):validate_authorization(self.cfg,r,s)
 def test_incomplete_publish_cannot_reset_arm(self):
  from .common import atomic as real_atomic
  def fail(p,data):
   if p.name=='authorization.json':raise OSError('injected receipt disk failure')
   real_atomic(p,data)
  with patch('okx_launch_l1.trial.atomic',side_effect=fail):
   with self.assertRaises(OSError):self.arm()
  self.assertFalse(self.api.posts)
  with self.store() as s:self.assertTrue(s.meta('armed_once'))
  with self.assertRaises(PermissionError):self.arm()
class CliAuthorization(unittest.TestCase):
 def test_missing_explicit_trial_or_ack_rejected_before_keys(self):
  from .cli import main
  cfg={'environment':'live','capital_usdt':1000.,'exclusive_account':True}
  for args in (['arm','--acknowledge'],['arm','--live-trial-1000']):
   with patch('okx_launch_l1.cli.config',return_value=cfg),patch('okx_launch_l1.cli.verify',return_value={}),patch('okx_launch_l1.cli.Credentials.from_env') as keys:
    with self.assertRaises(SystemExit):main(['--config','unused']+args)
    keys.assert_not_called()
 def test_trial_flag_on_other_command_rejected(self):
  from .cli import main
  with patch('okx_launch_l1.cli.config',return_value={}),patch('okx_launch_l1.cli.verify',return_value={}),patch('okx_launch_l1.cli.Credentials.from_env') as keys:
   with self.assertRaises(SystemExit):main(['--config','unused','preflight','--live-trial-1000'])
   keys.assert_not_called()
if __name__=='__main__':unittest.main()
