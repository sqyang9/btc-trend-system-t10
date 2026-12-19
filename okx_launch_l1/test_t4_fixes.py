"""T4 revision regression tests.

Covers the 2026-10-10 incident: one OKX business error (code 51054) on a GET read
propagated to the cycle's catch-all, which recorded a persistent kill and force
flattened the position eight seconds later. Also covers the two arm gates that
the incident exposed as unreachable/dysfunctional.

Everything here is deterministic, network-free and credential-free.
"""
import unittest
from .api import Client,Credentials,APIError,ReadUnavailable
from .broker import preflight
from .common import Instrument
from .engine import READ_DEFER_LIMIT
from .trial import validate_preflight
from .test_faults import FakeAPI,SPEC,Base


class ReadPathTolerance(Base):
 """读路径失败必须可重试、有界；只有真正不可信的状态才允许 kill。"""
 def setUp(self):
  super().setUp()
  self.read_failures=0
  real=self.api.get
  def flaky(path,**p):
   if self.read_failures>0:
    self.read_failures-=1
    raise ReadUnavailable('51054')
   return real(path,**p)
  self.api.get=flaky

 def test_single_read_failure_defers_and_does_not_kill(self):
  # 事故本体：一次读失败绝不允许导致停机/清仓。
  self.read_failures=1
  r=self.e.cycle(None)
  self.assertEqual(self.s.meta('kill_reasons',[]),[])
  self.assertIn('WAIT_READ_RECOVERY',r['actions'])
  self.assertEqual(self.s.meta('read_deferrals'),1)
  self.assertIn('51054',r['error'])

 def test_recovery_on_next_cycle_resets_counter(self):
  self.read_failures=1
  self.e.cycle(None)
  self.assertEqual(self.s.meta('read_deferrals'),1)
  r=self.e.cycle(None)
  self.assertEqual(self.s.meta('read_deferrals',0),0)
  self.assertNotIn('WAIT_READ_RECOVERY',r['actions'])
  self.assertEqual(self.s.meta('kill_reasons',[]),[])

 def test_sustained_read_failure_kills_only_at_the_bound(self):
  for _ in range(READ_DEFER_LIMIT-1):
   self.read_failures=1;self.e.cycle(None)
  self.assertEqual(self.s.meta('kill_reasons',[]),[])
  self.read_failures=1;self.e.cycle(None)
  reasons=self.s.meta('kill_reasons',[])
  self.assertTrue(reasons)
  self.assertIn('read_unavailable_bound_exceeded',reasons[0])

 def test_state_integrity_failure_still_kills_immediately(self):
  # 引擎自身的不变式失败不是"读不到"，仍必须立刻停机。
  self.api.qty=0.5
  self.e.cycle(None)
  reasons=self.s.meta('kill_reasons',[])
  self.assertTrue(reasons)
  self.assertTrue(reasons[0].startswith('RuntimeError:exchange and virtual-leg'),reasons)


class _Resp:
 def __init__(self,status,payload):self.status_code=status;self._p=payload
 def json(self):return self._p


class _Session:
 """没有网络；按顺序回放预置响应，并记录调用次数。"""
 def __init__(self,responses):self.responses=list(responses);self.calls=0
 def request(self,method,url,data=None,headers=None,timeout=None,allow_redirects=None):
  r=self.responses[min(self.calls,len(self.responses)-1)];self.calls+=1;return r


class ApiTransportClassification(unittest.TestCase):
 def client(self,responses,allow_mutation=False):
  return Client('live','https://www.okx.com',Credentials('k','s','p'),allow_mutation=allow_mutation,session=_Session(responses))

 def test_get_retries_known_transient_code_then_succeeds(self):
  c=self.client([_Resp(200,{'code':'51054','data':[]}),_Resp(200,{'code':'0','data':[{'ok':1}]})])
  self.assertEqual(c.get('/market/ticker',instId='BTC-USDT-SWAP'),[{'ok':1}])
  self.assertEqual(c.session.calls,2)

 def test_get_raises_read_unavailable_after_exhausting_retries(self):
  c=self.client([_Resp(200,{'code':'51054','data':[]})])
  with self.assertRaises(ReadUnavailable) as cm:
   c.get('/market/ticker',instId='BTC-USDT-SWAP')
  self.assertEqual(cm.exception.code,'51054')
  self.assertEqual(c.session.calls,3)

 def test_get_does_not_retry_a_definitive_code(self):
  # 51603 = 订单不存在：这是确定答案，不是抖动，不能拖慢对账。
  c=self.client([_Resp(200,{'code':'51603','data':[]})])
  with self.assertRaises(ReadUnavailable) as cm:
   c.get('/market/ticker',instId='BTC-USDT-SWAP')
  self.assertEqual(cm.exception.code,'51603')
  self.assertEqual(c.session.calls,1)

 def test_read_unavailable_remains_an_api_error(self):
  # 兼容既有 except APIError 处（broker.query_order 依赖 .code=='51603'）。
  self.assertTrue(issubclass(ReadUnavailable,APIError))

 def test_mutation_failure_is_never_read_unavailable(self):
  c=self.client([_Resp(200,{'code':'51054','data':[]})],allow_mutation=True)
  with self.assertRaises(APIError) as cm:
   c.post('/trade/order',{'instId':'BTC-USDT-SWAP'})
  self.assertNotIsInstance(cm.exception,ReadUnavailable)
  self.assertEqual(c.session.calls,1)


class InstrumentRounding(unittest.TestCase):
 def setUp(self):self.i=Instrument(SPEC)

 def test_snaps_float_accumulation_noise_up_to_the_whole_lot(self):
  # 实测：0.0043+0.0043+0.0036 == 0.012199999999999999，旧实现向下取整丢一整手。
  self.assertEqual(str(self.i.contracts(0.0043+0.0043+0.0036)),'1.22')
  self.assertEqual(str(self.i.contracts(0.012199999999999999)),'1.22')

 def test_exact_lot_multiple_unchanged(self):
  self.assertEqual(str(self.i.contracts(0.0122)),'1.22')

 def test_genuine_fraction_still_floors(self):
  self.assertEqual(str(self.i.contracts(0.01215)),'1.21')
  self.assertEqual(str(self.i.contracts(0.01219999999)),'1.21')

 def test_below_one_lot_returns_zero(self):
  self.assertEqual(self.i.contracts(0.00009),0)

 def test_minimum_lot_is_tradable(self):
  self.assertEqual(str(self.i.contracts(0.0001)),'0.01')
  self.assertEqual(self.i.base(self.i.contracts(0.0001)),0.0001)


class ArmGateEquity(unittest.TestCase):
 def rep(self,equity=1000.,base_qty=0.0):
  return {'origin':'actual_exchange','environment':'live','read_only':True,'ready_for_first_onboarding':True,'account':{'equity':equity,'base_qty':base_qty},'pending_normal_count':0,'pending_algo_count':0,'instrument':dict(SPEC)}

 def test_equity_grown_by_profit_is_accepted(self):
  # 实际事故账户：配置 1000，已盈利到 1013.83，旧闸门拒绝，导致无法新建 cohort。
  validate_preflight(self.rep(equity=1013.83))

 def test_equity_at_twice_the_authorized_capital_is_rejected(self):
  with self.assertRaises(PermissionError):validate_preflight(self.rep(equity=2000.))

 def test_equity_far_above_authorized_capital_is_rejected(self):
  with self.assertRaises(PermissionError):validate_preflight(self.rep(equity=10000.))

 def test_equity_below_min_equity_rejected(self):
  # T5: 权益闸门只受契约 min_equity_usdt 约束，不再要求逼近 1000。
  from okx_launch_l1.broker import MIN_EQUITY_USDT
  with self.assertRaises(PermissionError):validate_preflight(self.rep(equity=MIN_EQUITY_USDT-0.01))

 def test_dust_below_one_lot_counts_as_flat(self):
  # 实测尘埃：系统自己卖不掉（contracts() 返回 0），必须视为空仓。
  validate_preflight(self.rep(base_qty=9.99999999999994e-05))

 def test_real_position_still_rejected(self):
  with self.assertRaises(PermissionError):validate_preflight(self.rep(base_qty=0.001))


class BrokerPreflightGates(unittest.TestCase):
 def setUp(self):
  self.cfg={'environment':'demo','api_base':'https://www.okx.com','capital_usdt':1000.,'exclusive_account':True,'state_dir':'/tmp/t4-state','data_dir':'/tmp/t4-data'}
  self.api=FakeAPI();self.api.equity=1000.

 def test_equity_grown_by_profit_passes(self):
  self.api.equity=1013.83
  _,rep=preflight(self.api,self.cfg)
  self.assertTrue(rep['ready_for_first_onboarding'])

 def test_equity_twice_capital_rejected(self):
  self.api.equity=2000.
  with self.assertRaises(RuntimeError):preflight(self.api,self.cfg)

 def test_dust_counts_as_flat(self):
  self.api.qty=9.99999999999994e-05
  _,rep=preflight(self.api,self.cfg)
  self.assertTrue(rep['ready_for_first_onboarding'])

 def test_real_position_rejected(self):
  self.api.qty=0.001
  with self.assertRaises(RuntimeError):preflight(self.api,self.cfg)

 def test_equity_at_min_equity_passes_preflight(self):
  # T5: broker.preflight 与 trial 共用 min_equity_usdt，两者必须同时放行。
  from okx_launch_l1.broker import MIN_EQUITY_USDT
  self.api.equity=MIN_EQUITY_USDT
  _,rep=preflight(self.api,self.cfg)
  self.assertTrue(rep['ready_for_first_onboarding'])
  self.assertEqual(rep['account']['equity'],MIN_EQUITY_USDT)

 def test_equity_below_min_equity_fails_preflight(self):
  from okx_launch_l1.broker import MIN_EQUITY_USDT
  self.api.equity=MIN_EQUITY_USDT-0.01
  with self.assertRaises(RuntimeError):preflight(self.api,self.cfg)

 def test_994_below_old_tolerance_now_passes_preflight(self):
  # 旧闸门（cap-0.5%=995）下 994 会被拒；T5 之后它高于 min_equity_usdt，必须放行。
  self.api.equity=994.
  _,rep=preflight(self.api,self.cfg)
  self.assertTrue(rep['ready_for_first_onboarding'])
