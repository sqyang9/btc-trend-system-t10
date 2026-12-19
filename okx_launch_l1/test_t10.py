import datetime,unittest
from .test_faults import Base
from . import engine as E
class T10(Base):
 def test_warnings_and_rollover(self):
  for day,eq,n in [(1,10000,0),(1,9701,0),(1,9700,1),(1,7501,1),(1,7500,2),(1,5500,2),(2,5500,1),(2,10000,0)]:
   r=E.guard(self.s,dict(equity=eq,base_qty=0.),80000.,datetime.datetime(2026,1,day,tzinfo=datetime.timezone.utc))
   self.assertFalse(r['killed']);self.assertEqual(len(r['warnings']),n)
 def test_both_warnings_without_exit(self):
  for k in E.LEGS:self.buy(k)
  self.api.equity=10000;self.e.cycle(None);n=len(self.api.posts)
  self.api.equity=7000;r=self.e.cycle(None)
  self.assertIsNone(r['error']);self.assertFalse(r['risk']['killed']);self.assertEqual(len(self.api.posts),n)
  self.assertEqual(set(r['risk']['warnings']),{'drawdown_25pct','daily_loss_3pct'})
  self.assertAlmostEqual(self.s.quantity(),.003)
  for k in ['S1','S2']:self.assertAlmostEqual(self.e.p.covered(k),.001)
 def test_cap_exact_then_small_drift(self):
  for k in E.LEGS:self.buy(k)
  self.api.equity=80.
  self.assertEqual(self.e.trim_exposure(80000.),[])
  self.api.equity=79.99
  a=self.e.trim_exposure(80000.)
  self.assertEqual(a[0]['leg'],'S2');self.assertAlmostEqual(a[0]['base_qty'],.0001)
  self.assertLessEqual(a[-1]['exposure_after'],3.)
  self.assertAlmostEqual(self.e.p.covered('S2'),.0009)
  self.assertAlmostEqual(self.e.p.covered('S1'),.001)
  self.assertEqual(self.e.trim_exposure(80000.),[])
  self.assertTrue(all(b['reduceOnly'] for p,b in self.api.posts if p=='/trade/order' and b['side']=='sell'))
 def test_cross_leg_and_partial(self):
  self.buy('Core',.004);self.buy('S1',.004);self.buy('S2',.0001)
  self.api.equity=.0081*80000/3.09
  a=self.e.trim_exposure(80000.)
  self.assertEqual([x['leg'] for x in a[:-1]],['S2','S1'])
  self.assertAlmostEqual(self.s.position('Core')['qty'],.004)
  self.e.p.assert_covered();self.assertLessEqual(a[-1]['exposure_after'],3.)
 def test_zero_fill_remains_open_until_cancel(self):
  self.api.orders['z']=dict(instId='BTC-USDT-SWAP',ordId='zero',state='live',accFillSz='0',side='sell')
  r=self.b.query_order(cid='z')
  self.assertEqual((r['status'],r['filled'],r['fill_evidence_count']),('OPEN',0,0))
  self.api.orders['z']['state']='canceled'
  self.assertEqual(self.b.query_order(cid='z')['status'],'CANCELED')
 def test_partial_is_not_success(self):
  self.buy('Core',.004);self.api.equity=.004*80000/3.09
  self.api.fill_fraction=.5
  with self.assertRaisesRegex(RuntimeError,'trim incomplete'):self.e.trim_exposure(80000.)
  self.assertGreater(self.s.position('Core')['qty'],.0038)
  self.assertLess(self.s.position('Core')['qty'],.004)
 def test_zero_is_not_success(self):
  self.buy('Core',.004)
  self.api.equity=.004*80000/3.09
  self.api.fill_fraction=0.
  with self.assertRaises(RuntimeError):self.e.trim_exposure(80000.)
  self.assertAlmostEqual(self.s.position('Core')['qty'],.004)
 def test_emergency_guard_still_flattens(self):
  self.buy('Core',.004);self.api.equity=.004*80000/3.11
  r=self.e.cycle(None)
  self.assertEqual(r['risk']['reasons'],['actual_exposure_above_3x'])
  self.assertAlmostEqual(self.s.quantity(),0.)
 def test_fee_changes_lot(self):
  self.assertAlmostEqual(E.reduction(.005,8.,80000.,.0001),.0002)
  self.assertAlmostEqual(E.reduction(.005,0.,80000.,.0001),0.)
