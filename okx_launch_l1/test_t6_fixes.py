"""T6 (AUD-026) regressions: live exposure trim parity with the backtest, separated
kill tolerance, and sub-1e-9 position residue treated as flat.

Mock-only. No network, no keys, no orders. Never live acceptance evidence.
The 2026-10-21 event this prevents: a fully loaded 3.0x book was killed by the frozen
'>3x exposure' rule on the first adverse tick, because the live engine had no
cap_reduction path (the backtest trims instead). The kill then left 1.73e-18 of
S1/S2 residue with empty metadata, which crashed data-signal with KeyError('entry_time').
"""
import json,tempfile,unittest
from pathlib import Path
from .common import iso
from .engine import guard,EXPOSURE_TRIM_TRIGGER_X,EXPOSURE_TRIM_TARGET_X,EXPOSURE_KILL_X
from .signals import position_entry
from .store import Store
from .test_faults import Base

class ExposureKillTolerance(Base):
 def exposure(self,x):
  self.api.qty=.001  # 0.001 BTC notional at the fake mark
  self.api.equity=(.001*self.api.mark)/x
  return guard(self.s,self.b.account(),self.api.mark)
 def test_old_3x_boundary_no_longer_kills(self):
  r=self.exposure(3.04)
  self.assertFalse(r['killed'])
  self.assertEqual(self.s.meta('kill_reasons'),None)
 def test_trim_band_does_not_kill(self):
  self.assertFalse(self.exposure(EXPOSURE_TRIM_TRIGGER_X+0.02)['killed'])
 def test_above_kill_tolerance_still_kills_with_same_reason(self):
  r=self.exposure(EXPOSURE_KILL_X+0.01)
  self.assertTrue(r['killed'])
  self.assertEqual(self.s.meta('kill_reasons'),['actual_exposure_above_3x'])
 def test_daily_loss_no_longer_kills(self):
  import datetime
  at=datetime.datetime(2026,1,1,tzinfo=datetime.timezone.utc)
  self.api.qty=0.
  self.api.equity=10000.;guard(self.s,self.b.account(),self.api.mark,at)
  self.api.equity=9600.
  r=guard(self.s,self.b.account(),self.api.mark,at)
  self.assertFalse(r['killed'])
  self.assertEqual(self.s.meta('kill_reasons'),None)

class ExposureTrim(Base):
 def load(self,qty=.38125,mark=80000.,equity=10000.):
  # default book: 0.38125 BTC * 80000 = 30500 USDT gross / 10000 equity = 3.05x
  # i.e. inside the trim band (3.02 < x < 3.10), so guard must NOT kill.
  self.api.qty=qty;self.api.mark=mark;self.api.equity=equity
  meta=json.dumps({'entry_price':mark,'entry_time':iso(),'entry_atr':1000.,'initial_stop':70000.,'origin_cid':'test-origin'})
  with self.s.db:
   self.s.db.execute("INSERT OR REPLACE INTO positions VALUES('Core',?,?,?)",(qty,mark,meta))
   self.s.db.execute("INSERT OR REPLACE INTO plans VALUES('p-test',?,0)",(qty,))
 def sells(self):return [b for p,b in self.api.posts if p=='/trade/order' and b['side']=='sell']
 def test_trim_reduces_to_target_without_kill(self):
  self.load()
  actions=self.e.trim_exposure(self.api.mark)
  self.assertFalse(self.s.meta('kill_reasons',[]))
  self.assertTrue(any(isinstance(a,dict) and a.get('reason')=='cap_reduction' for a in actions))
  exposure=self.api.qty*self.api.mark/self.api.equity
  # lot flooring can leave the reduced book a few USDT above the exact target
  self.assertLessEqual(exposure,EXPOSURE_TRIM_TARGET_X+0.005)
  self.assertGreater(exposure,EXPOSURE_TRIM_TARGET_X-0.05)
  self.assertTrue(self.sells())
  self.assertTrue(all(b['reduceOnly'] for b in self.sells()))
  self.assertEqual(self.s.db.execute("SELECT done FROM plans WHERE id='p-test'").fetchone()[0],1)
  events=[r[0] for r in self.s.db.execute('SELECT event FROM journal')]
  self.assertIn('cap_reduction',events)
 def test_no_trim_below_trigger(self):
  self.load(qty=.30)  # 2.4x
  self.assertEqual(self.e.trim_exposure(self.api.mark),[])
  self.assertEqual(self.sells(),[])
 def test_trim_is_reduce_only_and_keeps_coverage(self):
  self.load()
  self.e.trim_exposure(self.api.mark)
  self.assertEqual([b for p,b in self.api.posts if p=='/trade/order' and b['side']=='buy'],[])
  self.e.p.assert_covered()
 def test_cycle_uses_trim_instead_of_kill(self):
  self.load()
  r=self.e.cycle(None)
  self.assertFalse(r['risk']['killed'])
  self.assertFalse(self.s.meta('kill_reasons',[]))
  self.assertTrue(any(isinstance(a,dict) and a.get('reason')=='cap_reduction' for a in r['actions']))

class DustIsFlat(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.s=Store(self.root/'live.sqlite','demo')
 def tearDown(self):self.s.close();self.tmp.cleanup()
 def test_position_read_snaps_residue(self):
  with self.s.db:self.s.db.execute("INSERT OR REPLACE INTO positions VALUES('S1',?,0.,'{}')",(1.734723475976807e-18,))
  self.assertEqual(self.s.position('S1')['qty'],0.)
  self.assertEqual(self.s.quantity(),0.)
 def test_position_entry_rejects_dust_and_incomplete_meta(self):
  self.assertEqual(position_entry({'qty':1.734723475976807e-18,'metadata':'{}'}),(0.,{}))
  self.assertEqual(position_entry({'qty':.0122,'metadata':'{}'}),(0.,{}))
  self.assertEqual(position_entry({'qty':.0122,'metadata':json.dumps({'entry_price':80000.})}),(0.,{}))
 def test_position_entry_accepts_real_entry(self):
  qty,meta=position_entry({'qty':.0122,'metadata':json.dumps({'entry_time':iso(),'entry_price':80000.,'entry_atr':900.,'initial_stop':79000.})})
  self.assertAlmostEqual(qty,.0122);self.assertEqual(meta['initial_stop'],79000.)
 def test_full_close_stores_exact_zero_not_residue(self):
  # buy then sell a hair less than the position: float residue must be stored as 0.0
  with self.s.db:self.s.reserve('c-buy','S1','buy',.0122,{'b':1},{'execution_at':iso(),'strategy_state':{'entry_atr':900.,'initial_stop':79000.},'reason':'allocation','plan':'p','generation':0})
  self.s.update('c-buy',{'filled':.0122,'cost':.0122*80000,'fee_cost':0.,'status':'FILLED','first_fill_at':iso()})
  with self.s.db:self.s.reserve('c-sell','S1','sell',.012199999999999999,{'b':2},{'execution_at':iso(),'strategy_state':{},'reason':'cap_reduction','plan':'p','generation':1})
  self.s.update('c-sell',{'filled':.012199999999999999,'cost':.012199999999999999*80000,'fee_cost':0.,'status':'FILLED'})
  self.assertEqual(self.s.position('S1')['qty'],0.)
  self.assertEqual(self.s.quantity(),0.)

if __name__=='__main__':unittest.main()
