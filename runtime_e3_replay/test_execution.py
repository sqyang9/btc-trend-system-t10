import unittest
import pandas as pd
from v85_backtest_engine_v2 import PositionManager,V85Params,Direction,ExitReason
from runtime_e3_replay.execution import gap_aware_execution
T=pd.Timestamp('2024-01-01',tz='UTC')
class GapExecutionTests(unittest.TestCase):
 def position(self,direction=Direction.LONG,**overrides):
  pm=PositionManager(V85Params(enable_partial_tp=False,break_even_atr=1e9,trail_start_atr=1e9,**overrides));pm.open_position(direction,110,2,5,T,T);pm.position.stop_loss_price=100 if direction==Direction.LONG else 120;return pm
 def bar(self,o,h,l):return pd.Series({'open':o,'high':h,'low':l,'close':o})
 def test_long_gap(self):
  pm=self.position()
  with gap_aware_execution():x=pm._legacy_bar_extrema(self.bar(90,92,88),5,T)
  self.assertEqual(x,[(ExitReason.SL,90,2,T)])
 def test_long_normal_touch(self):
  with gap_aware_execution():x=self.position()._legacy_bar_extrema(self.bar(105,106,98),5,T)
  self.assertEqual(x[0][1],100)
 def test_short_gap(self):
  with gap_aware_execution():x=self.position(Direction.SHORT)._legacy_bar_extrema(self.bar(130,132,128),5,T)
  self.assertEqual(x[0][1],130)
 def test_short_normal_touch(self):
  with gap_aware_execution():x=self.position(Direction.SHORT)._legacy_bar_extrema(self.bar(115,121,113),5,T)
  self.assertEqual(x[0][1],120)
 def test_deferred_new_trail_is_retained(self):
  pm=self.position();pm.p.trail_start_atr=2;pm.p.trail_offset_atr=1
  with gap_aware_execution():
   self.assertEqual(pm._legacy_bar_extrema(self.bar(110,125,101),5,T),[])
   self.assertEqual(pm.position.stop_loss_price,120)
   x=pm._legacy_bar_extrema(self.bar(119,119,115),5,T+pd.Timedelta(minutes=5))
  self.assertEqual(x[0][:3],(ExitReason.TRAIL,119,2))
 def test_partial_tp_price_retained(self):
  pm=self.position();pm.p.enable_partial_tp=True
  with gap_aware_execution():x=pm._legacy_bar_extrema(self.bar(111,128,105),5,T)
  self.assertEqual([t[0] for t in x],[ExitReason.TP1,ExitReason.TP2]);self.assertEqual(x[0][1],pm.position.tp1_price)
 def test_patch_restored_after_exception(self):
  original=PositionManager._legacy_bar_extrema
  with self.assertRaises(RuntimeError):
   with gap_aware_execution():raise RuntimeError('fault')
  self.assertIs(PositionManager._legacy_bar_extrema,original)
 def test_bad_open_rejected(self):
  with gap_aware_execution(),self.assertRaises(ValueError):self.position()._legacy_bar_extrema(self.bar(float('nan'),110,90),5,T)
if __name__=='__main__':unittest.main()
