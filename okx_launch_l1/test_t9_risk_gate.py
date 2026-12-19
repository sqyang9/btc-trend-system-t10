"""T10: peak drawdown gives a warning only."""
import datetime,unittest
from .engine import guard
from .test_faults import Base

AT=datetime.datetime(2026,1,1,0,0,tzinfo=datetime.timezone.utc)

class DailyLossGateRemoved(Base):
 def test_daily_loss_no_longer_kills(self):
  self.api.qty=0.
  self.api.equity=10000.;guard(self.s,self.b.account(),self.api.mark,AT)
  self.api.equity=9600.
  r=guard(self.s,self.b.account(),self.api.mark,AT)
  self.assertFalse(r['killed'])
  self.assertEqual(self.s.meta('kill_reasons'),None)
  self.assertAlmostEqual(r['daily_return_pct'],-4.0)
 def test_existing_daily_loss_kill_is_not_auto_reset(self):
  self.s.kill('daily_loss_3pct')
  r=guard(self.s,self.b.account(),self.api.mark,AT)
  self.assertTrue(r['killed'])
  self.assertEqual(self.s.meta('kill_reasons'),['daily_loss_3pct'])

class OtherRiskGatesRemain(Base):
 def test_25pct_drawdown_warning(self):
  self.api.qty=0.
  self.api.equity=10000.;guard(self.s,self.b.account(),self.api.mark,AT)
  self.api.equity=7499.
  r=guard(self.s,self.b.account(),self.api.mark,AT)
  self.assertFalse(r['killed'])
  self.assertIn('drawdown_25pct',r['warnings'])
 def test_exposure_kill_still_fires(self):
  self.api.qty=.001
  self.api.equity=(.001*self.api.mark)/3.11
  r=guard(self.s,self.b.account(),self.api.mark,AT)
  self.assertTrue(r['killed'])
  self.assertEqual(self.s.meta('kill_reasons'),['actual_exposure_above_3x'])

if __name__=='__main__':unittest.main()
