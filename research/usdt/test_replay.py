from compare import *
from types import SimpleNamespace
import unittest

def row(c=1.,s1=True,s2=True):
    return SimpleNamespace(core_target=c,shock=.05,atr_s1=1.5,atr_s2=1.,s1_phase_multiplier=1.,high=10000,
        S1stop=8000,S2stop=8000,S1atr=1000,S2atr=1000,S2swing=8000,S1=s1,S2=s2)
def sim(tag):
    s=Sim(tag);s.t=14400;return s
class Checks(unittest.TestCase):
    def test_arithmetic(self):
        s=sim('R');s.fill(0,100,10000,'buy');s.fill(0,-100,11000,'sell')
        self.assertAlmostEqual(s.cash,1010-s.fees-s.cost)
    def test_A_only_blocks_entry(self):
        s=sim('A');s.allocate_at(row(0),10000);self.assertEqual(s.q,[0,0,0])
        s.allocate_at(row(),10000);s.allocate_at(row(0),10000)
        self.assertGreater(s.q[1],0)
    def test_B_does_not_gate(self):
        s=sim('B');s.allocate_at(row(),10000);s.allocate_at(row(0),10000)
        self.assertEqual(s.q,[0,0,0])
        s.allocate_at(row(0),10000);self.assertGreater(s.q[1],0)
    def test_AB(self):
        s=sim('AB');s.allocate_at(row(),10000);s.allocate_at(row(.5),10000)
        self.assertGreater(s.q[1],0);s.allocate_at(row(0),10000);s.allocate_at(row(0),10000)
        self.assertEqual(s.q,[0,0,0])
    def test_C_reduction(self):
        s=sim('C');s.allocate_at(row(),10000)
        self.assertLessEqual(s.base*10000/s.eq(10000),cap_for(.05)+.00001)
        before=s.q[:];s.risk(9800)
        self.assertLess(s.q[2],before[2]);self.assertEqual(s.q[:2],before[:2])
        self.assertLess(cap_for(.1),cap_for(.05))
    def test_kill_persistence(self):
        s=sim('R');s.allocate_at(row(),10000);s.risk(9600);self.assertTrue(s.kill)
        s.bar(28800,10000,10000,10000,10000,row())
        self.assertEqual(s.q,[0,0,0])
    def test_stop(self):
        s=sim('R');s.allocate_at(row(),10000);s.check_stops(7900,True)
        self.assertEqual(s.q[1:],[0,0])
    def test_funding(self):
        s=sim('R');s.allocate_at(row(1,False,False),10000)
        s.bar(28800,10000,10000,10000,10000,None)
        self.assertAlmostEqual(s.funding,.1)
    def test_source_trail(self):
        from v85_backtest_engine_v2 import PositionManager,Direction
        from v90_trend_long_mother import TrendLongMotherEngine,TrendLongParams
        from v95_range_rotation_mean_reversion_audit import RangeRotationMeanReversionEngine
        from okx_launch_l1.signals import parameters
        for k,cls in [('S1',TrendLongMotherEngine),('S2',RangeRotationMeanReversionEngine)]:
            eng=cls(TrendLongParams(**parameters()[k]))
            for high in (10500,13900,17500):
                pm=PositionManager(eng.p);ts=pd.Timestamp('2020-01-01T00:00Z')
                s=sim('R');s.allocate_at(row(),10000);i=NAMES.index(k)
                pm.open_position(Direction.LONG,s.anchor[i][0],s.q[i]*STEP,1000,ts,ts)
                pm.position.stop_loss_price=8000;eng.open_trade_meta={'entry_index':0}
                hist=pd.DataFrame([dict(atr=1000,high=high,swing_trail_low=8500)])
                eng._update_stop_from_completed_history(pm,hist)
                r=row();r.high=high;r.S2swing=8500
                s.allocate_at(r,high)
                self.assertEqual(s.stops[i],tick(pm.position.stop_loss_price))
