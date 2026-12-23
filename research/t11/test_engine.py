import unittest
import random
from engine import Book,Rules,allocate,LEGS,Intent
from replay import Gates,Simulation

OFF=allocate(0,1.5,1)
ON=allocate(1,1,1)
def rules(mode='inverse',**opts):
    return Rules(mode,**dict(dict(slip=0.,spot_fee=0.,swap_fee=0.,cross_eligible=mode=='linear'),**opts))
def ready(mode='inverse'):
    b=Book(rules(mode))
    for name in ('Core','S1','S2'):
        o=b.propose(10000,ON)
        assert o.leg==name
        b.fill(o,10000)
    return b

class TestLogic(unittest.TestCase):
    def test_core_veto(self):
        for m in ['inverse','linear']:
            b=Book(rules(m))
            self.assertIsNone(b.propose(10000,OFF))
            self.assertEqual(b.usd,1000)
    def test_gate_no_catchup(self):
        g=Gates()
        g.update([['S1',1,'a'],['S2',1,'b']])
        g.update([['Core',1,None]])
        self.assertEqual(g.weights([1,1,1]),allocate(1,0,0))
        g.update([['S1',1,'c']])
        g.update([['S1',0,'a']])
        self.assertEqual(g.active['S1'][0],'c')
        g.update([['Core',0,None],['S2',1,'d']])
        self.assertEqual(g.active,{})
    def test_entry_confirmation(self):
        b=Book(rules())
        o=b.propose(10000,ON)
        self.assertEqual(o.leg,'Core')
        self.assertIsNone(b.propose(10000,ON))
        b.cancel_confirmed(o)
        self.assertEqual(b.propose(10000,ON).leg,'Core')
    def test_partial_lock(self):
        b=ready()
        o=b.propose(10000,OFF)
        self.assertTrue(o.reduce_only)
        b.fill(o,10000,1/3,terminal=False)
        self.assertIsNone(b.propose(10000,ON))
        b.cancel_confirmed(b.pending)
        self.assertEqual(b.propose(10000,ON).leg,'S2')
    def test_late_fill(self):
        b=Book(rules())
        b.fill(b.propose(10000,ON),10000)
        o=b.propose(10000,ON)
        self.assertIsNone(b.propose(10000,OFF))
        b.fill(o,10000)
        self.assertEqual(b.propose(10000,ON).reason,'exit_first')
    def test_exit_sequence(self):
        for mode in ['inverse','linear']:
            b=ready(mode)
            for k in ('S2','S1','Core'):
                o=b.propose(10000,OFF)
                self.assertEqual(o.leg,k)
                self.assertLess(o.change,0)
                b.fill(o,10000)
            self.assertAlmostEqual(b.usd,1000.)
            self.assertEqual(b.btc,0)
    def test_stale(self):
        b=Book(rules())
        self.assertIsNone(b.propose(10000,ON,stale=1))
        b=ready()
        for k in ('S2','S1','Core'):
            o=b.propose(10000,ON,stale=3)
            self.assertEqual(o.leg,k)
            b.fill(o,10000)
        self.assertAlmostEqual(b.btc,.05)
        self.assertEqual(b.propose(10000,ON,stale=6).reason,'exit_last')
    def test_settlement_currency(self):
        for mode in ['inverse','linear']:
            b=ready(mode)
            before=b.equity(12000)
            btc,usd=b.btc,b.usd
            o=b.propose(12000,OFF)
            b.fill(o,12000)
            self.assertAlmostEqual(before,b.equity(12000))
            if b.inverse:
                self.assertAlmostEqual(b.btc-btc,600*(1/10000-1/12000))
                self.assertEqual(b.usd,usd)
            else:
                self.assertAlmostEqual(b.usd-usd,abs(o.change)*2000)
                self.assertEqual(b.btc,btc)
    def test_fx_delta(self):
        for m in ('inverse','linear'):
            b=ready(m)
            self.assertAlmostEqual(b.delta(12000),(b.equity(12001)-b.equity(12000))*12000,6)
    def test_funding(self):
        for m in ('inverse','linear'):
            b=ready(m)
            b.fund(.0001,10000)
            self.assertAlmostEqual(b.equity(10000),1000-b.funding)
            b.fund(-.0001,10000)
            self.assertAlmostEqual(b.equity(10000),1000)
    def test_margin_disabled(self):
        b=Book(Rules('linear'))
        b.fill(b.propose(10000,ON),10000)
        self.assertIsNone(b.propose(10000,ON))
    def test_stress(self):
        for m in ('linear','inverse'):
            b=ready(m)
            self.assertLessEqual(b.delta(9500)/b.equity(9500),3.10)
            o=b.propose(9700,ON,rebalance=False)
            self.assertTrue(o.reduce_only)
            self.assertEqual(o.leg,'S2')
    def test_halt(self):
        b=ready()
        o=b.propose(8500,ON)
        self.assertTrue(b.halted)
        self.assertTrue(o.reduce_only)
        b.fill(o,10000)
        self.assertTrue(b.propose(10000,ON).reduce_only)
    def test_negative_cash(self):
        b=ready('linear')
        b.fund(.08,10000)
        self.assertLess(b.usd,0)
        for leg in ('S2','S1','Core'):
            o=b.propose(10000,ON)
            self.assertEqual(o.leg,leg)
            b.fill(o,10000)
        self.assertGreater(b.usd,0)
        self.assertIsNone(b.propose(10000,ON))
    def test_duplicate(self):
        b=ready()
        o=b.propose(10000,OFF)
        b.fill(o,10000)
        with self.assertRaises(ValueError):b.fill(o,10000)
    def test_nonfinite(self):
        for p in (float('inf'),float('nan'),0,-1):
            with self.assertRaises(ValueError):Book(rules()).propose(p,ON)
    def test_fuzz(self):
        rng=random.Random(42)
        for mode in ('linear','inverse'):
            for _ in range(300):
                p=rng.uniform(12000,150000)
                b=Book(Rules(mode,cross_eligible=True),rng.uniform(500,50000))
                weights=allocate(rng.choice([.25,.5,1]),rng.random()*2,rng.random()*2)
                for w in (weights,OFF):
                    for _ in range(15):
                        o=b.propose(p,w)
                        if not o:break
                        if not w['Core'] and o.leg=='Core':self.assertFalse(any(b.units.values()))
                        if o.leg in LEGS and o.change>0:self.assertGreater(b.btc,0)
                        e=b.equity(p)
                        b.fill(o,p)
                        self.assertLessEqual(b.equity(p),e+1e-8)
                    else:self.fail('unstable cycle')
                self.assertEqual(b.btc,0)
                self.assertFalse(any(b.units.values()))
    def test_no_credit_for_usdt_in_inverse_margin(self):
        b=ready()
        b.usd=10000.
        self.assertGreater(b.equity(5000),0)
        self.assertTrue(b.exhausted(5000))
        with self.assertRaises(ArithmeticError):b.propose(5000,ON)
        self.assertTrue(b.halted)
    def test_off_grid(self):
        b=ready()
        with self.assertRaises(ValueError):b.fill(b.propose(10000,OFF),10000,.01)
    def test_stress_grid(self):
        from stress import shock
        for mode in ('inverse','linear'):
            for s in (.05,.10):
                for d in (.03,.05,.08,.10,.15,.25,.4):
                    r=shock(mode,d,s)
                    if d<=s:
                        self.assertFalse(r['collateral_exhausted'])
                        self.assertGreaterEqual(r['lowest_usdt'],0)
                        self.assertLessEqual(r['after_x'],2.95)
                    if r['collateral_exhausted']:self.assertEqual(r['orders'],[])
    def test_reduction_with_entry_disabled(self):
        b=ready()
        o=b.propose(10000,OFF,entry_ok=False)
        self.assertTrue(o.reduce_only)
        self.assertIsNone(Book(rules()).propose(10000,ON,entry_ok=False))
