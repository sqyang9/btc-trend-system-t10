import unittest
from shadow import compare, dt, PARAMETERS, REVISION, json

class Shadow(unittest.TestCase):
    def setUp(self):
        self.now=dt.datetime(2026,12,22,12,20,20,tzinfo=dt.timezone.utc)
        self.at=self.now.replace(minute=0,second=0)
        self.d=dict(variant='enhanced_mainline_202605',revision=REVISION,environment='live',
            origin='actual_exchange',generated_at_utc=self.now.isoformat(),data_fresh=True,
            account=dict(base_qty=1,equity=1000),mark=1000,
            positions=dict(Core=dict(qty=1),S1=dict(qty=0),S2=dict(qty=0)),
            risk=dict(killed=False,exposure_x=1,daily_return_pct=-4,drawdown_pct=-45),
            pending_orders=[],error=None,deferrals={},entry_enabled=True,protection_gap=False)
        self.s=dict(variant=self.d['variant'],revision=REVISION,quality={'valid':True},
            parameter_sha256=PARAMETERS,generated_at_utc=self.now.isoformat(),
            data_close_at=self.now.replace(second=0).isoformat(),signal_at=self.at.isoformat(),
            core_target=1,phase_multiplier=1,position_origins={'S1':None,'S2':None},
            sleeves={k:dict(atr_scale=1.5,entry_candidate=False,trailing_stop=None) for k in ('S1','S2')})
    def runplan(self):
        return compare(self.d,self.s,self.now)
    def test_no_execution_or_private_values(self):
        r=self.runplan()
        self.assertFalse(r['execution_allowed'])
        self.assertEqual(r['changed_legs'],[])
        self.assertNotIn('1000',json.dumps({k:v for k,v in r.items() if k!='revision'}))
    def test_block(self):
        for key,v in [('pending_orders',[1]),('protection_gap',True),('error','x'),('entry_enabled',False),
                      ('data_fresh',False),('revision','old'),('deferrals',{'read':1}),('mark',float('nan')),
                      ('generated_at_utc',self.at.isoformat())]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(dict(self.d,**{key:v}),self.s,self.now)
    def test_signal_mismatch(self):
        self.s['parameter_sha256']='x'
        with self.assertRaises(ValueError):self.runplan()
    def test_account_mismatch(self):
        self.d['account']['base_qty']=0
        with self.assertRaises(ValueError):self.runplan()
    def test_pause(self):
        self.d['risk']['killed']=True
        with self.assertRaises(ValueError):self.runplan()
    def test_ambiguous(self):
        self.s['sleeves']['S1']['entry_candidate']=True
        self.s['signal_at']=self.at.isoformat()
        self.now=self.at+dt.timedelta(minutes=2)
        self.s['data_close_at']=self.at.isoformat()
        self.d['generated_at_utc']=self.s['generated_at_utc']=self.now.isoformat()
        with self.assertRaisesRegex(ValueError,'entry_needs_ledger'):self.runplan()
    def test_margin_and_stop(self):
        for leg in ('S1','S2'):
            self.d['positions'][leg]=dict(qty=1,metadata=json.dumps(dict(origin_cid=leg,initial_stop=900)))
            self.s['position_origins'][leg]=leg
        self.d['risk']['exposure_x']=self.d['account']['base_qty']=3
        r=self.runplan()
        self.assertEqual(r['changed_legs'],['S2'])
        self.assertEqual(r['exposure_grade'],'trim_required')
        self.s['sleeves']['S2']['trailing_stop']=1000
        with self.assertRaisesRegex(ValueError,'stop'):self.runplan()
    def test_stale(self):
        for n in (1,3,6):
            self.s['signal_at']=self.s['generated_at_utc']=self.s['data_close_at']=(self.at-dt.timedelta(hours=4*n)).isoformat()
            self.d['data_fresh']=False
            r=self.runplan()
            self.assertEqual(r['stale_cycles'],n)
            self.assertEqual(r['changed_legs'],['Core'] if n>=3 else [])
