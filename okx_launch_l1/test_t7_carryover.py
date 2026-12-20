"""T7 (AUD-027) regressions: kill snapshot persistence and auditable carry-over replay.

Mock-only. No network, keys, orders or live acceptance evidence.
Context: the 2026-10-21 21:35:54 CST risk kill flattened Core/S1/S2 while the last
completed 4h signal still wanted to hold them. The old recovery path started an empty
cohort and silently lost S1/S2. T7 persists the snapshot before the flatten and adds an
explicit, journaled operator carry-over.
"""
import json, tempfile, unittest
from pathlib import Path
from .common import iso
from .engine import Engine
from .carryover import apply, load_snapshot, SNAPSHOT_SCHEMA
from .test_faults import Base

def snapshot(legs, signal_at='2026-10-21 12:00:00+00:00'):
    return {
        'schema': SNAPSHOT_SCHEMA,
        'source': {'cohort': 'old-cohort', 'revision': 'okx_live_trial_1000_T5',
                   'ledger': '/var/lib/trend-okx-trial1000/live-killed-20261022',
                   'kill_at': '2026-10-21T13:35:54.464992+00:00',
                   'kill_reasons': ['actual_exposure_above_3x'],
                   'signal_at': signal_at,
                   'signal_generated_at_utc': '2026-10-21T13:35:19.981273+00:00',
                   'core_target': 1.0},
        'legs': legs,
        'note': 'test snapshot',
    }

def leg_row(leg, qty, px, stop=None, origin=None):
    return {'leg': leg, 'qty': qty, 'entry_price': px, 'entry_time': '2026-10-21T12:01:25+00:00',
            'entry_atr': 776.5 if leg != 'Core' else None,
            'initial_stop': stop, 'entry_bar_open': '2026-10-21 12:00:00+00:00',
            'signal_bar_open': '2026-10-21 08:00:00+00:00',
            'stop_policy': 'frozen original completed4h initial/trailing' if leg != 'Core' else None,
            'origin_cid': origin or ('old-' + leg), 'trailing_stop': stop, 'snapshot_stop': stop}

class KillSnapshot(Base):
 def test_snapshot_written_before_flatten(self):
  self.buy('Core', .001); self.buy('S1', .001); self.buy('S2', .001)
  sig = {'signal_at': '2026-10-21 12:00:00+00:00', 'generated_at_utc': iso(), 'core_target': 1.0,
         'sleeves': {'S1': {'trailing_stop': 70000.0}, 'S2': {'trailing_stop': 71000.0}}}
  self.s.kill('actual_exposure_above_3x')
  self.e.write_carry_over(sig)
  doc = json.loads((self.root / 'state' / 'carry_over.json').read_text())
  self.assertEqual(doc['schema'], SNAPSHOT_SCHEMA)
  self.assertEqual(doc['source']['signal_at'], sig['signal_at'])
  self.assertEqual(doc['source']['kill_reasons'], ['actual_exposure_above_3x'])
  legs = {x['leg']: x for x in doc['legs']}
  self.assertAlmostEqual(legs['Core']['qty'], .001)
  self.assertAlmostEqual(legs['S1']['qty'], .001)
  self.assertEqual(legs['S1']['snapshot_stop'], 70000.0)
  self.assertEqual(legs['S2']['snapshot_stop'], 71000.0)   # max(initial 70000, trailing 71000)
  self.assertIsNone(legs['Core']['snapshot_stop'])
  self.assertEqual(legs['S1']['origin_cid'], self.s.position('S1')['metadata'] and json.loads(self.s.position('S1')['metadata'])['origin_cid'])

 def test_snapshot_not_overwritten_by_second_flatten(self):
  self.buy('Core', .001)
  self.s.kill('test'); self.e.write_carry_over({'signal_at': 'a'})
  first = (self.root / 'state' / 'carry_over.json').read_text()
  self.s.kill('second'); self.e.write_carry_over({'signal_at': 'b'})
  self.assertEqual(first, (self.root / 'state' / 'carry_over.json').read_text())

class CarryOverApply(Base):
 def setUp(self):
  super().setUp()
  from .test_acceptance import CycleTests
  import datetime
  from unittest.mock import patch
  self.signal=CycleTests.signal(self)
  t=datetime.datetime.fromisoformat(self.signal['signal_at'])+datetime.timedelta(seconds=60)
  self.signal['generated_at_utc']=self.signal['data_close_at']=self.now=t.isoformat()
  with self.s.db:self.s.set('account_binding','fixture')
  self.enterContext(patch('okx_launch_l1.carryover.utc',return_value=t))
 def snap(self):
  doc=snapshot([leg_row('Core', .001, 80000.),
                   leg_row('S1', .002, 80000., stop=70000.),
                   leg_row('S2', .0015, 80000., stop=71000.)])
  from .common import REVISION
  doc['source'].update(kill_at=self.now,account_binding='fixture',revision=REVISION,signal_at=self.signal['signal_at'])
  return doc
 def test_restores_positions_and_stops(self):
  summary = apply(self.e, self.snap(), 80000.,self.signal)
  self.assertAlmostEqual(self.s.position('Core')['qty'], .001)
  self.assertAlmostEqual(self.s.position('S1')['qty'], .002)
  self.assertAlmostEqual(self.s.position('S2')['qty'], .0015)
  self.assertAlmostEqual(self.e.p.covered('S1'), .002)
  self.assertAlmostEqual(self.e.p.covered('S2'), .0015)
  self.assertEqual(summary['orders'] >= 3, True)
  self.assertTrue(self.s.meta('carry_over_applied_at'))
  self.assertEqual(self.s.meta('carry_over_snapshot_sha256'), None)  # apply() without _sha256
 def test_original_entry_anchors_restored(self):
  apply(self.e, self.snap(), 80000.,self.signal)
  meta = json.loads(self.s.position('S1')['metadata'])
  self.assertEqual(meta['entry_price'], 80000.)
  self.assertEqual(meta['initial_stop'], 70000.)
  self.assertEqual(meta['origin_cid'], 'old-S1')
  self.assertEqual(meta['entry_time'], '2026-10-21T12:01:25+00:00')
  self.assertEqual(json.loads(self.s.position('Core')['metadata'])['entry_time'], '2026-10-21T12:01:25+00:00')
 def test_journal_records_required_fields(self):
  apply(self.e, self.snap(), 80000.,self.signal)
  rows = [dict(r) for r in self.s.db.execute("SELECT payload FROM journal WHERE event='carry_over_leg'")]
  self.assertEqual(len(rows), 3)
  s1 = next(json.loads(r['payload']) for r in rows if json.loads(r['payload'])['leg'] == 'S1')
  for key in ('signal_entry_price', 'carry_over_avg_price', 'carry_over_notional_usdt',
              'stop_before', 'stop_after', 'signal_at', 'kill_reasons', 'note', 'reason'):
   self.assertIn(key, s1)
  self.assertEqual(s1['reason'], 'operator_system_repair_carry_over')
  self.assertIn('NOT a discretionary buy/sell', s1['note'])
  self.assertEqual(s1['signal_entry_price'], 80000.)
  self.assertEqual(s1['stop_before'], 70000.)
  done = [json.loads(r['payload']) for r in self.s.db.execute("SELECT payload FROM journal WHERE event='carry_over_completed'")]
  self.assertEqual(len(done), 1)
  self.assertIn('note', done[0])
  self.assertGreater(done[0]['orders'], 0)
 def test_second_application_refused(self):
  apply(self.e, self.snap(), 80000.,self.signal)
  with self.assertRaises(PermissionError):
   apply(self.e, self.snap(), 80000.,self.signal)
 def test_refuses_killed_cohort(self):
  self.s.kill('test')
  with self.assertRaises(PermissionError):
   apply(self.e, self.snap(), 80000.,self.signal)
 def test_stale_duplicate_binding(self):
  for field,value in [('kill_at','2020-01-01T00:00:00+00:00'),('account_binding','wrong'),('cohort',self.s.meta('cohort'))]:
   snap=self.snap();snap['source'][field]=value
   with self.assertRaises(PermissionError):apply(self.e,snap,80000.,self.signal)
  snap=self.snap();snap['legs'].append(snap['legs'][0])
  with self.assertRaises(ValueError):apply(self.e,snap,80000.,self.signal)
  self.assertFalse(self.api.posts)
 def test_interrupt_claim(self):
  self.api.timeout_before_accept=True
  with self.assertRaises(RuntimeError):apply(self.e,self.snap(),80000.,self.signal)
  self.assertTrue(self.s.meta('carry_over_claim'))
  with self.assertRaises(PermissionError):apply(self.e,self.snap(),80000.,self.signal)
 def test_invalid_schema_rejected(self):
  tmp = Path(tempfile.mkdtemp()) / 'carry.json'
  tmp.write_text(json.dumps({'schema': 'nope', 'legs': []}))
  with self.assertRaises(ValueError):
   load_snapshot(tmp)

if __name__ == '__main__':
 unittest.main()
