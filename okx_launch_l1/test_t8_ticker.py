"""T8 (AUD-028) regressions: a stale/future ticker timestamp must retry and then defer,
not immediately persistent-kill a cohort.

Incident: 2026-11-01 19:39:41 CST, flat account, OKX ticker `ts` deviated >30s for ~13s;
the old quote() raised RuntimeError and cycle() killed an otherwise idle cohort.
"""
import json, unittest
from . import broker as brokermod
from .broker import Broker, TickerDeferred
from .common import Instrument, utc
from .store import Store
from .engine import Engine, TICKER_DEFER_KILL_CYCLES
from .test_faults import Base, FakeAPI, SPEC


class SkewAPI(FakeAPI):
    """FakeAPI whose /market/ticker timestamp can be shifted; bad_calls limits the anomaly."""

    def __init__(self, skew=-120.0, bad_calls=None):
        super().__init__()
        self.skew = skew
        self.bad_calls = bad_calls
        self.ticker_calls = 0

    def get(self, path, **p):
        if path == '/market/ticker':
            self.ticker_calls += 1
            if self.bad_calls is None or self.ticker_calls <= self.bad_calls:
                return [{'last': str(self.mark), 'ts': str(int((utc().timestamp() + self.skew) * 1000))}]
        return super().get(path, **p)


class TickerGate(Base):
    def setUp(self):
        super().setUp()
        self._saved_delay = brokermod.TICKER_RETRY_DELAY
        brokermod.TICKER_RETRY_DELAY = 0.

    def tearDown(self):
        brokermod.TICKER_RETRY_DELAY = self._saved_delay
        super().tearDown()

    def make_engine(self, api):
        store = Store(self.root / ('t8-' + str(id(api)) + '.sqlite'), 'demo')
        with store.db:
            store.set('entry_enabled', True)
        engine = Engine(store, Broker(api, Instrument(SPEC)), self.cfg)
        return engine, store

    # --- broker.quote() -----------------------------------------------------
    def test_transient_stale_retries_then_succeeds(self):
        api = SkewAPI(skew=-120., bad_calls=2)
        self.assertEqual(Broker(api, Instrument(SPEC)).quote(), api.mark)
        self.assertEqual(api.ticker_calls, 3)

    def test_persistent_stale_defers_not_kills(self):
        api = SkewAPI(skew=-120., bad_calls=None)
        with self.assertRaises(TickerDeferred) as ctx:
            Broker(api, Instrument(SPEC)).quote()
        self.assertIn('skew', str(ctx.exception))
        self.assertEqual(api.ticker_calls, 3)

    def test_future_timestamp_also_defers(self):
        api = SkewAPI(skew=+120., bad_calls=None)
        with self.assertRaises(TickerDeferred):
            Broker(api, Instrument(SPEC)).quote()

    # --- engine.cycle() -----------------------------------------------------
    def test_cycle_defers_without_kill(self):
        api = SkewAPI()
        engine, store = self.make_engine(api)
        try:
            r = engine.cycle(None)
            self.assertFalse(r['risk']['killed'])
            self.assertIn('DEFER_TICKER_STALE', r['actions'])
            self.assertEqual(store.meta('ticker_deferrals'), 1)
            rows = [json.loads(x['payload']) for x in store.db.execute("SELECT payload FROM journal WHERE event='ticker_deferral'")]
            self.assertEqual(len(rows), 1)
            self.assertIn('kill_after', rows[0])
            self.assertFalse(store.meta('kill_reasons', []))
        finally:
            store.close()

    def test_recovery_resets_deferral_counter(self):
        api = SkewAPI()
        engine, store = self.make_engine(api)
        try:
            engine.cycle(None)
            self.assertEqual(store.meta('ticker_deferrals'), 1)
            api.bad_calls = api.ticker_calls            # ticker becomes healthy
            r = engine.cycle(None)
            self.assertFalse(r['risk']['killed'])
            self.assertEqual(store.meta('ticker_deferrals'), 0)
        finally:
            store.close()

    def test_bound_breach_kills(self):
        api = SkewAPI()
        engine, store = self.make_engine(api)
        try:
            for i in range(TICKER_DEFER_KILL_CYCLES - 1):
                r = engine.cycle(None)
                self.assertFalse(r['risk']['killed'], 'killed early at cycle %d' % i)
            r = engine.cycle(None)
            self.assertTrue(r['risk']['killed'])
            self.assertTrue(str(store.meta('kill_reasons', [''])[0]).startswith('ticker_stale_persisted'))
        finally:
            store.close()

    def test_normal_ticker_unaffected(self):
        self.e.cycle(None)
        self.assertFalse(self.s.meta('kill_reasons', []))
        self.assertEqual(self.s.meta('ticker_deferrals', 0), 0)
        self.assertEqual(self.s.db.execute("SELECT count(*) FROM journal WHERE event='ticker_deferral'").fetchone()[0], 0)


if __name__ == '__main__':
    unittest.main()
