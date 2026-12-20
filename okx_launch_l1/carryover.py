"""T7 (AUD-027): operator-triggered cohort carry-over.

A risk kill is a SYSTEM action, not a strategy exit: at 2026-10-21 21:35:54 CST the
frozen 3x exposure rule flattened Core/S1/S2 while the latest completed 4h signal still
wanted to hold them (no stop had been hit and no strategy sell existed). The old live
engine started a brand-new empty cohort afterwards, so the strategy state of S1/S2 was
silently lost.

T7 makes that recovery explicit and auditable:
  * engine.flatten() persists state/carry_over.json BEFORE flattening (cohort snapshot:
    qty, entry anchors, frozen initial stop, trailing stop at kill, signal_at);
  * `trendctl live carry-over --acknowledge` re-establishes that snapshot on the new
    cohort with reduceOnly/attached native stops, restores the ORIGINAL entry anchors so
    trailing-stop reconstruction continues, and writes journal events that state exactly:
      - this is a post-kill carry-over, not a discretionary buy/sell;
      - the signal entry price vs the carry-over fill price and notional;
      - the stop before (snapshot) vs the stop attached after;
      - which signal bar the snapshot came from.

The carry-over is deliberately NOT a silent resume: it requires an armed, un-killed
cohort, an operator --acknowledge, and refuses a second application.
"""
import json, hashlib, datetime, os
from .common import REVISION, utc, canonical
from pathlib import Path

from .common import atomic, iso, finite, LEGS

SNAPSHOT_NAME = 'carry_over.json'
CHUNK_USDT = 300.0          # engine.submit also enforces the 350 USDT single-increase cap
MIN_TOTAL_USDT = 20.0       # fail loudly instead of silently under-restoring a leg
SNAPSHOT_SCHEMA = 'cohort_carry_over_v1'


def load_snapshot(path):
    p = Path(path)
    raw=p.read_bytes()
    doc = json.loads(raw)
    if doc.get('schema') != SNAPSHOT_SCHEMA:
        raise ValueError('unsupported carry-over snapshot schema: %r' % doc.get('schema'))
    legs = doc.get('legs') or []
    if not legs:
        raise ValueError('carry-over snapshot has no legs')
    for row in legs:
        if row.get('leg') not in LEGS:
            raise ValueError('invalid carry-over leg: %r' % row.get('leg'))
        finite(row.get('qty'), True)
    doc['_sha256'] = hashlib.sha256(raw).hexdigest()
    doc['_path'] = str(p)
    return doc


def _restore_metadata(store, leg, row):
    """Restore the ORIGINAL strategy anchors (entry price/time/atr/initial stop/origin) so
    trailing stops continue from the same point; basis/cost stay the actual carry-over fill."""
    meta = {'entry_price': row.get('entry_price'),
            'entry_time': row.get('entry_time'),
            'origin_cid': row.get('origin_cid')}
    if leg in ('S1', 'S2'):
        meta.update(entry_atr=row.get('entry_atr'),
                    initial_stop=row.get('initial_stop'),
                    entry_bar_open=row.get('entry_bar_open'),
                    signal_bar_open=row.get('signal_bar_open'),
                    stop_policy=row.get('stop_policy') or 'frozen original completed4h initial/trailing')
    with store.db:
        store.db.execute('UPDATE positions SET metadata=? WHERE leg=?', (json.dumps(meta, sort_keys=True, separators=(',', ':')), leg))


def apply(engine, snapshot, mark, signal=None):
    s = engine.s
    if s.meta('kill_reasons', []):
        raise PermissionError('carry-over requires an un-killed cohort')
    if s.meta('carry_over_applied_at') or s.meta('carry_over_claim'):
        raise PermissionError('carry-over was already applied to this cohort; refusing a second application')
    if engine.paused() or not engine.b.api.allow_mutation:
        raise PermissionError('cohort is not armed/entry-enabled')
    from .engine import signal_fresh
    from .signals import parameters
    src = snapshot.get('source') or {}
    now=utc()
    def age(v):return (now-datetime.datetime.fromisoformat(v)).total_seconds()
    if (snapshot.get('schema')!=SNAPSHOT_SCHEMA or not src.get('cohort') or src['cohort']==s.meta('cohort')
        or not src.get('kill_reasons') or src.get('revision')!=REVISION
        or not s.meta('account_binding') or src.get('account_binding')!=s.meta('account_binding')
        or not 0<=age(src['kill_at'])<=300 or not signal_fresh(signal,now)
        or src.get('signal_at')!=signal['signal_at'] or not 0<=age(signal['signal_at'])<=300
        or signal.get('parameter_sha256')!=hashlib.sha256(canonical(parameters()).encode()).hexdigest()):
        raise PermissionError('stale, mismatched or unbound snapshot')
    if s.pending() or s.active_algos() or s.quantity() or engine.b.exit_quantity() or any(engine.b.pending_inventory()):
        raise PermissionError('carry-over requires verified flat inventory')
    seen=set()
    for row in snapshot['legs']:
        leg=row['leg']
        if leg not in LEGS or leg in seen or not row.get('origin_cid'):raise ValueError('invalid or duplicate snapshot leg')
        seen.add(leg)
        finite(row['qty'],True);finite(row['entry_price'],True)
        if age(row['entry_time'])<0:raise ValueError('future entry')
        if leg=='Core' and signal['core_target']<=0:raise PermissionError('Core exit in force')
        if leg!='Core':
            finite(row['entry_atr'],True)
            if not finite(row['initial_stop'],True)<=finite(row['snapshot_stop'],True)<mark:raise PermissionError('invalid or crossed snapshot stop')
    if not seen:raise ValueError('empty snapshot')
    # One source cohort per account, shared by sibling state directories.
    key=hashlib.sha256(canonical([src['account_binding'],src['cohort']]).encode()).hexdigest()
    root=Path(engine.cfg['state_dir']).parent/'carry_claims'
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    try:
        with (root/key).open('x') as f:
            f.write(s.meta('cohort'));f.flush();os.fsync(f.fileno())
    except FileExistsError:raise PermissionError('source cohort already claimed') from None
    with s.db:s.set('carry_over_claim',key);s.event('carry_claim',{'key':key})
    summary = {'carry_over': True, 'snapshot_sha256': snapshot.get('_sha256'), 'source': src, 'legs': [], 'orders': 0}
    total_before = s.quantity() * mark
    for row in snapshot['legs']:
        leg = row['leg']
        target = float(row['qty'])
        pos_before = float(s.position(leg)['qty'])
        cost_before = pos_before * (float(s.position(leg)['basis']) or 0.0)
        stop_before = row.get('snapshot_stop') if leg in ('S1', 'S2') else None
        filled_qty = 0.0
        filled_cost = 0.0
        for _ in range(200):
            cur = float(s.position(leg)['qty'])
            basis = float(s.position(leg)['basis']) or 0.0
            delta = target - cur
            if abs(delta) * mark <= 5.0:
                break
            side = 'buy' if delta > 0 else 'sell'
            q = engine.i.base(engine.i.contracts(min(abs(delta), CHUNK_USDT / mark)))
            if q <= 0:
                break
            if side == 'buy' and leg in ('S1', 'S2'):
                st = {'entry_atr': row.get('entry_atr'), 'initial_stop': row.get('initial_stop'),
                      'stop_policy': row.get('stop_policy') or 'frozen original completed4h initial/trailing'}
                stop = finite(stop_before, True)
            else:
                st = None
                stop = None
            generation = s.db.execute('SELECT count(*) FROM orders').fetchone()[0]
            if not 0<=(utc()-datetime.datetime.fromisoformat(signal['signal_at'])).total_seconds()<=300:raise PermissionError('carry window expired')
            cid = engine.submit(leg, side, q, 'carry-over-' + str(src.get('cohort')), generation,
                                state=st, stop=stop, reason='carry_over')
            if cid is None:
                break
            row_order = s.order(cid)
            dq = float(row_order['filled'] or 0.0)
            dc = float(row_order['cost'] or 0.0)
            filled_qty += dq if side == 'buy' else -dq
            filled_cost += dc
            summary['orders'] += 1
        pos_after = float(s.position(leg)['qty'])
        shortfall = abs(target - pos_after) * mark
        if shortfall > MIN_TOTAL_USDT:
            raise RuntimeError('carry-over under-restored %s: target %s got %s (short %.2f USDT)'
                               % (leg, target, pos_after, shortfall))
        _restore_metadata(s, leg, row)
        avg_px = (filled_cost / abs(filled_qty)) if abs(filled_qty) > 1e-12 else None
        with s.db:
            s.event('carry_over_leg', {
                'leg': leg,
                'reason': 'operator_system_repair_carry_over',
                'note': ('Post-kill carry-over of the last completed 4h signal position snapshot. '
                         'NOT a discretionary buy/sell: the previous cohort was flattened by risk kill, '
                         'not by a strategy sell signal.'),
                'source_cohort': src.get('cohort'),
                'source_revision': src.get('revision'),
                'source_ledger': src.get('ledger'),
                'kill_at': src.get('kill_at'),
                'kill_reasons': src.get('kill_reasons'),
                'signal_at': src.get('signal_at'),
                'signal_generated_at_utc': src.get('signal_generated_at_utc'),
                'signal_entry_price': row.get('entry_price'),
                'signal_entry_time': row.get('entry_time'),
                'origin_cid': row.get('origin_cid'),
                'snapshot_qty': target,
                'position_before': pos_before,
                'position_after': pos_after,
                'carry_over_qty': abs(filled_qty),
                'carry_over_avg_price': avg_px,
                'carry_over_notional_usdt': abs(filled_qty) * mark,
                'stop_before': stop_before,
                'stop_after': stop_before,
                'stop_initial': row.get('initial_stop'),
                'stop_trailing_at_kill': row.get('trailing_stop'),
                'mark_at_carry_over': mark,
            })
        summary['legs'].append({'leg': leg, 'snapshot_qty': target, 'position_before': pos_before,
                                'position_after': pos_after, 'fill_qty': abs(filled_qty),
                                'fill_avg_price': avg_px, 'stop': stop_before})

    engine.p.poll()
    engine.p.assert_covered()
    total_after = s.quantity() * mark
    exposure_after = total_after / finite((engine.b.account())['equity'], True)
    if exposure_after > 3.10:
        raise RuntimeError('carry-over exposure %.4f exceeds the 3.10x kill limit; review snapshot' % exposure_after)
    with s.db:
        s.set('carry_over_applied_at', iso())
        s.set('carry_over_snapshot_sha256', snapshot.get('_sha256'))
        s.set('carry_over_source_cohort', src.get('cohort'))
        s.event('carry_over_completed', {
            'snapshot_sha256': snapshot.get('_sha256'),
            'source_cohort': src.get('cohort'),
            'source_signal_at': src.get('signal_at'),
            'kill_reasons': src.get('kill_reasons'),
            'exposure_before_x': (total_before / finite(engine.b.account()['equity'], True)),
            'exposure_after_x': exposure_after,
            'legs': summary['legs'],
            'orders': summary['orders'],
            'note': ('Operator system repair: replays the last completed 4h signal position snapshot '
                     'after a risk kill. Not discretionary trading; from the next 4h signal the engine '
                     'manages the restored legs normally.'),
        })
    summary['exposure_after_x'] = exposure_after
    summary['positions'] = {k: float(s.position(k)['qty']) for k in LEGS}
    try:
        engine.report(signal, ['CARRY_OVER'])
    except Exception:
        pass
    return summary
