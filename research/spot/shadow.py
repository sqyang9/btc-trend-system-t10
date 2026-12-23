"""Read two snapshots only. No broker, credentials, ledger or order interface."""
import datetime as dt
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from identity import PARAMETERS, REVISION, UPSTREAM
from runtime_enhanced.budget import allocate
from okx_launch_l1.spot_core_overlay import plan_legs, spot_rebalance, exposure_status, discipline_check

LEGS = ('Core','S1','S2')

def check(ok, reason):
    if not ok:
        raise ValueError(reason)

def number(x):
    check(type(x) in (int,float) and math.isfinite(x) and x >= 0, 'numeric_input')
    return x

def compare(d, s, now):
    for r in (s,d):
        check(r['variant']=='enhanced_mainline_202605' and r['revision']==REVISION, 'identity')
    check(d['environment']=='live' and d['origin']=='actual_exchange', 'source')
    check(s['parameter_sha256']==PARAMETERS and s['quality']['valid'] is True, 'signal')
    time = dt.datetime.fromisoformat
    at, gen, data, beat = map(time, (s['signal_at'],s['generated_at_utc'],s['data_close_at'],d['generated_at_utc']))
    now = now.astimezone(dt.timezone.utc)
    floor = now.replace(hour=now.hour//4*4,minute=0,second=0,microsecond=0)
    check(0 <= (now-beat).total_seconds() <= 35 and at <= data <= gen <= beat, 'snapshot_time')
    check(at.hour%4==0 and at.utcoffset()==dt.timedelta(0) and not (at.minute or at.second or at.microsecond), 'alignment')
    cycles = (floor-at)//dt.timedelta(hours=4)
    check(cycles >= 0 and data < at+dt.timedelta(hours=4), 'window')
    check(cycles or (d['data_fresh'] is True and (now-data).total_seconds() <= 600
                     and (now-gen).total_seconds() <= 600), 'feed')
    check(not (d['error'] or d['pending_orders'] or d['protection_gap'] or any(d['deferrals'].values())), 'unstable')
    check(d['entry_enabled'] is True or cycles>0, 'paused')
    check(not d['account'].get('dedicated_review'), 'account_review')
    equity, price = number(d['account']['equity']), number(d['mark'])
    check(equity>0 and price>0 and set(d['positions'])==set(LEGS), 'basis')
    q = {k:number(d['positions'][k]['qty']) for k in LEGS}
    check(abs(sum(q.values())-number(d['account']['base_qty'])) < 1e-10, 'inventory')
    current = {k:v*price/equity for k,v in q.items()}
    total = sum(current.values())
    check(abs(number(d['risk']['exposure_x'])-total)<1e-8, 'exposure')
    check(d['risk']['killed'] is False, 'live_halt')
    raw = [number(s['core_target'])]
    check(raw[0]<=1, 'core')
    for k in LEGS[1:]:
        p = s['sleeves'][k]
        check(type(p['entry_candidate']) is bool, 'candidate')
        if q[k]>0:
            meta = json.loads(d['positions'][k]['metadata'])
            check(s['position_origins'][k] and s['position_origins'][k]==meta['origin_cid'], 'origin')
            check(max(number(meta['initial_stop']),number(p['trailing_stop'] or meta['initial_stop']))<price,'stop')
        else:
            check(not s['position_origins'][k], 'origin')
            # Snapshot omits stopped_S*. Never infer entry eligibility.
            check(not (p['entry_candidate'] and (now-at).total_seconds() <= 300), 'entry_needs_ledger')
        raw.append(number(p['atr_scale']) if q[k] else 0.)
    base = allocate(*raw, number(s['phase_multiplier']))
    # A hypothetical conversion of the existing Core at equal notional.
    # No proof of spot balances or collateral. Zero segregated reserve assumed.
    plan = plan_legs(*(base[k] for k in LEGS), equity, reserved_cash=0., price=price,
                     stale_cycles=cycles,current_weights=current,current_total_delta_x=total)
    w = plan.weights
    check(all(math.isfinite(w[k]) and 0<=w[k]<=base[k]+1e-10 for k in LEGS), 'weights')
    check(plan.total_delta_x<=2.95+1e-10 and w['S1']+w['S2']<=plan.s_cap['cap_x']+1e-10, 'limits')
    check(not cycles or all(w[k]<=current[k]+1e-10 for k in LEGS), 'stale_increase')
    reb = spot_rebalance(q['Core']*price, plan.core_spot_notional, equity)
    flags = discipline_check(d['risk']['daily_return_pct'],d['risk']['drawdown_pct'])
    check(not flags['trade_actions'], 'discipline')
    return dict(mode='SHADOW_ONLY',execution_allowed=False,revision=REVISION,commit=UPSTREAM,
                data_close=data.isoformat(),signal_at=at.isoformat(),stale_cycles=cycles,
                changed_legs=[k for k in LEGS if abs(base[k]-w[k])>1e-10],
                rebalance_filter=reb['reason'], margin_verified=False,
                exposure_grade=exposure_status(total)['status'],checks='passed')

if __name__=='__main__':
    try:
        result=compare(*(json.loads(Path('/review/'+name+'.json').read_bytes())
                         for name in ('status','signal')),dt.datetime.now(dt.timezone.utc))
    except Exception as exc:
        # Do not echo the snapshot or exception payload.
        reason = str(exc) if type(exc) is ValueError and str(exc).isidentifier() and len(str(exc))<30 else type(exc).__name__
        raise SystemExit('BLOCKED '+reason) from None
    print(json.dumps(result,sort_keys=True))
