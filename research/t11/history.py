"""Offline signal export from the frozen T10 research model. No order connections."""
import hashlib, json, sys, socket
from pathlib import Path
root = Path(__file__).resolve().parents[2]
def deny(*a,**k): raise RuntimeError("offline")
socket.socket.connect=socket.create_connection=deny
sys.path.insert(0,str(root))

import pandas as pd
import numpy as np
import plotly
from okx_launch_l1.signals import load
from runtime_e3_replay.execution import gap_aware_execution
from runtime_enhanced import strategy
from live_operating_layer.v132_live_operating_layer import ADOPTED_POSTURE as spec
from runtime_enhanced.budget import allocate

def export(out):
    folder=Path(sys.argv[2])
    market=folder/'btc_usdt_swap_5m.csv'
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    stamp=sha(market)
    expected=json.loads((Path(__file__).parent/'results/input.json').read_text())
    if stamp!=expected['input_sha256']:raise ValueError('historical CSV mismatch')
    from okx_launch_l1.provenance import verify
    verify()
    for path,h in json.loads((root/'local_manifest.json').read_bytes())['files'].items():
        if path.endswith('.py') and sha(root/path)!=h:raise ValueError(path)
    now=pd.Timestamp('2026-11-22 22:35:00Z')
    b5,b4,quality,_=load(folder,now)
    if stamp!=sha(market): raise RuntimeError('market changed')
    with gap_aware_execution():
        m=strategy.build_bundle(b5,b4,spec)
    idx=pd.DatetimeIndex(m['index'])
    start,end=idx[0],idx[-1]+pd.Timedelta('4h')
    bars=b5[(b5.timestamp>=start)&(b5.timestamp<end)]
    if len(bars)!=len(idx)*48 or not bars.timestamp.diff().dropna().eq(pd.Timedelta('5min')).all():
        raise ValueError('gaps')
    events={}
    def add(t,e):
        t=pd.Timestamp(t)
        if start<=t<end:
            if t.floor('5min')!=t:raise ValueError('off grid')
            events.setdefault(int(t.timestamp()),[]).append(e)
    for row in m['core_sim']['transitions']:
        add(row['execution_time'],['Core',float(row['target_weight']),None])
    for leg,key in [('S1','s1_gate_plan'),('S2','s2_trade_meta')]:
        for n,row in m[key].iterrows():
            t=pd.Timestamp(row.entry_time)
            weight=float(row.get('addon_weight',1.))
            if t<start or weight<=0:continue
            add(t,[leg,weight,str(n)])
            if str(row.exit_reason).lower() not in ('eod','end_of_data','end'):
                add(row.exit_time,[leg,0,str(n),float(row.exit_price)])
    factors=pd.DataFrame({k:m[k] for k in ('atr_scale_s1','atr_scale_s2','enhanced_phase_s1_multiplier')},index=idx).shift(1).fillna(1.)
    out.mkdir(exist_ok=True)
    bars[['timestamp','open','close']].to_csv(out/'bars.csv',index=False)
    payload=dict(events=events,factors={int(t.timestamp()):list(v) for t,v in zip(idx,factors.values.tolist())})
    (out/'signals.json').write_text(json.dumps(payload,allow_nan=False))
    print(json.dumps(dict(input_sha256=stamp,source_manifest=sha(root/'local_manifest.json'),start=str(start),end_exclusive=str(end),bars=len(bars),events=len(events),numpy=np.__version__,pandas=pd.__version__,plotly=plotly.__version__,signals_sha256=sha(out/'signals.json'),bars_sha256=sha(out/'bars.csv')),indent=2))
if __name__=='__main__':export(Path(sys.argv[1]))
