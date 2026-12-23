from pathlib import Path
import hashlib,sys,os,socket,json
here=Path(__file__).resolve().parent
root=here.parents[1]
release=root
sys.path.insert(0,str(release))

def denied(*a,**kw):raise RuntimeError('offline')
socket.create_connection=socket.socket.connect=denied
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
from okx_launch_l1.provenance import verify
from okx_launch_l1.signals import features,load
from runtime_enhanced.budget import allocate
import numpy as np,pandas as pd
def build(out):
    proof=verify()
    if proof['mode']!='OFFLINE_REVIEW_ONLY' or proof['execution_allowed']:raise ValueError('offline only')
    m=Path(sys.argv[2])/'btc_usdt_swap_5m.csv'
    assert sha(m)=='0717708ba084643b3d70f691a33c69ddca84497e46808e23a63b7ead440e320a'
    d5,d4,_,_=load(m.parent,pd.Timestamp('2026-11-22T22:35Z'))
    idx=pd.DatetimeIndex(d4.timestamp)
    bars=d5.set_index('timestamp').loc[idx[0]:idx[-1]+pd.Timedelta('235min')]
    assert len(bars)==48*len(idx) and bars.index.equals(pd.date_range(idx[0],periods=len(bars),freq='5min'))
    f=features(d5,d4)
    tr=f['trace'].reindex(idx)
    z=tr[['core_target','atr_s1','atr_s2','s1_phase_multiplier']].copy()
    z['high']=d4.high.values
    z['close']=d4.close.values
    z['shock']=(np.log(z.close).diff().rolling(42).std()*np.sqrt(6)*2).clip(.05,.1).fillna(.05)
    meta={}
    for k in ('S1','S2'):
        e=f['engines'][k]; hist=f['prepared'][k]; assert hist.index.equals(idx)
        assert e.tp.entry_execution_mode=='next_bar_open'
        # Reconstruct mother eligibility at each close. A filled mother occupies
        # the interval from its entry bar up to, but not including, its exit bar.
        free=np.ones(len(idx),bool)
        for row in f['mother_plans'][k].itertuples():
            free[row.entry_index:idx.searchsorted(row.exit_time.floor('4h'))]=False
        if e.open_trade_meta:free[e.open_trade_meta['entry_index']:]=False
        candidates=np.zeros(len(idx),bool);stops=np.zeros(len(idx))
        for i in np.flatnonzero(free):
            if not i:continue
            row=hist.iloc[i]
            if (e._entry_signal(row,hist.iloc[i-1]) and pd.notna(row.donchian_high_entry)
                and pd.notna(row.structure_low) and (k=='S2' or f['gate'].loc[idx[i],'s1_gate_pass'])):
                candidates[i]=True; stops[i]=e._entry_stop(row,float(row.close))
        z[k]=candidates;z[k+'stop']=stops;z[k+'atr']=hist.atr
        z[k+'swing']=hist.swing_trail_low
        meta[k]={key:getattr(e.tp,key) for key in ['break_even_after_atr','trail_activate_atr','trail_atr_mult','use_swing_trail']}
        print(k,candidates.sum(),meta[k],flush=True)
    print(z.isna().sum())
    assert z.core_target.notna().all()
    z.to_csv(out/'closed.csv')
    np.save(out/'prices.npy',bars[['open','high','low','close']].values.astype(float))
    with (out/'inputs.json').open('w') as h:
        json.dump(dict(source=proof,market=sha(m),start=str(idx[0]),end=str(idx[-1]+pd.Timedelta('4h')),bars=len(bars),cycles=len(idx),meta=meta,closed=sha(out/'closed.csv'),ohlc=sha(out/'prices.npy'),numpy=np.__version__,pandas=pd.__version__),h,indent=2)
if __name__=='__main__':build(Path(sys.argv[1]))
