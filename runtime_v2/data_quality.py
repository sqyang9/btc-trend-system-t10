from __future__ import annotations
import os,tempfile
from pathlib import Path
import numpy as np
import pandas as pd

OHLCV=["open","high","low","close","volume"]
def atomic_csv(frame,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=".publish-",suffix=".csv",dir=path.parent)
    try:
        with os.fdopen(fd,"w") as f:
            frame.to_csv(f,index=False);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def inspect_bars(frame,minutes,now=None,window_days=180,minimum_days=0):
    now=pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if now.tzinfo is None:raise ValueError("now must be timezone-aware")
    now=now.tz_convert("UTC");step=pd.Timedelta(minutes=minutes)
    d=frame.copy();d["timestamp"]=pd.to_datetime(d.timestamp,utc=True,errors="coerce")
    reasons=[]
    if d.empty:return {"valid":False,"reasons":["empty"],"gaps":0,"duplicates":0,"last":None}
    if d.timestamp.isna().any():reasons.append("invalid_timestamp")
    duplicates=int(d.timestamp.duplicated().sum())
    if duplicates:reasons.append("duplicate_timestamp")
    if not d.timestamp.is_monotonic_increasing:reasons.append("unordered_timestamp")
    if (d.timestamp.dt.floor(f"{minutes}min") !=d.timestamp).any():reasons.append("off_grid_timestamp")
    if (d.timestamp+step>now).any():reasons.append("future_or_unclosed_bar")
    vals=d[OHLCV].apply(pd.to_numeric,errors="coerce")
    if not np.isfinite(vals.to_numpy()).all():reasons.append("nonfinite_ohlcv")
    if ((vals[["open","high","low","close"]]<=0).any(axis=1)|(vals.volume<0)|
        (vals.low>vals[["open","close"]].min(axis=1))|
        (vals.high<vals[["open","close"]].max(axis=1))|(vals.low>vals.high)).any():reasons.append("invalid_ohlcv")
    recent=d if window_days is None else d[d.timestamp>=now-pd.Timedelta(days=window_days)].sort_values("timestamp")
    dif=recent.timestamp.diff().dropna()
    gaps=int((dif>step).sum())
    if gaps:reasons.append("gap_in_window")
    if len(recent)>1 and (dif<step).any():reasons.append("overlapping_or_off_grid_bars")
    if minimum_days and (recent.empty or recent.timestamp.min()>now-pd.Timedelta(days=minimum_days)+step):reasons.append("insufficient_history")
    last=d.timestamp.max();expected=now.floor(f"{minutes}min")-step
    lag=float((expected-last).total_seconds()/60)
    if lag>max(minutes*1.0,10 if minutes==5 else minutes):reasons.append("lag")
    return {"valid":not reasons,"reasons":reasons,"gaps":gaps,"duplicates":duplicates,"last":str(last),"lag_minutes":lag}

def complete_resample(frame,timeframe,now=None):
    d=frame.copy();d["timestamp"]=pd.to_datetime(d.timestamp,utc=True)
    if d.timestamp.duplicated().any():raise ValueError("duplicate 5m timestamps must be reconciled before resampling")
    if (d.timestamp.dt.floor("5min")!=d.timestamp).any():raise ValueError("off-grid 5m timestamps")
    now=pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    d=d[d.timestamp+pd.Timedelta(minutes=5)<=now].sort_values("timestamp")
    group=d.timestamp.dt.floor(timeframe);expected=12 if timeframe=="1h" else 48
    counts=d.groupby(group).size();full=counts[counts.eq(expected)].index
    d=d[group.isin(full)]
    out=d.set_index("timestamp").resample(timeframe).agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna().reset_index()
    return out[out.timestamp.isin(full)].reset_index(drop=True)
