from __future__ import annotations
import math
import numpy as np
import pandas as pd

def summarize(equity,initial,initial_time,exposure=None,fills=None,step_hours=4.):
 eq=equity.astype(float)
 if eq.empty or not np.isfinite(eq.to_numpy()).all() or (eq<=0).any() or initial<=0:raise ValueError('invalid equity for metrics')
 # Values use actual mark/close times. The initial balance precedes all first-bar fees.
 t=pd.Timestamp(initial_time);seed=pd.Series([float(initial)],index=pd.DatetimeIndex([t]));s=pd.concat([seed,eq]);s=s[~s.index.duplicated(keep='first')].sort_index()
 ret=s.pct_change(fill_method=None).dropna();dd=(s/s.cummax()-1)*100;years=(s.index[-1]-t).total_seconds()/(86400*365)
 std=float(ret.std(ddof=1));annual=365*24/step_hours
 sharpe=float(ret.mean()/std*math.sqrt(annual)) if len(ret)>1 and std>0 else None
 delta=s.diff().dropna();profit=delta[delta>0].sum();loss=-delta[delta<0].sum();pf=float(profit/loss) if loss>0 else None
 total=float(eq.iloc[-1]/initial-1);cagr=float((1+total)**(1/years)-1) if years>0 else None
 cycles=[]
 if fills is not None and not fills.empty:
  for leg,group in fills.groupby('leg',sort=False):
   qty=0.;net=0.
   for row in group.itertuples(index=False):
    qty+=float(row.base_qty)*(1 if row.side=='buy' else -1);net+=float(row.realized_gross)-float(row.fee)
    if qty<1e-8:cycles.append(net);qty=0.;net=0.
 winners=sum(x for x in cycles if x>0);losers=-sum(x for x in cycles if x<0)
 return {'InitialEquity':float(initial),'FinalEquity':float(eq.iloc[-1]),'TotalReturn_pct':total*100,'CAGR_pct':None if cagr is None else cagr*100,'Sharpe':sharpe,'AnnualPeriods':annual,'MaxDD_pct':float(dd.min()),'CurrentDD_pct':float(dd.iloc[-1]),'EquityPeriodPF':pf,'PF':pf,'PF_semantics':'equity_period_profit_factor_not_trade_pf','ClosedCycleTradePF':float(winners/losers) if losers>0 else None,'ClosedCycles':len(cycles),'FillCount':0 if fills is None else len(fills),'MakerTakerEvidence':'UNAVAILABLE_REPLAY_FEES_ONLY','Calmar':None if cagr is None or dd.min()>=0 else cagr/abs(float(dd.min()/100)),'Exposure_pct':None if exposure is None else float(exposure.mean()*100),'PeakExposure_x':None if exposure is None else float(exposure.max()),'MaxDDDuration_days':max_underwater_days(s),'InitialTime':str(t),'EndTime':str(s.index[-1])}

def max_underwater_days(s):
 peak=-float('inf');high_time=s.index[0];longest=0.
 for t,v in s.items():
  if v>=peak:peak=v;high_time=t
  else:longest=max(longest,(t-high_time).total_seconds()/86400.)
 return longest
