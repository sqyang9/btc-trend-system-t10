"""Financing inputs remain unknown unless evidenced; estimates never masquerade as exchange accounting."""
from __future__ import annotations
import math
import pandas as pd

def validate_funding(frame,start,end,expected_schedule=None):
 d=frame.copy();d['timestamp']=pd.to_datetime(d.timestamp,utc=True);d['rate']=pd.to_numeric(d.rate)
 if d.timestamp.duplicated().any() or not d.timestamp.is_monotonic_increasing or any(not math.isfinite(x) for x in d.rate):raise ValueError('invalid funding observations')
 if (d.timestamp>pd.Timestamp(end)).any():raise ValueError('future funding observation')
 if expected_schedule is None:return {'complete':False,'reason':'settlement_schedule_missing','events':len(d)}
 required=pd.DatetimeIndex(expected_schedule);required=required[(required>=pd.Timestamp(start))&(required<=pd.Timestamp(end))]
 missing=required.difference(pd.DatetimeIndex(d.timestamp));extra=pd.DatetimeIndex(d.timestamp).difference(required)
 return {'complete':len(missing)==0 and len(extra)==0,'missing_events':len(missing),'unexpected_events':len(extra),'events':len(d)}

def margin_status(equity,base_qty,mark,tiers=None,liquidation_fee_rate=None):
 if any(not math.isfinite(x) for x in (equity,base_qty,mark)) or base_qty<0 or mark<=0:raise ValueError('invalid margin inputs')
 if tiers is None or liquidation_fee_rate is None:return {'verified':False,'status':'MISSING_TIER_OR_LIQUIDATION_FEE','maintenance':None,'liquidation_estimate':None}
 last=0.;tier=None;n=base_qty*mark
 for t in tiers:
  lo=float(t['min_notional']);hi=float(t['max_notional']);mmr=float(t['maintenance_rate'])
  if not all(math.isfinite(x) for x in (lo,hi,mmr)) or lo!=last or hi<=lo or not 0<=mmr<1:raise ValueError('invalid tier coverage')
  if lo<=n<=hi and tier is None:tier=t
  last=hi
 if tier is None:raise ValueError('position exceeds evidenced tier coverage')
 mmr=float(tier['maintenance_rate']);fee=float(liquidation_fee_rate)
 if not math.isfinite(fee) or not 0<=fee<1-mmr:raise ValueError('invalid liquidation fee')
 cash=equity-n;estimate=max(0.,-cash/(base_qty*(1-mmr-fee))) if base_qty>0 else None
 maintenance=n*mmr
 return {'verified':False,'status':'LINEAR_SINGLE_ASSET_ESTIMATE_NOT_EXCHANGE_LIQUIDATION','maintenance':maintenance,'equity_minus_maintenance':equity-maintenance,'liquidation_estimate':estimate,'safe':equity>maintenance+n*fee,'tier_evidence':tier.get('evidence','UNVERIFIED')}

def okx_public_margin(equity,base_qty,mark,instrument,tiers):
 """OKX SWAP tiers are in contracts (maxSz), not fixed USDT notional."""
 size=float(instrument['ctVal'])
 if instrument.get('ctType')!='linear' or instrument.get('ctValCcy')!='BTC' or not math.isfinite(size) or size<=0:raise ValueError('unsupported public instrument')
 contracts=base_qty/size
 eligible=[x for x in tiers if float(x['minSz'])<=contracts<=float(x['maxSz'])]
 if not eligible:raise ValueError('contract amount outside public tiers')
 tier=min(eligible,key=lambda x:int(x['tier']));notional=base_qty*mark
 return {'status':'CURRENT_PUBLIC_TIER_SNAPSHOT_NOT_HISTORICAL_PIT','contracts':contracts,'tier':tier['tier'],'maintenance':notional*float(tier['mmr']),'initial_margin':notional*float(tier['imr']),'equity_minus_maintenance':equity-notional*float(tier['mmr']),'liquidation_price':None,'liquidation_status':'ACCOUNT_FEE_AND_CROSS_ACCOUNT_STATE_MISSING'}
