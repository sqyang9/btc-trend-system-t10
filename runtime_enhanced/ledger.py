"""Enhanced E1 replay ledger; frozen separately from default R2.
Last-completed 4h phase multiplier, S1cap1.5/S2cap1/addonbucket2; all other cash/quantity operations retained.
"""
from __future__ import annotations
from dataclasses import dataclass,field
import math
import pandas as pd

LEGS=('Core','S1','S2')
@dataclass
class Account:
    initial:float=10000.0
    fee_rate:float=0.0006
    cap:float=3.0
    quantity_step:float=0.0
    min_order_usdt:float=0.0
    cash:float=field(init=False)
    qty:dict=field(default_factory=lambda:dict.fromkeys(LEGS,0.0))
    basis:dict=field(default_factory=lambda:dict.fromkeys(LEGS,0.0))
    fees:float=0.0
    realized:float=0.0
    funding:float=0.0
    fills:list=field(default_factory=list)
    def __post_init__(self):
        if not all(math.isfinite(x) and x>0 for x in (self.initial,self.cap)):raise ValueError('invalid account')
        if not math.isfinite(self.fee_rate) or self.fee_rate<0:raise ValueError('invalid fee')
        if any(not math.isfinite(x) or x<0 for x in (self.quantity_step,self.min_order_usdt)):raise ValueError('invalid quantity precision')
        self.cash=self.initial
    def equity(self,mark):return self.cash+sum(self.qty.values())*mark
    def exposure(self,mark):return sum(self.qty.values())*mark/max(self.equity(mark),1e-12)
    def trade_to(self,leg,target,price,time,reason='target',mark=None):
        mark=price if mark is None else mark
        if leg not in LEGS or not all(math.isfinite(x) for x in (target,price,mark)) or min(target,price,mark)<0 or min(price,mark)==0:raise ValueError('invalid trade')
        old=self.qty[leg];target=max(0.,target)
        if target>old:
            # Equity after the fill includes slippage and fees; reserve against real gross exposure.
            equity=self.equity(mark);notional=sum(self.qty.values())*mark
            denom=mark+self.cap*(price*(1+self.fee_rate)-mark)
            allowed=max(0.,(self.cap*equity-notional)/max(denom,1e-12))
            target=min(target,old+allowed)
        if self.quantity_step>0:target=math.floor((target+1e-12)/self.quantity_step)*self.quantity_step
        delta=target-old
        if reason not in ('cap_reduction','strategy_exit','risk_flatten') and abs(delta)*price<=self.min_order_usdt:return None
        if abs(delta)<1e-12:return None
        fee=abs(delta)*price*self.fee_rate;rpnl=0.
        if delta>0:self.basis[leg]=(old*self.basis[leg]+delta*price)/target
        else:rpnl=(-delta)*(price-self.basis[leg]);self.realized+=rpnl
        self.cash-=delta*price+fee;self.fees+=fee;self.qty[leg]=target
        if target<1e-12:self.basis[leg]=0.
        rec={'time':str(time),'leg':leg,'side':'buy' if delta>0 else 'sell','base_qty':abs(delta),'price':price,'fee':fee,'realized_gross':rpnl,'reason':reason,'cash_after':self.cash,'equity_after':self.equity(mark),'exposure_after':self.exposure(mark)}
        self.fills.append(rec);return rec
    def enforce_cap(self,mark,time):
        if self.equity(mark)<=0:raise RuntimeError('insolvent account; trading stopped')
        for leg in reversed(LEGS):
            excess=sum(self.qty.values())*mark-self.cap*self.equity(mark)
            if excess<=1e-8:break
            reduction=min(self.qty[leg],excess/(mark*(1-self.cap*self.fee_rate)))
            self.trade_to(leg,self.qty[leg]-reduction,mark,time,'cap_reduction')
        if self.exposure(mark)>self.cap+1e-7:raise RuntimeError('cap reduction failed')
    def settle_funding(self,rate,mark,time):
        if not math.isfinite(rate) or not math.isfinite(mark) or mark<=0:raise ValueError('unknown funding cannot be zero-filled')
        cost=sum(self.qty.values())*mark*rate;self.cash-=cost;self.funding+=cost
        return {'time':str(time),'rate':rate,'mark':mark,'qty':sum(self.qty.values()),'cost':cost}
    def snapshot(self,mark,time):
        equity=self.equity(mark)
        unreal=sum(self.qty[k]*(mark-self.basis[k]) for k in LEGS)
        error=equity-(self.initial+self.realized+unreal-self.fees-self.funding)
        if abs(error)>max(1e-7,abs(equity)*1e-10):raise RuntimeError('ledger reconciliation failure')
        return {'time':time,'equity':equity,'cash':self.cash,'realized_gross':self.realized,'unrealized':unreal,'fees':self.fees,'funding_cost':self.funding,'reconciliation_error':error,'exposure':self.exposure(mark),**{k+'_qty':self.qty[k] for k in LEGS},**{k+'_x':self.qty[k]*mark/equity for k in LEGS}}

def replay(bundle,spec,initial=10000.,start=None,extra_fee_bps=0.,risk_policy=False):
    d5=bundle['market_5m'].copy();d5['timestamp']=pd.to_datetime(d5.timestamp,utc=True)
    d4=bundle['market_4h'].copy();d4['timestamp']=pd.to_datetime(d4.timestamp,utc=True)
    idx=pd.DatetimeIndex(bundle['index']);end=idx[-1]+pd.Timedelta(hours=4)
    start=idx[0] if start is None else pd.Timestamp(start)
    d5=d5[(d5.timestamp>=start)&(d5.timestamp<end)]
    # Funding is an explicitly absent input by default, never a verified zero.
    account=Account(initial=initial,fee_rate=float(bundle['commission_rate'])+extra_fee_bps/10000.,quantity_step=float(spec.get('quantity_step_btc',.0001)),min_order_usdt=float(spec.get('tolerance_usdt',5.)))
    killed=False;kill_event=None;peak=initial;day_start=initial;day=None
    def guard(mark,time):
        nonlocal killed,kill_event,peak,day_start,day
        if not risk_policy or killed:return
        equity=account.equity(mark);peak=max(peak,equity)
        if day!=time.date():day=time.date();day_start=equity
        reasons=[]
        if equity/peak-1<=-.25:reasons.append('drawdown_25pct')
        if equity/day_start-1<=-.03:reasons.append('daily_loss_3pct')
        if account.exposure(mark)>3+1e-8:reasons.append('actual_exposure_above_cap')
        if reasons:
            killed=True;kill_event={'time':str(time),'reasons':reasons,'equity_before_flatten':equity}
            for leg in LEGS:account.trade_to(leg,0.,mark,time,'risk_flatten')
    events={};active={'S1':None,'S2':None};base_weight={'S1':0.,'S2':0.};core_weight=0.
    def add(t,e):events.setdefault(pd.Timestamp(t),[]).append(e)
    for row in bundle['core_sim']['transitions']:
        add(row['execution_time'],{'leg':'Core','kind':'core','weight':float(row['target_weight'])*float(spec['core_weight']),'price':float(row['fill_price'])})
    if start>idx[0]:
        # Independent starts inherit signal state, never prior cash/quantity or unfinished historical trades.
        prior=idx[idx+pd.Timedelta(hours=4)<=start]
        if len(prior):add(start,{'leg':'Core','kind':'core','weight':float(bundle['core_target_4h'].loc[prior[-1]])*float(spec['core_weight']),'price':None})
    for leg,key in [('S1','s1_gate_plan'),('S2','s2_trade_meta')]:
        plan=bundle[key]
        for n,row in plan.iterrows():
            ent=pd.Timestamp(row.entry_time);ex=pd.Timestamp(row.exit_time)
            weight=float(row.get('addon_weight',1.))*float(spec['sleeve1_weight' if leg=='S1' else 'sleeve2_weight'])
            if ent<start or ent>=end or weight<=0:continue
            if ex<ent:raise ValueError('exit before entry')
            add(ent,{'leg':leg,'kind':'entry','id':str(n),'price':float(row.entry_price),'weight':weight})
            if str(row.exit_reason).lower() not in ('eod','end_of_data','end'):
                add(ex,{'leg':leg,'kind':'exit','id':str(n),'price':float(row.exit_price)})
    scale={k:bundle['atr_scale_'+k.lower()].shift(1).fillna(1.).to_dict() for k in ('S1','S2')}
    phase_s1=bundle.get('enhanced_phase_s1_multiplier');phase_map={} if phase_s1 is None else phase_s1.shift(1).fillna(1.).to_dict()
    output=[]; funding_events=[];fund_seen=set();fund=bundle.get('funding_events');fund_map={} if fund is None else {pd.Timestamp(r.timestamp):r for r in fund.itertuples()}
    for r in d5.itertuples(index=False):
        ts=r.timestamp;mark=float(r.open);guard(mark,ts);account.enforce_cap(mark,ts)
        if ts in fund_map and ts not in fund_seen:
            funding_events.append(account.settle_funding(float(fund_map[ts].rate),float(getattr(fund_map[ts],'mark',mark)),ts));fund_seen.add(ts);account.enforce_cap(mark,ts)
        es=[] if killed else events.get(ts,[])
        # exits before new intents at the same execution timestamp
        for e in sorted(es,key=lambda x:0 if x['kind']=='exit' else 1):
            leg=e['leg'];px=mark if e.get('price') is None else e['price']
            if e['kind']=='exit':
                if active[leg]==e['id']:
                    account.trade_to(leg,0.,px,ts,'strategy_exit',mark);active[leg]=None;base_weight[leg]=0.
            elif e['kind']=='core':core_weight=e['weight']
            elif active[leg] is None:active[leg]=e['id'];base_weight[leg]=e['weight']
        # ATR resize is based only on the last completed 4h candle. S2 consumes residual capacity.
        if not killed and (es or ts.floor('4h')==ts):
            equity=account.equity(mark);targets={'Core':core_weight}
            for leg in ('S1','S2'):
                factor=scale[leg].get(ts.floor('4h'),1.) if spec.get('atr_vol_target_'+leg.lower(),False) else 1.
                targets[leg]=base_weight[leg]*float(factor) if active[leg] else 0.
            if phase_s1 is not None:
                from runtime_enhanced.budget import allocate
                targets=allocate(targets['Core'],targets['S1'],targets['S2'],phase_map.get(ts.floor('4h'),1.))
            residual=3.
            for leg in LEGS:targets[leg]=min(targets[leg],residual);residual-=targets[leg]
            desired={k:targets[k]*equity/mark for k in LEGS}
            for k in LEGS:
                if desired[k]<account.qty[k]:account.trade_to(k,desired[k],mark,ts,'allocation_resize')
            for k in LEGS:
                px=next((e['price'] for e in es if e['leg']==k and e.get('price') is not None and e['kind']!='exit'),mark)
                if desired[k]>account.qty[k]:account.trade_to(k,desired[k],px,ts,'strategy_entry' if any(e['kind']=='entry' and e['leg']==k for e in es) else 'allocation_resize',mark)
        # Mark and any compulsory deleveraging are observable at 5m close.
        close=float(r.close);time=ts+pd.Timedelta(minutes=5);guard(close,time);account.enforce_cap(close,time)
        if time in fund_map and time not in fund_seen:
            funding_events.append(account.settle_funding(float(fund_map[time].rate),float(getattr(fund_map[time],'mark',close)),time));fund_seen.add(time);account.enforce_cap(close,time)
        guard(close,time)
        if time.floor('4h')==time:output.append(account.snapshot(close,time-pd.Timedelta(hours=4)))
    frame=pd.DataFrame(output).set_index('time');fills=pd.DataFrame(account.fills)
    if frame.empty:raise ValueError('empty replay')
    return {'frame':frame,'fills':fills,'funding_events':funding_events,'funding_status':'MISSING_NOT_INCLUDED' if fund is None else 'PROVIDED_UNVERIFIED_MARK_PRICE','margin_status':'GROSS_CAP_ONLY_NO_EXCHANGE_TIER_MODEL','initial_equity':initial,'accounting_mode':'shared_net_equity_quantity_ledger_v2','quantity_step_btc':account.quantity_step,'minimum_model_order_usdt':account.min_order_usdt,'precision_evidence':'2026-10-01 public contract snapshot; historical specification assumed','risk_policy_applied':bool(risk_policy),'kill_event':kill_event}
