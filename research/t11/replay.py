"""Offline comparison. Synthetic funding, single price proxy, no exchange I/O."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import csv,json,sys
from engine import Book,Rules,LEGS,EXIT,allocate
from dataclasses import dataclass,field

@dataclass
class Gates:
    core:float=0.
    active:dict=field(default_factory=dict)
    blocked:Counter=field(default_factory=Counter)
    def update(self,events):
        for leg,w,*_ in events:
            if leg=='Core':self.core=w
        if self.core==0:
            self.active.clear()
        for leg,w,key,*_ in events:
            if leg in LEGS and not w and self.active.get(leg,(None,))[0]==key:
                self.active.pop(leg)
        for leg,w,key,*_ in events:
            if leg in LEGS and w:
                if self.core==0:self.blocked[leg]+=1
                elif leg not in self.active:self.active[leg]=(key,w)
    def weights(self,factors):
        a,b,phase=factors
        return allocate(self.core,a*self.active.get('S1',(None,0))[1],
                         b*self.active.get('S2',(None,0))[1],phase)

class Simulation:
    def __init__(self,rules,rate,initial=1000.):
        self.book=Book(rules,initial)
        self.gates=Gates()
        self.initial=self.peak=initial
        self.rate=rate
        self.dd=self.max_x=0.
        self.halt_at=None
        self.count=Counter()
        self.timeline=[]
        self.weights=allocate(0,0,0)
        self.low_cash=initial
    def run_orders(self,p,ts,resize,exit_prices=None):
        b=self.book
        added=set()
        for _ in range(24):
            o=b.propose(p,self.weights,rebalance=resize)
            if not o:break
            if o.change>0 and o.leg in added:
                b.cancel_confirmed(o)
                break
            if o.change>0:added.add(o.leg)
            if o.leg=='Core' and o.change<0 and not self.gates.core:
                assert not any(b.units.values())
            if o.leg in LEGS and o.change>0:
                assert self.gates.core>0 and b.btc>0
            px=(exit_prices or {}).get(o.leg,p) if o.change<0 else p
            before=b.equity(px)
            b.fill(o,px)
            if b.equity(px)>before+1e-7:raise RuntimeError('fill created equity')
            self.low_cash=min(self.low_cash,b.usd)
            self.count[o.reason]+=1
            if o.reason=='dynamic_trim':added.add(o.leg)
            if b.halted and self.halt_at is None:self.halt_at=ts
        else:raise RuntimeError(('unstable cycle',ts))
        if self.gates.core==0 and (any(b.units.values()) or b.btc>1e-10):
            raise RuntimeError('orphan')
        if b.equity(p)<=0 or b.btc<0:raise RuntimeError(('insolvency',ts))
    def guard(self,p,t):
        b=self.book
        e=b.equity(p)
        if e<=0:raise RuntimeError(('insolvency',t))
        x=b.delta(p)/e
        self.max_x=max(self.max_x,x)
        if b.usd<0 or b.btc<0 or b.repay or x>b.rules.kill or (any(b.units.values()) and
                sum(b.units.values())*b.multiplier(p)>b.limit(p,b.btc*p)+1e-8):
            self.run_orders(p,t,False)
    def step(self,t,p,close,events,factors):
        b=self.book
        if t%28800==0 and any(b.units.values()):
            b.fund(self.rate,p)
            self.low_cash=min(self.low_cash,b.usd)
        self.guard(p,t)
        for k in list(self.gates.active):
            if not b.units[k]:self.gates.active.pop(k)
        if events or t%14400==0:
            old=self.gates.active.copy()
            exits={k:price[0] for k,w,i,*price in events if k in LEGS and not w and
                   old.get(k,(None,))[0]==i and price}
            self.gates.update(events)
            if not self.gates.core and any(b.units.values()):self.count['core_forced_windows']+=1
            self.weights=self.gates.weights(factors)
            self.run_orders(p,t,True,exits)
            # No catch-up entry after an unfilled signal, or re-entry after full trim.
            for k in list(self.gates.active):
                if not b.units[k]:self.gates.active.pop(k)
        self.guard(close,t+300)
        for k in list(self.gates.active):
            if not b.units[k]:self.gates.active.pop(k)
        e=b.equity(close)
        self.peak=max(self.peak,e)
        self.dd=min(self.dd,e/self.peak-1)
        if (t+300)%86400==0:self.timeline.append((t+300,e))
        self.end=e
        if b.usd<0:raise RuntimeError(('unresolved settlement',t))
    def result(self):
        b=self.book
        return dict(mode=b.rules.mode,stress=b.rules.stress,reserve_ratio=b.reserve_ratio(),simulation_only=True,rate_per_8h=self.rate,
            start=self.initial,end=round(self.end,2),min_cash=round(self.low_cash,2),
            max_drawdown_pct=round(100*self.dd,2),max_delta_before_guard=round(self.max_x,5),
            fees=round(b.fees,2),funding=round(b.funding,2),halt_at=self.halt_at,
            blocked_by_core=dict(self.gates.blocked),counts=dict(self.count))

def run(folder,out,stress=.05):
    raw=json.loads((folder/'signals.json').read_bytes())
    ev={int(t):v for t,v in raw['events'].items()}
    factors={int(t):v for t,v in raw['factors'].items()}
    sims=[Simulation(Rules(m,stress=stress,cross_eligible=m=='linear'),rate)
          for m in ('inverse','linear') for rate in (0.,.0001)]
    with (folder/'bars.csv').open() as f:
        reader=csv.reader(f);next(reader)
        for stamp,op,cl in reader:
            t=int(datetime.fromisoformat(stamp).timestamp())
            event=ev.get(t,())
            fac=factors[t//14400*14400]
            for sim in sims:sim.step(t,float(op),float(cl),event,fac)
    with (out/'daily.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['close_utc']+[s.book.rules.mode+'_'+str(s.rate) for s in sims])
        for row in zip(*(s.timeline for s in sims),strict=True):
            w.writerow([datetime.fromtimestamp(row[0][0],timezone.utc).isoformat()]+[round(x[1],4) for x in row])
    print(json.dumps([s.result() for s in sims],indent=2,allow_nan=False))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]) if len(sys.argv)>3 else .05)
