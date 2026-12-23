"""Offline factorial replay of T10R1 USDT-swap allocation and risk rules."""
import math,sys,json,csv,hashlib
from datetime import datetime,timezone
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from runtime_enhanced.budget import allocate
from okx_launch_l1.engine import CAP_X,EXPOSURE_KILL_X,reduction
assert CAP_X==3 and EXPOSURE_KILL_X==3.10
STEP=.0001
NAMES=['Core','S1','S2']
spec=json.loads((here/'inputs.json').read_text())
def stamp(t):return datetime.fromtimestamp(t,timezone.utc).isoformat()
def cap_for(shock):return min(2.95,3.1/(1+2.1*shock))
def lots(q):return max(0,math.floor(q/STEP+1e-9))
def tick(x):return math.floor(x*10+1e-8)*.1

class Sim:
    def __init__(self,tag,rate=.0001,slip=.0005,coarse=False,stress=None):
        self.tag=tag
        self.fee=.0006
        self.slip=slip
        self.coarse=coarse
        self.stress=stress
        self.rate=rate
        self.cash=self.peak=self.initial=1000.
        self.funding=self.fees=self.cost=self.dd=self.maxlev=0.
        self.q=[0,0,0]
        self.base=0.
        self.stops=[0.,0.,0.]
        self.anchor={}
        self.cap=3.
        self.kill=None
        self.core=0.
        self.c=Counter()
        self.daily=[]
        self.events=[]
        self.top=self.trough=self.peak_at=None
    def eq(self,p):return self.cash+self.base*p
    def fill(self,i,n,p,why):
        if n==0:return
        if self.q[i]+n<0 or (n>0 and self.kill):raise AssertionError('invalid trade')
        px=p*(1+math.copysign(self.slip,n))
        fee=abs(n)*STEP*px*self.fee
        self.cost+=abs(n)*STEP*p*self.slip
        self.fees+=fee
        self.cash-=n*STEP*px+fee
        if self.q[i]==0 and n>0 and i:
            self.anchor[i]=[px,self.atr[i],px]
            self.stops[i]=tick(self.initial_stop[i])
        self.q[i]+=n
        self.base=sum(self.q)*STEP
        self.c[why]+=1
        if self.q[i]==0 and i:
            self.stops[i]=0.
            self.anchor.pop(i,None)
    def risk(self,p):
        if not self.base:return
        e=self.eq(p)
        if e<=0:raise RuntimeError('nonpositive equity')
        x=self.base*p/e
        if x>self.maxlev:self.maxlev=x
        if x>3.10:
            self.kill=stamp(self.t)
            for i in (2,1,0):self.fill(i,-self.q[i],p,'kill')
            return
        if x<=self.cap:return
        for i in (2,1,0):
            excess=self.base*p-self.cap*self.eq(p)
            if excess<=1e-8:break
            if not self.q[i]:continue
            # Repeat reduction if realized slippage consumes the fee-only buffer.
            while self.q[i] and excess>1e-8:
                if self.cap==3:
                    n=round(reduction(self.q[i]*STEP,excess,p,STEP,self.fee)/STEP)
                else:n=math.ceil(excess/(STEP*p*(1-self.cap*self.fee))-1e-8)
                self.fill(i,-min(self.q[i],max(n,1)),p,'trim')
                excess=self.base*p-self.cap*self.eq(p)
    def check_stops(self,p,gap=False):
        for i in (1,2):
            if self.q[i] and p<=self.stops[i]:
                self.fill(i,-self.q[i],p if gap else self.stops[i],'stop')
    def allocate_at(self,row,p):
        c=float(row.core_target)
        exit_now='B' in self.tag and self.core>0 and c==0
        self.core=c
        self.cap=cap_for(self.stress or row.shock) if 'C' in self.tag else 3.
        self.risk(p)
        if self.kill:return
        self.initial_stop=[0,row.S1stop,row.S2stop]
        self.atr=[0,row.S1atr,row.S2atr]
        wants=[c,0.,0.]
        for i in (1,2):
            k=NAMES[i]
            candidate=bool(getattr(row,k))
            if self.q[i]:
                a=self.anchor[i];a[2]=max(a[2],row.high)
                cfg=spec['meta'][k];new=self.stops[i]
                if a[2]-a[0]>=a[1]*cfg['trail_activate_atr']:
                    new=max(new,a[2]-cfg['trail_atr_mult']*self.atr[i])
                if cfg['use_swing_trail']:new=max(new,row.S2swing)
                self.stops[i]=tick(min(a[2],new))
                if self.stops[i]>=p:
                    self.fill(i,-self.q[i],p,'tight');candidate=False
            if exit_now:
                if self.q[i]:
                    self.events.append([stamp(self.t),'linked_exit',k])
                    self.fill(i,-self.q[i],p,'linked_exit')
                continue
            if not self.q[i] and candidate and not c and 'A' in self.tag:
                self.c['blocked_'+k]+=1
                self.events.append([stamp(self.t),'blocked',k])
                candidate=False
            if self.q[i] or (candidate and 0<tick(self.initial_stop[i])<p):
                wants[i]=row.atr_s1 if i==1 else row.atr_s2
        weights=allocate(*wants,row.s1_phase_multiplier)
        equity=self.eq(p)
        target=[lots(weights[k]*equity/p) for k in NAMES]
        for i in range(3):
            n=self.q[i]-target[i]
            if n*STEP*p>5 or (exit_now and i==0 and n>0):self.fill(i,-n,p,'sell')
        for i in range(3):
            while (target[i]-self.q[i])*STEP*p>5:
                allowed=(self.cap*self.eq(p)-self.base*p)/(p*(1+self.cap*.001))
                n=min(target[i]-self.q[i],lots(allowed),lots(350/p))
                if n<=0:break
                self.fill(i,n,p,'buy')
        self.risk(p)
    def bar(self,t,op,high,low,close,row):
        self.t=t
        if self.base:
            if t%28800==0:
                cost=self.base*op*self.rate
                self.cash-=cost;self.funding+=cost
            self.check_stops(op,True)
            self.risk(op)
        if row is not None and not self.kill:self.allocate_at(row,op)
        if self.base:
            if self.coarse:
                self.check_stops(low)
            elif low<=max(self.stops) or self.base*low>self.cap*self.eq(low):
                # Synthetic path on the first downswing. Real gaps at the open are NOT interpolated.
                n=max(1,math.ceil((op-low)/op/.0025))
                for j in range(1,n+1):
                    v=op-(op-low)*j/n if j<n else low
                    self.check_stops(v)
                    self.risk(v)
                    if not self.base:break
            self.risk(close)
        e=self.eq(close)
        if e>self.peak:self.peak=e;self.peak_at=t+300
        dd=e/self.peak-1
        if dd<self.dd:
            self.dd=dd;self.top=self.peak_at;self.trough=t+300
        if (t+300)%86400==0:self.daily.append((t+300,e))
        self.end=e
    def result(self,start,end):
        self.daily.append((end,self.end))
        annual={}
        prev=self.initial
        for t,e in self.daily:
            y=stamp(t-1)[:4]
            if y not in annual:annual[y]=[prev,e]
            annual[y][1]=e;prev=e
        return dict(tag=self.tag,final=self.end,multiple=self.end/self.initial,
            total_pct=(self.end/self.initial-1)*100,cagr=100*((self.end/self.initial)**(31557600/(end-start))-1),
            mdd=self.dd*100,peak=stamp(self.top or start),trough=stamp(self.trough or start),kill=self.kill,
            fees=self.fees,funding=self.funding,slippage=self.cost,max_pre_guard=self.maxlev,counts=dict(self.c),
            annual={y:100*(b/a-1) for y,(a,b) in annual.items()})

def run(folder,out,case):
    def check(path,k):assert hashlib.sha256(path.read_bytes()).hexdigest()==spec[k]
    check(folder/'closed.csv','closed');check(folder/'prices.npy','ohlc')
    rows=list(pd.read_csv(folder/'closed.csv').itertuples(index=False))
    prices=np.load(folder/'prices.npy').tolist()
    start=int(pd.Timestamp(spec['start']).timestamp())
    end=int(pd.Timestamp(spec['end']).timestamp())
    tags=['R','A','B','C','AB','AC','BC','ABC']
    kwargs=dict(main={},zero={'rate':0.},negative={'rate':-.00005},cost={'slip':.001},
        coarse={'coarse':True},fixed5={'stress':.05},fixed10={'stress':.10})[case]
    if case.startswith('fixed'):tags=['C','ABC']
    sims=[Sim(tag,**kwargs) for tag in tags]
    for n,(op,hi,lo,cl) in enumerate(prices):
        r=rows[n//48-1] if n and n%48==0 else None
        t=start+n*300
        for sim in sims:sim.bar(t,op,hi,lo,cl,r)
    results=[s.result(start,end) for s in sims]
    (out/(case+'.json')).write_text(json.dumps(results,indent=2,allow_nan=False))
    for d in results:print(case,d['tag'],round(d['multiple'],3),round(d['cagr'],2),round(d['mdd'],2),d['kill'])
    if case=='main':
        with (out/'daily.csv').open('w') as f:
            w=csv.writer(f);w.writerow(['UTC']+tags)
            for r in zip(*(s.daily for s in sims),strict=True):w.writerow([stamp(r[0][0])]+[round(x[1],5) for x in r])
        with (out/'events.csv').open('w') as f:
            w=csv.writer(f);w.writerow(['tag','UTC','action','leg'])
            for s in sims:
                for ev in s.events:w.writerow([s.tag]+ev)
if __name__=='__main__':
    for case in sys.argv[3:]:run(Path(sys.argv[1]),Path(sys.argv[2]),case)
