"""T11 simulation only. No exchange client, keys, order API or live switch."""
from dataclasses import dataclass, field
from math import isfinite, floor
from budget import allocate

LEGS=('S1','S2')
EXIT=('S2','S1')
EPS=1e-10

def valid(x):
    if type(x) not in (float,int) or not isfinite(x) or x<0:
        raise ValueError('expected finite nonnegative number')
    return x

@dataclass(frozen=True)
class Rules:
    mode: str                          # inverse BTC settlement or linear cross
    reserve: float=.05
    haircut: float=.10
    margin_multiple: float=2.
    stress: float=.05
    trim: float=2.95
    kill: float=3.10
    spot_fee: float=.001
    swap_fee: float=.0006
    slip: float=.0005
    inverse_face: float=100.
    linear_step: float=.0001
    cross_eligible: bool=False         # simulation scenario, never assumed for live
    def __post_init__(self):
        if self.mode not in ('inverse','linear') or type(self.cross_eligible)!=bool:raise ValueError('mode')
        for k,v in vars(self).items():
            if k not in ('mode','cross_eligible'):valid(v)
        if not (0<self.reserve<1 and self.haircut<1 and 0<self.stress<1 and
                1<self.trim<self.kill and self.kill*self.stress<1 and
                self.margin_multiple>0 and min(self.inverse_face,self.linear_step)>0
                and max(self.spot_fee,self.swap_fee,self.slip)<.1):raise ValueError('rules')

@dataclass(frozen=True)
class Intent:
    leg: str
    change: float                       # BTC spot/linear or USD face inverse
    reason: str
    @property
    def reduce_only(self):return self.leg in LEGS and self.change<0

def zeros():return {k:0. for k in LEGS}

@dataclass
class Book:
    rules: Rules
    usd: float=1000.
    btc: float=0.
    units: dict=field(default_factory=zeros)
    basis: dict=field(default_factory=zeros)  # BTC at entry (inverse), USDT (linear)
    pending: Intent|None=None
    halted: bool=False
    exiting: bool=False
    repay: bool=False
    fees: float=0.
    funding: float=0.
    @property
    def inverse(self):return self.rules.mode=='inverse'
    def multiplier(self,p):return 1. if self.inverse else p
    def unreal(self,p):
        q=sum(self.units.values())
        return sum(self.basis.values())*p-q if self.inverse else q*p-sum(self.basis.values())
    def equity(self,p):return self.usd+self.btc*p+self.unreal(p)
    def delta(self,p):
        # Inverse USD PnL = entry BTC basis * price - face.
        return (self.btc+sum((self.basis if self.inverse else self.units).values()))*p
    def check(self,p):
        if not valid(p) or not isfinite(self.usd) or not isfinite(self.btc):raise ValueError('price/balances')
        if set(self.units)!=set(LEGS) or set(self.basis)!=set(LEGS):raise ValueError('legs')
        for k in LEGS:
            if bool(valid(self.units[k]))!=bool(valid(self.basis[k])):raise ValueError('basis mismatch')
    def settle(self,cost,p):
        if self.inverse:self.btc-=cost/p
        else:self.usd-=cost
    def fund(self,rate,p):
        self.check(p)
        if not isfinite(rate):raise ValueError('funding rate')
        cost=rate*sum(self.units.values())*self.multiplier(p)
        self.settle(cost,p)
        self.funding+=cost
    def exhausted(self,p):
        # Necessary condition only. Actual venue maintenance tiers may bind earlier.
        collateral=self.btc*p
        if not self.inverse:collateral=collateral*(1-self.rules.haircut)+self.usd
        return self.equity(p)<=0 or (any(self.units.values()) and collateral+self.unreal(p)<=0)
    def reserve_ratio(self):
        # Linear settlement needs USDT for adverse moves, trading costs and funding.
        return self.rules.reserve if self.inverse else max(self.rules.reserve, 2*self.rules.stress+.02)
    def limit(self,p,spot_value):
        r=self.rules
        # Stress a downward gap d. L_after = L*(1-d)/(1-L*d).
        leverage=min(r.trim,r.kill/(1+(r.kill-1)*r.stress))
        e=self.equity(p)
        pnl=self.unreal(p)
        # Never credit unfilled spot or unrealized gains as extra collateral.
        eligible=spot_value*(1-r.haircut)+min(0.,pnl)
        if not self.inverse:
            if not r.cross_eligible:return 0.
            eligible+=min(self.usd,e*r.reserve)
        # Limit USD face independently from USD delta. Account for inverse UPL.
        headroom=e*leverage-spot_value-(pnl if self.inverse else 0)
        # No credit for positive UPL. Adverse PnL must fit in cash even if
        # the exchange would permit a passive USDT liability.
        settlement=2*e if self.inverse else (self.usd+min(0.,pnl)-.01*e)/(r.stress+.003)
        return max(0.,min(2*e,eligible*r.margin_multiple,headroom,settlement))
    def round_down(self,x):
        step=self.rules.inverse_face if self.inverse else self.rules.linear_step
        return floor(max(0.,x)/step+1e-10)*step
    def propose(self,p,weights,*,rebalance=True,entry_ok=True,stale=0):
        """One intent per reconciled observation. Unknown/pending fills block retries."""
        self.check(p)
        if type(stale)!=int or stale<0:raise ValueError('staleness')
        if set(weights)!={'Core',*LEGS}:raise ValueError('targets')
        core=valid(weights['Core'])
        if core>1:raise ValueError('Core range')
        for k in LEGS:valid(weights[k])
        r=self.rules
        e=self.equity(p)
        if self.exhausted(p):
            self.halted=True
            raise ArithmeticError('collateral exhausted; no simulated fill assumed')
        if self.delta(p)>r.kill*e or self.btc<0:self.halted=True
        if not core or stale>=6 or self.halted:self.exiting=True
        if self.usd<0:self.repay=True
        if self.pending is not None:return None
        def order(k,d,why):
            self.pending=Intent(k,d,why)
            return self.pending
        if self.exiting or self.btc<=EPS:
            for k in EXIT:
                if self.units[k]>0:return order(k,-self.units[k],'exit_first')
            if self.exiting:
                if self.btc>0:return order('Core',-self.btc,'exit_last')
                self.exiting=False
                return None
        if self.repay:
            for k in EXIT:
                if self.units[k]>0:return order(k,-self.units[k],'settlement_exit')
            if self.usd<0:
                qty=(self.reserve_ratio()*e-self.usd)/(p*(1-r.slip)*(1-r.spot_fee))
                return order('Core',-min(qty,self.btc),'cash_repair')
            self.repay=False
            return None
        if stale>=3:
            for k in EXIT:
                if self.units[k]:return order(k,-self.units[k],'stale_exit')
            core=min(.5,core)
        spot=self.btc*p
        wanted=min(core,1-self.reserve_ratio())*e
        allow=rebalance and entry_ok and stale==0 and self.usd>=0
        diff=wanted-spot
        resize=(rebalance and abs(diff)>max(25.,.02*e)) or (stale>=3 and diff<0)
        after=min(spot,wanted) if resize else spot
        cap=self.limit(p,after)
        mult=self.multiplier(p)
        total=sum(self.units.values())
        # Trim actual exposure first; do not reallocate S2 to S1 mid-cycle.
        for k in EXIT:
            if not self.units[k]:continue
            other=total-self.units[k]
            safe=self.round_down(cap/mult-other)
            if self.units[k]>safe+EPS:
                return order(k,safe-self.units[k],'dynamic_trim')
        # Leave headroom on adds so a single small movement does not force
        # another rebalance. Never apply the cushion to emergency reductions.
        if allow:cap=max(0.,cap-.02*e)
        target={}
        for k in LEGS:
            desired=0. if stale>=3 else weights[k]*e
            target[k]=self.round_down(min(desired,cap)/mult)
            cap=max(0.,cap-target[k]*mult)
        for k in EXIT:
            if (rebalance or stale>=3) and target[k]+EPS<self.units[k]:
                return order(k,target[k]-self.units[k],'signal_reduce')
        if resize and diff < -EPS:
            return order('Core',max(-self.btc,diff/p),'resize')
        if not allow:return None
        if resize and diff>0:
            buy=min(diff,max(0.,self.usd-e*self.reserve_ratio())/((1+r.slip)*(1+r.spot_fee)))
            if buy>1e-6:return order('Core',buy/p,'spot_first')
        if self.btc<=EPS or self.usd<e*r.reserve*.5:return None
        for k in LEGS:
            if target[k]>self.units[k]+EPS:return order(k,target[k]-self.units[k],'add')
        return None

    def fill(self,order,p,fraction=1.,terminal=True):
        """Simulated confirmation. Unfilled remainder stays locked until terminal evidence."""
        self.check(p)
        if order is not self.pending or order is None or not 0<valid(fraction)<=1:
            raise ValueError('unmatched fill')
        k=order.leg
        d=order.change*fraction
        r=self.rules
        px=p*(1+r.slip if d>0 else 1-r.slip)
        if k=='Core':
            fee=abs(d)*px*r.spot_fee
            if d>0 and self.usd+EPS<d*px+fee:raise ValueError('spot borrowing')
            if d<0 and self.btc+d<EPS and any(self.units.values()):raise ValueError('open derivatives')
            if self.btc+d < -EPS:raise ValueError('spot overdraft')
            self.btc+=d
            self.usd-=d*px+fee
        else:
            # A previously submitted fill may arrive after Core turns off.
            # Book it unconditionally; the latched exit must unwind it.
            q=self.units[k]
            step=r.inverse_face if self.inverse else r.linear_step
            if abs(d/step-round(d/step))>1e-6:raise ValueError('off-grid fill')
            if q+d < -EPS:raise ValueError('reverse')
            fee=abs(d)*self.multiplier(px)*r.swap_fee
            if d>0:
                self.basis[k]+=d/px if self.inverse else d*px
            else:
                b=self.basis[k]*(-d/q)
                gain=b+d/px if self.inverse else -d*px-b
                if self.inverse:self.btc+=gain
                else:self.usd+=gain
                self.basis[k]-=b
            self.units[k]+=d
            if abs(self.units[k])<EPS:self.units[k]=self.basis[k]=0.
            self.settle(fee,px)
        self.fees+=fee
        if self.usd<0:self.repay=True
        self.pending=None if terminal or fraction==1 else Intent(k,order.change-d,order.reason)
    def cancel_confirmed(self,order):
        if order is None or order is not self.pending:raise ValueError('unmatched cancellation')
        self.pending=None
