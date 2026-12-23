"""Instantaneous price shocks on independent fresh simulated portfolios."""
import json
from engine import Rules,Book,allocate,LEGS

def shock(mode,drop,stress=.05):
    p=100000.
    b=Book(Rules(mode,stress=stress,cross_eligible=mode=='linear'))
    weights=allocate(1,1,1)
    for _ in range(16):
        order=b.propose(p,weights)
        if not order:break
        b.fill(order,p)
    else:raise RuntimeError('unstable open')
    initial=b.delta(p)/b.equity(p)
    p*=1-drop
    before=b.equity(p)
    x=b.delta(p)/before if before>0 else None
    orders=[]
    low=b.usd
    exhausted=b.exhausted(p)
    if not exhausted:
        for _ in range(16):
            order=b.propose(p,weights,rebalance=False)
            if not order:break
            assert order.change<0
            if order.leg=='Core':assert not any(b.units.values())
            orders.append([order.leg,order.reason])
            b.fill(order,p)
            low=min(low,b.usd)
        else:raise RuntimeError('unstable reduction')
        assert b.halted==(x>b.rules.kill)
        if b.halted:assert b.btc==0 and not any(b.units.values())
        if drop<=b.rules.stress:assert not b.halted
    return dict(mode=mode,stress=stress,drop_pct=round(100*drop),start_x=round(initial,4),
        gap_x=round(x,4) if x else None,after_x=round(b.delta(p)/b.equity(p),4) if not exhausted else None,
        equity_before_orders=round(before,2),lowest_usdt=round(low,2),halted=b.halted if not exhausted else None,
        collateral_exhausted=exhausted,insolvent_at_gap=before<=0,orders=orders)
if __name__=='__main__':
    print(json.dumps([shock(m,d,s) for s in (.05,.10) for m in ('inverse','linear') for d in (.03,.05,.08,.10,.15,.25,.40)],indent=2))
