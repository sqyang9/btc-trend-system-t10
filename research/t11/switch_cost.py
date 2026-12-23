"""Flat-equity cost attribution only, without orders or real funding history."""
import json,sys,hashlib
from pathlib import Path
from collections import Counter
from replay import Gates

def compare(path):
    data=path.read_bytes()
    expected=json.loads((Path(__file__).parent/'results/input.json').read_bytes())
    if hashlib.sha256(data).hexdigest()!=expected['signals_sha256']:raise ValueError('signals mismatch')
    source=json.loads(data)
    events={int(k):v for k,v in source['events'].items()}
    factors={int(k):v for k,v in source['factors'].items()}
    start=min(factors);end=max(factors)+14400
    years=(end-start)/(86400*365.25)
    gate=Gates()
    previous=locked=False
    count=Counter()
    for t in range(start,end,300):
        if t%28800==0 and t>start:
            for rule in ('switch','hold'):
                count[rule+'_saved']+=count[rule+'_btc']
        old=gate.core
        if t in events:gate.update(events[t])
        joint=bool(gate.active)
        locked=bool(gate.core and (joint or locked))
        if joint!=previous and old and gate.core:
            count['to_swap' if joint else 'back_spot']+=1
        previous=joint
        w=gate.weights(factors[t//14400*14400])
        for rule,btc in [('base',0),('switch',0 if joint else gate.core),('hold',0 if locked else gate.core)]:
            swap=gate.core+w['S1']+w['S2']-btc
            for key,weight in [('btc',btc),('swap',swap)]:
                name=rule+'_'+key
                count[name+'_volume']+=abs(weight-count[name])
                count[name]=weight
    out=dict(years=years,to_swap=count['to_swap'],back_spot=count['back_spot'])
    for rule in ('switch','hold'):
        fee=.0015*count[rule+'_btc_volume']+.0011*(count[rule+'_swap_volume']-count['base_swap_volume'])
        units=count[rule+'_saved']
        out[rule]=dict(annual_extra_cost_pct=fee*100/years,annual_saved_funding_pct=units*.01/years,
                       annual_net_pct=(units*.0001-fee)*100/years,break_even_8h_pct=fee*100/units)
    return out

if __name__=='__main__':print(json.dumps(compare(Path(sys.argv[1])),indent=2))
