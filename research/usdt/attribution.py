from compare import *
class One(Sim):
    def __init__(self,event):
        super().__init__('R')
        self.when=int(datetime.fromisoformat(event['UTC']).timestamp())
        self.change=event['tag']
        self.event=event
    def allocate_at(self,row,p):
        self.tag=self.change if self.when==self.t else 'R'
        super().allocate_at(row,p)
        self.tag='R'
class Audit(Sim):
    def __init__(self,tag):
        super().__init__(tag)
        self.gross=0.
        self.last=0.
        self.diff=0.
    def move(self,p):
        self.gross+=(p-self.last)*sum(self.q)*STEP
        self.last=p
    def fill(self,i,n,p,why):
        self.move(p)
        if n>0:assert n*STEP*p<=350+1e-8
        super().fill(i,n,p,why)
        assert min(self.q)>=0
    def bar(self,t,op,high,low,close,row):
        super().bar(t,op,high,low,close,row)
        self.move(close)
        self.diff=max(self.diff,abs(self.end-(self.initial+self.gross-self.fees-self.cost-self.funding)))

def main(folder,out):
    eventlist=[e for e in csv.DictReader((out/'events.csv').open()) if e['tag'] in ('A','B')]
    assert len({e['UTC'] for e in eventlist})==len(eventlist)
    rows=list(pd.read_csv(folder/'closed.csv').itertuples(index=False))
    prices=np.load(folder/'prices.npy').tolist()
    start=int(pd.Timestamp(spec['start']).timestamp());end=int(pd.Timestamp(spec['end']).timestamp())
    known=json.loads((out/'main.json').read_text())
    sims=[One(e) for e in eventlist]
    audits=[Audit(d['tag']) for d in known]
    runs={y:[Sim(d['tag']) for d in known] for y in (2023,2025,2026)}
    starts={int(pd.Timestamp(str(y)+'-01-01T00:00Z').timestamp()):v for y,v in runs.items()}
    active=sims+audits
    for n,(op,hi,lo,cl) in enumerate(prices):
        r=rows[n//48-1] if n and n%48==0 else None
        t=start+n*300
        if t in starts:active+=starts[t]
        for sim in active:sim.bar(t,op,hi,lo,cl,r)
    for s,d in zip(audits,known):
        assert s.diff<1e-5 and s.end==d['final'] and s.kill==d['kill']
    (out/'audit.json').write_text(json.dumps({s.tag:s.diff for s in audits},indent=2))
    events=[]
    for s in sims:
        assert len(s.events)==1 and s.events[0][2]==s.event['leg']
        events.append(dict(s.event,relative_terminal_pct=100*(s.end/known[0]['final']-1),mdd=s.dd*100))
    (out/'attribution.json').write_text(json.dumps(events,indent=2))
    for y,group in runs.items():
        begin=int(pd.Timestamp(str(y)+'-01-01T00:00Z').timestamp())
        (out/f'since{y}.json').write_text(json.dumps([s.result(begin,end) for s in group],indent=2))
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
