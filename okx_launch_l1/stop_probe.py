"""Cloud DEMO only: require an actual native stop child fill; no synthetic receipt."""
from pathlib import Path
import time
from .common import atomic,iso,utc
from .store import Store
from .engine import Engine
from .broker import preflight
def run(client,cfg,source,seconds=300):
 if client.environment!='demo' or cfg['environment']!='demo':raise PermissionError('native fill probe is DEMO only')
 b,before=preflight(client,cfg);client.allow_mutation=True
 out=Path(cfg['state_dir'])/'acceptance'/('native-'+utc().strftime('%Y%m%dT%H%M%S%fZ'));out.mkdir(parents=True,exist_ok=False)
 s=Store(out/'live.sqlite','demo');e=Engine(s,b,dict(cfg,state_dir=str(out)))
 with s.db:s.set('entry_enabled',True)
 passed=False;failure=None;children=[]
 try:
  mark=b.quote();qty=b.instrument.base(b.instrument.contracts(min(100.,cfg['capital_usdt']*.05)/mark));stop=float(b.instrument.price(mark*.9999))
  cid=e.submit('S2','buy',qty,'native-stop-DEMO-probe',0,{'entry_atr':mark*.001,'initial_stop':stop},stop)
  if not cid or s.order(cid)['status']!='FILLED':raise RuntimeError('probe entry not completely filled')
  deadline=time.monotonic()+seconds
  while time.monotonic()<deadline:
   e.p.poll();a=e.aligned_account()
   children=[dict(x) for x in s.db.execute("SELECT * FROM orders WHERE side='sell' AND status='FILLED'") if 'native_algo' in __import__('json').loads(x['body'])]
   if children and s.position('S2')['qty']<1e-10 and a['base_qty']<1e-10:passed=True;break
   time.sleep(2)
  if not passed:failure='native stop did not fill within bounded probe; no PASS fabricated. Retry later on a flat DEMO account.'
 except Exception as x:failure=type(x).__name__+':'+str(x)
 finally:
  if s.quantity()>1e-10:
   s.kill('bounded_demo_native_probe_cleanup')
   try:e.flatten()
   except Exception as x:failure=(failure or '')+'; cleanup unresolved: '+type(x).__name__
  final=e.report(None,[],failure);normal,algos=b.pending_inventory()
  passed=passed and final['account'] is not None and final['account']['base_qty']<1e-10 and not normal and not algos
  receipt={'at':iso(),'environment':'demo','origin':b.origin,'source_contract_sha256':source['contract_sha256'],'account_binding':before['account_binding'],'passed':passed,'native_stop_fill_observed':passed,'children':[{'ord_id':x['ord_id'],'leg':x['leg'],'filled':x['filled'],'cost':x['cost'],'signed_fee_cost':x['fee']} for x in children],'error':failure,'report_dir':str(out),'scope':'DEMO test-only near-market stop; not a change to production strategy stop parameters','journal':s.verify()};atomic(out/'receipt.json',receipt);s.close()
 if not passed:raise RuntimeError('native stop fill gate not passed; inspect DEMO report and actual positions')
 atomic(Path(cfg['state_dir'])/'native_fill_acceptance.json',receipt);return receipt
