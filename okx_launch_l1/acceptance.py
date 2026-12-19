"""Cloud-only actual demo transport/protection probe. Never uses live credentials.
This probe does not replace a strategy performance validation or a stop-fill observation.
"""
from pathlib import Path
import datetime,json,time
from .common import atomic,iso,utc,LEGS
from .store import Store
from .engine import Engine
from .protection import Protection
from .broker import preflight
def run(client,cfg,source):
 if client.environment!='demo' or cfg['environment']!='demo':raise PermissionError('acceptance probe is demo-only; never runs with live credentials')
 b,before=preflight(client,cfg);client.allow_mutation=True
 out=Path(cfg['state_dir'])/'acceptance'/utc().strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True,exist_ok=False)
 testcfg=dict(cfg,state_dir=str(out));s=Store(out/'live.sqlite','demo');engine=Engine(s,b,testcfg)
 with s.db:s.set('entry_enabled',True);s.set('taker_cost_rate',max(0.,-before['taker_rate_signed']))
 results=[];failure=None
 try:
  for leg in LEGS:
   mark=b.quote();quantity=b.instrument.base(b.instrument.contracts(min(100.,cfg['capital_usdt']*.05)/mark))
   if quantity<=0:raise RuntimeError('demo equity below contract minimum for probe')
   stop=float(b.instrument.price(mark*.95));state={'entry_atr':mark*.01,'initial_stop':stop,'signal_bar_open':iso()}
   cid=engine.submit(leg,'buy',quantity,'demo-probe-'+leg,0,state,stop if leg!='Core' else None)
   if not cid or s.order(cid)['status']!='FILLED':raise RuntimeError('demo entry did not fully fill')
   if leg!='Core':
    engine.p.assert_covered();engine.p.tighten(leg,mark*.96);engine.p.assert_covered()
   sell=engine.submit(leg,'sell',s.position(leg)['qty'],'demo-probe-close-'+leg,1,state,stop)
   a=engine.aligned_account()
   if a['base_qty']>1e-10:raise RuntimeError('demo probe did not close flat')
   normal,algos=b.pending_inventory()
   if normal or algos:raise RuntimeError('demo probe left pending exchange orders')
   results.append({'leg':leg,'open_cid':cid,'close_cid':sell,'open_snapshot':s.order(cid)['status'],'close_snapshot':s.order(sell)['status'],'signed_fee_cost':s.order(cid)['fee']+s.order(sell)['fee'],'native_stop_placed_amended_canceled':leg!='Core','quantity_reconciled':True})
 except Exception as e:
  failure=type(e).__name__+':'+str(e);s.kill('demo_probe_failure')
  try:engine.flatten()
  except Exception:pass
 finally:
  final=engine.report(None,[],failure);receipt={'at':iso(),'origin':b.origin,'environment':'demo','source_contract_sha256':source['contract_sha256'],'tests':results,'passed':failure is None and len(results)==3 and final['account'] is not None and final['account']['base_qty']<1e-10 and not final['pending_orders'],'error':failure,'native_stop_fill_observed':False,'scope':'actual three-leg open/close, signed fees, real-position reconciliation, S1/S2 attached stops/amend/cancel; does not fabricate triggered stop fills or24h Linux observation','journal':s.verify(),'report_dir':str(out)};atomic(out/'receipt.json',receipt);s.close()
 if not receipt['passed']:raise RuntimeError('demo acceptance failed; inspect server private report')
 atomic(Path(cfg['state_dir'])/'demo_acceptance.json',receipt);return receipt
