"""Durable attached/native per-chunk sleeve stops, child-fill attribution.
Cancels/amends are verified by query; protective quantity is reduced before manual sells.
"""
import json,hashlib
from .api import APIError
from .common import iso,finite,canonical
from .broker import INST
from .store import TERMINAL
class Protection:
 def __init__(self,store,broker):self.s=store;self.b=broker;self.api=broker.api;self.i=broker.instrument
 def poll(self):
  for old in self.s.active_algos():
   row=self.b.algo_details(old['cid'])
   if not row:
    parent=self.s.order(old['parent']) if old['parent'] else None
    if parent and parent['status'] in ('CANCELED','REJECTED'):self.s.algo_update(old['cid'],status='CANCELED');continue
    # Attachment creation and terminal updates may lag. No fake active state.
    continue
   if row.get('instId')!=INST or row.get('side')!='sell' or row.get('slTriggerPxType')!='last' or str(row.get('reduceOnly')).lower()!='true':raise RuntimeError('protective algo specification mismatch')
   state=row['state'];qty=self.i.base(row['sz']);stop=finite(row['slTriggerPx'],True);algo_id=row['algoId']
   if state=='live':
    if qty>old['qty']+1e-9 or stop<old['stop']-float(self.i.tick)-1e-8:raise RuntimeError('unexpected protection quantity/price change')
    self.s.algo_update(old['cid'],qty=qty,stop=stop,status='ACTIVE',algo_id=algo_id)
   elif state=='canceled':self.s.algo_update(old['cid'],status='CANCELED',algo_id=algo_id)
   elif state=='effective':
    children=row.get('ordIdList') or ([row['ordId']] if row.get('ordId') else [])
    if not children:raise RuntimeError('triggered stop child IDs unavailable; reconcile before trading')
    for oid in children:
     cid='lc'+hashlib.sha256((old['cid']+'|'+oid).encode()).hexdigest()[:28]
     snap=self.b.query_order(ord_id=oid)
     if not snap:raise RuntimeError('triggered child order unresolved')
     if snap['side']!='sell':raise RuntimeError('unexpected native stop child side')
     # A conditional SL here has exactly one child; split TP not supported.
     if len(children)!=1:raise RuntimeError('unsupported split protective child order')
     if not self.s.order(cid):self.s.reserve(cid,old['leg'],'sell',old['qty'],{'native_algo':old['cid'],'ordId':oid},{'execution_at':iso(),'reason':'native_stop_child'})
     self.s.update(cid,snap)
    done=all(self.s.order('lc'+hashlib.sha256((old['cid']+'|'+oid).encode()).hexdigest()[:28])['status'] in TERMINAL for oid in children)
    self.s.algo_update(old['cid'],status='DONE' if done else 'TRIGGERED',algo_id=algo_id,children=canonical(children))
    with self.s.db:self.s.set('stopped_'+old['leg'],iso())
   else:self.s.algo_update(old['cid'],status='REJECTED',algo_id=algo_id);raise RuntimeError('native protective algo failed: '+state)
 def covered(self,leg):return sum(x['qty'] for x in self.s.active_algos(leg) if x['status']=='ACTIVE')
 def assert_covered(self):
  for leg in ('S1','S2'):
   if abs(self.covered(leg)-self.s.position(leg)['qty'])>1e-9:raise RuntimeError('unconfirmed sleeve stop coverage: '+leg)
 def amend(self,row,qty=None,stop=None):
  qty=row['qty'] if qty is None else qty;stop=max(row['stop'],row['stop'] if stop is None else stop);body={'instId':INST,'algoId':row['algo_id'],'cxlOnFail':False,'newSz':self.i.sz(qty),'newSlTriggerPx':self.i.price(stop),'newSlOrdPx':'-1'}
  if self.i.contracts(qty)<=0:return self.cancel(row)
  # Desired state persisted before sending. A timeout is never silently assumed success.
  with self.s.db:self.s.event('protection_amend_intent',{'cid':row['cid'],'base_qty':qty,'stop':stop})
  try:self.api.post('/trade/amend-algos',body)
  except (TimeoutError,APIError):pass
  actual=self.b.algo_details(row['cid'])
  if actual and actual.get('state')=='live' and abs(self.i.base(actual['sz'])-qty)<1e-9 and abs(float(actual['slTriggerPx'])-float(body['newSlTriggerPx']))<1e-8:
   self.s.algo_update(row['cid'],qty=qty,stop=float(actual['slTriggerPx']),status='ACTIVE');return
  self.poll();raise RuntimeError('protection amendment not confirmed; no new exposure')
 def cancel(self,row):
  try:self.api.post('/trade/cancel-algos',[{'instId':INST,'algoId':row['algo_id']}])
  except (TimeoutError,APIError):pass
  self.poll();actual=self.b.algo_details(row['cid'])
  if not actual or actual.get('state')!='canceled':raise RuntimeError('native stop cancellation unconfirmed; do not sell again')
  self.s.algo_update(row['cid'],status='CANCELED')
 def tighten(self,leg,stop):
  for row in self.s.active_algos(leg):
   if row['status']!='ACTIVE':raise RuntimeError('unresolved protection')
   if float(self.i.price(stop))>row['stop']+1e-8:self.amend(row,stop=stop)
 def prepare_reduction(self,leg,quantity):
  if leg=='Core':return
  if quantity>self.s.position(leg)['qty']+1e-9:raise RuntimeError('reduction exceeds owned sleeve')
  remain=quantity
  for row in self.s.active_algos(leg):
   if row['status']!='ACTIVE':raise RuntimeError('unresolved protection while reducing')
   part=min(remain,row['qty'])
   if part<=1e-12:continue
   if part>=row['qty']-1e-10:self.cancel(row)
   else:self.amend(row,qty=row['qty']-part)
   remain-=part
  # Remaining uncovered *owned* quantity may be closed during kill recovery.
  # Every possibly live algo was reconciled/canceled above; unknown ones block here.
  if remain>self.s.position(leg)['qty']+1e-9:raise RuntimeError('reduction exceeds owned sleeve')
 def emergency_cover(self,leg,stop):
  # Handles canceled partially filled market entry whose attachment never materialized.
  missing=self.s.position(leg)['qty']-self.covered(leg)
  if missing<=1e-10:return
  if any(x['parent'] and x['status']=='INTENT' for x in self.s.active_algos(leg)):raise RuntimeError('attached stop outcome unresolved; never double-protect by blindly posting fallback')
  row=next((x for x in self.s.active_algos(leg) if not x['parent'] and x['status']=='INTENT'),None)
  cid=row['cid'] if row else 'lf'+hashlib.sha256((self.s.meta('cohort')+'|'+leg+'|'+str(self.s.meta('emergency_generation',0))).encode()).hexdigest()[:28]
  if not row:
   self.s.algo(cid,'',leg,missing,float(self.i.price(stop)))
   with self.s.db:self.s.set('emergency_generation',self.s.meta('emergency_generation',0)+1)
   body={'instId':INST,'tdMode':'cross','side':'sell','posSide':'net','ordType':'conditional','sz':self.i.sz(missing),'reduceOnly':True,'algoClOrdId':cid,'slTriggerPx':self.i.price(stop),'slOrdPx':'-1','slTriggerPxType':'last'}
   try:self.api.post('/trade/order-algo',body)
   except APIError:self.s.algo_update(cid,status='REJECTED');raise
   except TimeoutError:pass
  self.poll()
  if self.covered(leg)+1e-9<self.s.position(leg)['qty']:raise RuntimeError('emergency protective placement not confirmed')
