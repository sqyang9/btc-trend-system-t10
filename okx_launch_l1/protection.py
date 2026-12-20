"""Durable attached/native per-chunk sleeve stops, child-fill attribution.
Cancels/amends are verified by query; resize only after confirmed manual fills.
"""
import json,hashlib
from .api import APIError
from .common import iso,finite,canonical
from .broker import INST
from .store import TERMINAL
class ProtectionPending(RuntimeError):
 pass

class Protection:
 def __init__(self,store,broker):self.s=store;self.b=broker;self.api=broker.api;self.i=broker.instrument
 def poll(self):
  for old in self.s.active_algos():
   row=self.b.algo_details(old['cid'])
   if not row:
    parent=self.s.order(old['parent']) if old['parent'] else None
    if parent and parent['status'] in ('CANCELED','REJECTED'):self.s.algo_update(old['cid'],status='CANCELED');continue
    if old['status']=='ACTIVE':self.s.algo_update(old['cid'],status='MISSING')
    # Attachment creation and terminal updates may lag. No fake active state.
    continue
   if row.get('instId')!=INST or row.get('side')!='sell' or row.get('slTriggerPxType')!='last' or str(row.get('reduceOnly')).lower()!='true':raise RuntimeError('protective algo specification mismatch')
   state=row['state'];qty=self.i.base(row['sz']);stop=finite(row['slTriggerPx'],True);algo_id=row['algoId']
   if state=='live':
    if qty>old['qty']+1e-9 or stop<old['stop']-float(self.i.tick)-1e-8:raise RuntimeError('unexpected protection quantity/price change')
    self.s.algo_update(old['cid'],qty=qty,stop=stop,status='ACTIVE',algo_id=algo_id)
   elif state=='canceled':self.s.algo_update(old['cid'],status='CANCELED',algo_id=algo_id)
   elif state=='pause':
    self.s.algo_update(old['cid'],status='PAUSED',algo_id=algo_id)
   elif state=='order_failed' and not (row.get('ordIdList') or row.get('ordId')):
    self.s.algo_update(old['cid'],status='REJECTED',algo_id=algo_id)
    with self.s.db:self.s.set('failed_stop_'+old['leg'],max(stop,self.s.meta('failed_stop_'+old['leg'],0)))
   elif state in ('effective','partially_effective','partially_failed','order_failed'):
    children=row.get('ordIdList') or ([row['ordId']] if row.get('ordId') else [])
    if not isinstance(children,list) or not children or not all(isinstance(x,str) and x for x in children):
     self.s.algo_update(old['cid'],status='TRIGGERED',algo_id=algo_id)
     raise ProtectionPending('triggered stop child IDs unavailable')
    children=list(dict.fromkeys(json.loads(old['children'])+children))
    self.s.algo_update(old['cid'],status='TRIGGERED',algo_id=algo_id)
    total=0.
    for oid in children:
     cid='lc'+hashlib.sha256((old['cid']+'|'+oid).encode()).hexdigest()[:28]
     snap=self.b.query_order(ord_id=oid)
     if not snap:raise ProtectionPending('triggered child order unresolved')
     if snap['side']!='sell':raise RuntimeError('unexpected native stop child side')
     total+=snap['filled']
     if total>old['qty']+1e-9:raise RuntimeError('aggregate child fills exceed stop')
     if self.s.db.execute('SELECT 1 FROM orders WHERE ord_id=? AND cid!=?',(oid,cid)).fetchone():raise RuntimeError('child already attributed')
     requested=snap['requested'] or old['qty']
     if not self.s.order(cid):self.s.reserve(cid,old['leg'],'sell',requested,{'native_algo':old['cid'],'ordId':oid},{'execution_at':iso(),'reason':'native_stop_child'})
     self.s.update(cid,snap)
    done=all(self.s.order('lc'+hashlib.sha256((old['cid']+'|'+oid).encode()).hexdigest()[:28])['status'] in TERMINAL for oid in children)
    status='TRIGGERED' if not done else ('PARTIAL' if state.startswith('partially') else 'DONE')
    self.s.algo_update(old['cid'],status=status,algo_id=algo_id,children=canonical(children))
    if not old['children'] or old['children']=='[]':
     with self.s.db:self.s.set('stopped_'+old['leg'],iso())
   else:
    self.s.algo_update(old['cid'],status='UNRECOGNIZED',algo_id=algo_id)
    raise ProtectionPending('unrecognized native stop state')
 def floor(self,leg,meta):
  # Native stops survive refreshes and restarts; ATR expansion must not loosen
  # a stop on an additional slice or on a carry-over of that same position.
  live=[r['stop'] for r in self.s.active_algos(leg) if r['status']=='ACTIVE']
  return max([float(meta.get('initial_stop') or 0),float(meta.get('confirmed_stop') or 0)]+live)
 def remember(self,leg):
  pos=self.s.position(leg)
  if pos['qty']<=0:return
  meta=json.loads(pos['metadata']);floor=self.floor(leg,meta)
  if floor>float(meta.get('confirmed_stop') or 0):
   meta['confirmed_stop']=floor
   with self.s.db:
    self.s.db.execute('UPDATE positions SET metadata=? WHERE leg=?',(canonical(meta),leg))
    self.s.event('confirmed_stop_floor',dict(leg=leg,stop=floor))
 def repair(self):
  for leg in ('S1','S2'):
   pos=self.s.position(leg)
   for row in self.s.active_algos(leg):
    if row['status'] in ('PAUSED','PARTIAL') and not self.s.pending():self.cancel(row)
   if any(row['status']!='ACTIVE' for row in self.s.active_algos(leg)):
    raise ProtectionPending('uncertain coverage '+leg)
   self.resize(leg)
   if pos['qty']>self.covered(leg)+1e-9:
    meta=json.loads(pos['metadata'])
    confirmed=self.s.db.execute('SELECT max(stop) FROM algos WHERE leg=? AND rowid>=(SELECT rowid FROM algos WHERE parent=? LIMIT 1)',(leg,meta.get('origin_cid'))).fetchone()[0]
    floor=max(self.floor(leg,meta),self.s.meta('failed_stop_'+leg,0),confirmed or 0.)
    if floor>=self.b.quote():raise RuntimeError('protective price already crossed')
    self.emergency_cover(leg,floor)
   self.remember(leg)
   if self.s.meta('failed_stop_'+leg):
    with self.s.db:self.s.set('failed_stop_'+leg,0)
 def resize(self,leg):
  excess=self.covered(leg)-self.s.position(leg)['qty']
  for row in self.s.active_algos(leg):
   if excess<=1e-9:break
   if row['status']!='ACTIVE':raise ProtectionPending('cannot resize uncertain stop')
   if row['qty']<=excess+1e-9:self.cancel(row)
   else:self.amend(row,qty=row['qty']-excess)
   excess-=row['qty']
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
  self.poll();raise ProtectionPending('protection amendment not confirmed; no new exposure')
 def cancel(self,row):
  try:self.api.post('/trade/cancel-algos',[{'instId':INST,'algoId':row['algo_id']}])
  except (TimeoutError,APIError):pass
  self.poll();actual=self.b.algo_details(row['cid'])
  if not actual or actual.get('state')!='canceled':raise ProtectionPending('native stop cancellation unconfirmed; do not sell again')
  self.s.algo_update(row['cid'],status='CANCELED')
 def tighten(self,leg,stop):
  for row in self.s.active_algos(leg):
   if row['status']!='ACTIVE':raise RuntimeError('unresolved protection')
   if float(self.i.price(stop))>row['stop']+1e-8:self.amend(row,stop=stop)
  self.remember(leg)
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
   except (TimeoutError,APIError):pass
  self.poll()
  if self.covered(leg)+1e-9<self.s.position(leg)['qty']:raise RuntimeError('emergency protective placement not confirmed')
