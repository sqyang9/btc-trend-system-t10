"""Each virtual sleeve protects its own quantity within the shared net account."""
import json,math,hashlib
from runtime_enhanced.oms import canonical,dispatch,recover
class LegProtection:
 def __init__(self,store,broker):
  self.s=store;self.b=broker
  with store.db:store.db.execute('CREATE TABLE IF NOT EXISTS leg_protection(leg TEXT PRIMARY KEY,qty REAL,stop REAL,status TEXT,broker_id TEXT)')
  with broker.db:broker.db.execute('CREATE TABLE IF NOT EXISTS leg_protection(leg TEXT PRIMARY KEY,qty REAL,stop REAL,status TEXT,broker_id TEXT)')
 def sync(self,leg,mark,stop=None,fail=False):
  pos=self.s.position(leg);old=self.s.db.execute('SELECT * FROM leg_protection WHERE leg=?',(leg,)).fetchone()
  if pos['qty']<=1e-12:
   with self.b.db:self.b.db.execute('DELETE FROM leg_protection WHERE leg=?',(leg,))
   with self.s.db:self.s.db.execute('DELETE FROM leg_protection WHERE leg=?',(leg,));self.s.event('leg_protection_flat',{'leg':leg})
   return
  stop=float(stop if stop is not None else old['stop'] if old else float('nan'))
  if not math.isfinite(stop) or stop<=0 or fail:
   self.s.kill('leg_protection_failure:'+leg)
   req=dict(variant_id='enhanced_mainline_202605',signal_at='protection-failure-'+str(self.s.verify()['events']),leg=leg,side='sell',base_qty=pos['qty'],price=mark,reduce_only=True,data_fresh=False,reason='protection_failure_flatten')
   cid,_=self.s.reserve(req,mark);dispatch(self.s,self.b,cid);self.sync(leg,mark);raise RuntimeError('paper leg flattened after protection failure')
  if old:stop=max(stop,float(old['stop']))
  cid='p'+hashlib.sha256(canonical({'leg':leg,'qty':pos['qty'],'stop':stop}).encode()).hexdigest()[:30]
  for db in (self.b.db,self.s.db):
   with db:db.execute('INSERT OR REPLACE INTO leg_protection VALUES(?,?,?,?,?)',(leg,pos['qty'],stop,'ACTIVE',cid))
  with self.s.db:self.s.event('leg_protection',{'leg':leg,'qty':pos['qty'],'stop':stop,'broker_id':cid})
 def recover(self,mark):
  for leg in ('S1','S2'):
   if self.s.position(leg)['qty']>1e-12:
    row=self.s.db.execute('SELECT * FROM leg_protection WHERE leg=?',(leg,)).fetchone()
    if not row:self.sync(leg,mark,None);raise RuntimeError('missing recoverable '+leg+' protection')
    self.sync(leg,mark,row['stop'])
 def on_bar(self,bar):
  hit=[]
  for row in self.s.db.execute('SELECT * FROM leg_protection').fetchall():
   if float(bar['low'])>row['stop']:continue
   leg=row['leg']
   for order in self.s.pending():
    p=json.loads(order['payload'])
    if p.get('leg')==leg and p['side']=='buy':
     snap=self.b.cancel(order['client_id'])
     if snap:self.s.update(order['client_id'],snap)
     elif order['status']=='INTENT':self.s.status(order['client_id'],'CANCELED')
     else:self.s.status(order['client_id'],'UNKNOWN');self.s.kill('unconfirmed_protection_cancel:'+order['client_id'])
   recover(self.s,self.b);qty=self.s.position(leg)['qty'];price=min(float(bar['open']),row['stop'])
   if qty>0:
    req=dict(variant_id='enhanced_mainline_202605',signal_at=str(bar['timestamp']),leg=leg,side='sell',base_qty=qty,price=price,reduce_only=True,data_fresh=False,reason='leg_protective_stop')
    cid,_=self.s.reserve(req,price);dispatch(self.s,self.b,cid)
   self.sync(leg,float(bar['close']));hit.append(leg)
  return hit
