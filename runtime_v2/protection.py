"""Persistent paper protection lifecycle; a private exchange adapter is deliberately absent."""
import math,json
from runtime_v2.oms import canonical,dispatch,recover
class Protection:
 def __init__(self,store,broker):
  self.store=store;self.broker=broker
  broker.db.execute('CREATE TABLE IF NOT EXISTS protection(id TEXT PRIMARY KEY,qty REAL,stop REAL,status TEXT)');broker.db.commit()
 def sync(self,mark,stop=None,fail=False):
  a=self.store.account(mark);qty=a['qty'];old=self.store.db.execute('SELECT * FROM protection WHERE id=1').fetchone()
  if qty<=1e-12:
   with self.broker.db:self.broker.db.execute("UPDATE protection SET status='CANCELED' WHERE status='ACTIVE'")
   with self.store.db:self.store.db.execute('DELETE FROM protection');self.store.event('protection_flat',{})
   return
  stop=float(stop if stop is not None else old['stop'] if old else float('nan'))
  if not math.isfinite(stop) or stop<=0:
   self.store.kill('protection_missing');raise RuntimeError('filled position requires an explicit strategy stop')
  if fail:
   self.store.kill('protection_submit_failed')
   req=dict(variant_id='locked_mainline',signal_at='protection-failure-'+str(self.store.verify()['events']),side='sell',base_qty=qty,price=mark,reduce_only=True,data_fresh=False,reason='protection_failure_flatten')
   cid,_=self.store.reserve(req,mark);dispatch(self.store,self.broker,cid);self.sync(mark)
   raise RuntimeError('protection submit failed; paper position flattened')
  cid='p'+__import__('hashlib').sha256(canonical({'qty':qty,'stop':stop}).encode()).hexdigest()[:30]
  # Broker acceptance is recorded before local replacement; retry/restart is idempotent.
  with self.broker.db:
   self.broker.db.execute('INSERT OR REPLACE INTO protection VALUES(?,?,?,?)',(cid,qty,stop,'ACTIVE'))
   self.broker.db.execute("UPDATE protection SET status='CANCELED' WHERE id<>? AND status='ACTIVE'",(cid,))
  with self.store.db:
   self.store.db.execute('INSERT OR REPLACE INTO protection VALUES(1,?,?,?,?)',(qty,stop,'ACTIVE',cid));self.store.event('protection',{'qty':qty,'stop':stop,'broker_id':cid})
 def recover(self,mark):
  row=self.store.db.execute('SELECT * FROM protection WHERE id=1').fetchone()
  if self.store.account(mark)['qty']<=1e-12:return self.sync(mark)
  if not row:self.store.kill('unprotected_recovery');raise RuntimeError('position without recoverable stop')
  br=self.broker.db.execute('SELECT * FROM protection WHERE id=?',(row['broker_id'],)).fetchone()
  if not br or br['status']!='ACTIVE' or abs(br['qty']-self.store.account(mark)['qty'])>1e-8:return self.sync(mark,row['stop'])
 def on_bar(self,bar):
  row=self.store.db.execute('SELECT * FROM protection WHERE id=1').fetchone()
  if not row or row['status']!='ACTIVE' or float(bar['low'])>row['stop']:return False
  # Cancel increases and reconcile before reducing actual filled quantity.
  for o in self.store.pending():
   if json.loads(o['payload'])['side']=='buy':
    snap=self.broker.cancel(o['client_id'])
    if snap:self.store.update(o['client_id'],snap)
  recover(self.store,self.broker)
  qty=self.store.account(float(bar['open']))['qty']
  if qty>0:
   price=min(float(bar['open']),row['stop'])
   req=dict(variant_id='locked_mainline',signal_at=str(bar['timestamp']),side='sell',base_qty=qty,price=price,reduce_only=True,data_fresh=False,reason='protective_stop')
   cid,_=self.store.reserve(req,price);dispatch(self.store,self.broker,cid)
  self.sync(float(bar['close']));return True
