"""Independent live state: actual exchange equity, virtual-leg inventory, signed fees.
Never equates a perpetual wallet cash balance with spot cash+BTC valuation.
"""
from pathlib import Path
import sqlite3,json,hashlib,os
from .common import canonical,iso,VARIANT,REVISION,LEGS,finite
TERMINAL={'FILLED','CANCELED','REJECTED'}
class Store:
 def __init__(self,path,environment):
  Path(path).parent.mkdir(parents=True,exist_ok=True);self.db=sqlite3.connect(path,timeout=15);os.chmod(path,0o600);self.db.row_factory=sqlite3.Row
  self.db.execute('PRAGMA journal_mode=WAL');self.db.execute('PRAGMA synchronous=FULL')
  self.db.executescript('''CREATE TABLE IF NOT EXISTS identity(id INTEGER PRIMARY KEY,variant TEXT,revision TEXT,environment TEXT);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT);
CREATE TABLE IF NOT EXISTS positions(leg TEXT PRIMARY KEY,qty REAL,basis REAL,metadata TEXT);
CREATE TABLE IF NOT EXISTS orders(cid TEXT PRIMARY KEY,leg TEXT,side TEXT,qty REAL,body TEXT,intent TEXT,status TEXT,filled REAL DEFAULT 0,cost REAL DEFAULT 0,fee REAL DEFAULT 0,ord_id TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS algos(cid TEXT PRIMARY KEY,parent TEXT,leg TEXT,qty REAL,stop REAL,status TEXT,algo_id TEXT DEFAULT '',children TEXT DEFAULT '[]');
CREATE TABLE IF NOT EXISTS plans(id TEXT PRIMARY KEY,target REAL,done INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS bills(id TEXT PRIMARY KEY,data TEXT);
CREATE TABLE IF NOT EXISTS journal(seq INTEGER PRIMARY KEY AUTOINCREMENT,at TEXT,event TEXT,payload TEXT,parent TEXT,hash TEXT);
''')
  row=self.db.execute('SELECT * FROM identity WHERE id=1').fetchone()
  if row and tuple(row)[1:]!=(VARIANT,REVISION,environment):self.db.close();raise RuntimeError('live state identity/environment mismatch; do not import paper state')
  with self.db:self.db.execute('INSERT OR IGNORE INTO identity VALUES(1,?,?,?)',(VARIANT,REVISION,environment))
  self.verify()
 def close(self):self.db.close()
 def meta(self,key,default=None):
  x=self.db.execute('SELECT value FROM meta WHERE key=?',(key,)).fetchone();return json.loads(x[0]) if x else default
 def set(self,key,value):self.db.execute('INSERT OR REPLACE INTO meta VALUES(?,?)',(key,canonical(value)))
 def event(self,event,data):
  row=self.db.execute('SELECT hash FROM journal ORDER BY seq DESC LIMIT 1').fetchone();parent=row[0] if row else '0'*64;at=iso();s=canonical(data);h=hashlib.sha256((parent+at+event+s).encode()).hexdigest();self.db.execute('INSERT INTO journal(at,event,payload,parent,hash) VALUES(?,?,?,?,?)',(at,event,s,parent,h))
 def verify(self):
  parent='0'*64;n=0
  for row in self.db.execute('SELECT * FROM journal ORDER BY seq'):
   h=hashlib.sha256((parent+row['at']+row['event']+row['payload']).encode()).hexdigest()
   if h!=row['hash'] or parent!=row['parent']:raise RuntimeError('live journal chain invalid')
   parent=h;n+=1
  return {'events':n,'tail_hash':parent}
 def kill(self,reason):
  with self.db:
   reasons=self.meta('kill_reasons',[])
   if reason not in reasons:reasons.append(reason);self.set('kill_reasons',reasons);self.event('persistent_kill',{'reason':reason})
 def position(self,leg):
  if leg not in LEGS:raise ValueError('invalid leg')
  row=self.db.execute('SELECT * FROM positions WHERE leg=?',(leg,)).fetchone()
  if not row:return {'leg':leg,'qty':0.,'basis':0.,'metadata':'{}'}
  d=dict(row)
  # T6 (AUD-026): legacy ledgers may hold sub-nanogram residue; treat it as exactly flat.
  if abs(d['qty'])<1e-9:d['qty']=0.
  return d
 def quantity(self):return sum(self.position(k)['qty'] for k in LEGS)
 def pending(self):return [dict(x) for x in self.db.execute("SELECT * FROM orders WHERE status NOT IN ('FILLED','CANCELED','REJECTED')")]
 def order(self,cid):
  r=self.db.execute('SELECT * FROM orders WHERE cid=?',(cid,)).fetchone();return dict(r) if r else None
 def reserve(self,cid,leg,side,qty,body,intent):
  if leg not in LEGS or side not in ('buy','sell'):raise ValueError('invalid order leg/side')
  finite(qty,True)
  with self.db:
   old=self.order(cid)
   if old:
    if old['body']!=canonical(body) or old['intent']!=canonical(intent):raise RuntimeError('client ID reused with altered payload')
    return False
   self.db.execute('INSERT INTO orders(cid,leg,side,qty,body,intent,status) VALUES(?,?,?,?,?,?,?)',(cid,leg,side,qty,canonical(body),canonical(intent),'INTENT'));self.event('order_intent',{'cid':cid,'leg':leg,'side':side,'base_qty':qty,'body':body,'intent':intent})
  return True
 def status(self,cid,status):
  with self.db:self.db.execute('UPDATE orders SET status=? WHERE cid=?',(status,cid));self.event('order_state',{'cid':cid,'status':status})
 def update(self,cid,snap):
  self.db.execute('BEGIN IMMEDIATE')
  try:
   row=self.order(cid)
   if not row:raise ValueError('unknown order')
   qty=finite(snap['filled']);cost=finite(snap['cost']);fee=finite(snap['fee_cost']);status=snap['status'];dq=qty-row['filled'];dc=cost-row['cost'];df=fee-row['fee']
   if qty<row['filled']-1e-10 or qty>row['qty']+1e-9 or qty<0 or cost<0:raise RuntimeError('invalid/regressing exchange fills')
   if abs(dq)<=1e-12 and abs(dc)>1e-7:raise RuntimeError('cumulative fill cost changed without quantity; explicit accounting reconciliation required')
   if status not in {'OPEN','PARTIAL','FILLED','CANCELED','REJECTED'}:raise ValueError('invalid order state')
   if status=='FILLED' and abs(qty-row['qty'])>1e-9:raise RuntimeError('filled state does not match requested size')
   pos=self.position(row['leg']);signed=dq if row['side']=='buy' else -dq;new=pos['qty']+signed
   if new< -1e-9:raise RuntimeError('fill exceeds owned virtual leg; no short reversal')
   # T6 (AUD-026): snap floating-point residue to exactly flat. The 2026-10-21 kill left
   # S1/S2 at 1.734723475976807e-18 with empty metadata, and data-signal then crashed on
   # meta['entry_time'] every 5 minutes for ten hours. A full close must store qty 0.0.
   if abs(new)<1e-9:new=0.
   state=json.loads(pos['metadata']);intent=json.loads(row['intent'])
   if dq>1e-12:
    basis=(pos['qty']*pos['basis']+dc)/new if signed>0 else pos['basis'] if new>1e-12 else 0.
    if pos['qty']<=1e-12 and signed>0:
     state=dict(intent.get('strategy_state',{}));state.update(entry_price=cost/qty,entry_time=snap.get('first_fill_at') or intent['execution_at'],origin_cid=cid)
    elif signed>0 and state.get('origin_cid')==cid:state['entry_price']=cost/qty
    if new<=1e-12:state={}
    self.db.execute('INSERT OR REPLACE INTO positions VALUES(?,?,?,?)',(row['leg'],max(0.,new),basis,canonical(state)))
    reference=intent.get('reference_price')
    slip=(dc/dq/reference-1)*10000*(1 if signed>0 else -1) if reference else None
    self.event('actual_fill',{'reference_price':reference,'adverse_slippage_bps':slip,'cid':cid,'leg':row['leg'],'signed_base_qty':signed,'delta_cost':dc,'signed_fee_cost':df,'realized_gross':0. if signed>0 else dq*0+(dc-dq*pos['basis'])})
   elif abs(df)>1e-12:self.event('actual_fee_adjustment',{'cid':cid,'signed_fee_cost':df})
   self.db.execute('UPDATE orders SET status=?,filled=?,cost=?,fee=?,ord_id=? WHERE cid=?',(status,qty,cost,fee,snap.get('ord_id',row['ord_id']),cid));self.db.commit()
  except BaseException:self.db.rollback();raise
 def algo(self,cid,parent,leg,qty,stop):
  with self.db:
   self.db.execute('INSERT OR IGNORE INTO algos(cid,parent,leg,qty,stop,status) VALUES(?,?,?,?,?,?)',(cid,parent,leg,qty,stop,'INTENT'));self.event('protection_intent',{'cid':cid,'parent':parent,'leg':leg,'base_qty':qty,'stop':stop})
 def active_algos(self,leg=None):
  q="SELECT * FROM algos WHERE status NOT IN ('CANCELED','DONE','REJECTED')";args=()
  if leg:q+=' AND leg=?';args=(leg,)
  return [dict(x) for x in self.db.execute(q,args)]
 def algo_update(self,cid,**values):
  if not values or set(values)-{'qty','stop','status','algo_id','children'}:raise ValueError('invalid protection state update')
  old=self.db.execute('SELECT * FROM algos WHERE cid=?',(cid,)).fetchone()
  if old and all(old[k]==v for k,v in values.items()):return
  with self.db:self.db.execute('UPDATE algos SET '+','.join(k+'=?' for k in values)+' WHERE cid=?',(*values.values(),cid));self.event('protection_state',{'cid':cid,**values})
