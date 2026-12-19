"""Durable, long-only OMS. SQLite state is authoritative; broker state is independent."""
from __future__ import annotations
import sqlite3,json,hashlib,datetime,math
from decimal import Decimal,ROUND_DOWN
from pathlib import Path
from runtime_enhanced.identity import VARIANT,REVISION

class Contract:
 def __init__(self,contract_size,step,min_amount=0.,min_notional=0.,linear=True):
  if not linear or any(not math.isfinite(float(x)) or float(x)<0 for x in (contract_size,step,min_amount,min_notional)) or min(contract_size,step)<=0:raise ValueError('invalid linear contract metadata')
  self.size=Decimal(str(contract_size));self.step=Decimal(str(step));self.minimum=Decimal(str(min_amount));self.min_notional=Decimal(str(min_notional))
 def contracts(self,base_qty,price):
  if not math.isfinite(float(base_qty)) or not math.isfinite(float(price)) or min(base_qty,price)<0 or price==0:raise ValueError('invalid sizing input')
  n=(Decimal(str(base_qty))/self.size/self.step).to_integral_value(rounding=ROUND_DOWN)*self.step
  if n<self.minimum or n*self.size*Decimal(str(price))<self.min_notional:return 0.
  return float(n)
 def base(self,contracts):return float(Decimal(str(contracts))*self.size)

def canonical(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
class Store:
 def __init__(self,path,initial=10000.):
  Path(path).parent.mkdir(parents=True,exist_ok=True);self.db=sqlite3.connect(path,timeout=15)
  self.db.row_factory=sqlite3.Row;self.db.execute('PRAGMA journal_mode=WAL');self.db.execute('PRAGMA synchronous=FULL')
  self.db.executescript('''CREATE TABLE IF NOT EXISTS account(id INTEGER PRIMARY KEY CHECK(id=1),initial REAL,cash REAL,qty REAL,basis REAL,peak REAL,killed INTEGER,kill_reason TEXT);
CREATE TABLE IF NOT EXISTS orders(client_id TEXT PRIMARY KEY,payload TEXT,status TEXT,filled REAL DEFAULT 0,average REAL DEFAULT 0,fees REAL DEFAULT 0);
CREATE TABLE IF NOT EXISTS journal(seq INTEGER PRIMARY KEY AUTOINCREMENT,at TEXT,event TEXT,payload TEXT,parent TEXT,hash TEXT);
CREATE TABLE IF NOT EXISTS protection(id INTEGER PRIMARY KEY CHECK(id=1),qty REAL,stop REAL,status TEXT,broker_id TEXT);
CREATE TABLE IF NOT EXISTS positions(leg TEXT PRIMARY KEY,qty REAL,basis REAL,metadata TEXT);
''')
  with self.db:self.db.execute('INSERT OR IGNORE INTO account VALUES(1,?,?,0,0,?,0,?)',(initial,initial,initial,''))
  self.db.execute('CREATE TABLE IF NOT EXISTS engine_identity(id INTEGER PRIMARY KEY,variant TEXT,revision TEXT)')
  old=self.db.execute('SELECT * FROM engine_identity WHERE id=1').fetchone()
  if old and (old['variant']!=VARIANT or old['revision']!=REVISION):self.db.close();raise RuntimeError('state identity/revision mismatch')
  if not old and self.db.execute('SELECT count(*) FROM orders').fetchone()[0]:self.db.close();raise RuntimeError('refuse importing unbound historical orders')
  with self.db:self.db.execute('INSERT OR IGNORE INTO engine_identity VALUES(1,?,?)',(VARIANT,REVISION))
 def close(self):self.db.close()
 def event(self,event,payload):
  prior=self.db.execute('SELECT hash FROM journal ORDER BY seq DESC LIMIT 1').fetchone();parent=prior['hash'] if prior else '0'*64
  at=datetime.datetime.now(datetime.timezone.utc).isoformat();p=canonical(payload);h=hashlib.sha256((parent+at+event+p).encode()).hexdigest()
  self.db.execute('INSERT INTO journal(at,event,payload,parent,hash) VALUES(?,?,?,?,?)',(at,event,p,parent,h))
 def account(self,mark):
  a=dict(self.db.execute('SELECT * FROM account WHERE id=1').fetchone());a['equity']=a['cash']+a['qty']*mark;a['exposure']=a['qty']*mark/max(a['equity'],1e-12);return a
 def position(self,leg):
  r=self.db.execute('SELECT * FROM positions WHERE leg=?',(leg,)).fetchone()
  if r:return dict(r)
  a=dict(self.db.execute('SELECT * FROM account WHERE id=1').fetchone());others=self.db.execute('SELECT coalesce(sum(qty),0) FROM positions').fetchone()[0]
  return {'leg':leg,'qty':max(0.,a['qty']-others) if leg=='Portfolio' else 0.,'basis':a['basis'],'metadata':'{}'}
 def pending(self):return [dict(x) for x in self.db.execute("SELECT * FROM orders WHERE status IN ('INTENT','SENT','UNKNOWN','OPEN','PARTIAL')")]
 def reserve(self,request,mark,cap=3.,max_entry_notional=350.):
  if request.get('variant_id')!=VARIANT:raise ValueError('variant not approved for this engine')
  if request.get('side') not in ('buy','sell'):raise ValueError('invalid side')
  if any(not math.isfinite(float(request[k])) or float(request[k])<=0 for k in ('base_qty','price')):raise ValueError('invalid request')
  request=dict(request);request.setdefault('strategy_revision',REVISION)
  if request['strategy_revision']!=REVISION:raise ValueError('request revision mismatch')
  payload=canonical(request);identity={k:request.get(k) for k in ('variant_id','strategy_revision','signal_at','leg','side','reason','generation')};cid='t'+hashlib.sha256(canonical(identity).encode()).hexdigest()[:30]
  self.db.execute('BEGIN IMMEDIATE')
  try:
   old=self.db.execute('SELECT * FROM orders WHERE client_id=?',(cid,)).fetchone()
   if old:
    if json.loads(old['payload']) != request:raise RuntimeError('intent identity reused with changed payload; explicit new generation required')
    self.db.commit();return cid,False
   a=self.account(mark);pending=self.pending()
   if request['side']=='buy' and any(x['status']=='UNKNOWN' for x in pending):raise RuntimeError('unresolved order; reconcile first')
   if request['side']=='buy':
    if a['killed']:raise RuntimeError('persistent kill switch: '+a['kill_reason'])
    if not request.get('data_fresh',False):raise RuntimeError('stale data')
    if request['base_qty']*request['price']>max_entry_notional+1e-8:raise RuntimeError('entry size cap')
    reserve=0.;fees=0.
    for o in pending:
     p=json.loads(o['payload'])
     if p['side']=='buy':reserve+=max(0.,p['base_qty']-o['filled'])*max(mark,p['price']);fees+=max(0.,p['base_qty']-o['filled'])*p['price']*.001
    amount=request['base_qty']*max(mark,request['price']);newfee=request['base_qty']*request['price']*.001
    if a['equity']<=0 or a['qty']*mark+reserve+amount>cap*(a['equity']-fees-newfee)+1e-8:raise RuntimeError('actual plus pending exposure exceeds cap')
   else:
    leg=request.get('leg','Portfolio');leg_reserved=sum(max(0.,json.loads(x['payload'])['base_qty']-x['filled']) for x in pending if json.loads(x['payload'])['side']=='sell' and json.loads(x['payload']).get('leg','Portfolio')==leg)
    if request['base_qty']>self.position(leg)['qty']-leg_reserved+1e-8:raise RuntimeError('reduction exceeds leg quantity')
    reserved=sum(max(0.,json.loads(x['payload'])['base_qty']-x['filled']) for x in pending if json.loads(x['payload'])['side']=='sell')
    if not request.get('reduce_only') or request['base_qty']>a['qty']-reserved+1e-8:raise RuntimeError('invalid reduction')
   self.db.execute('INSERT INTO orders(client_id,payload,status) VALUES(?,?,?)',(cid,payload,'INTENT'));self.event('intent',{'client_id':cid,'request':request});self.db.commit();return cid,True
  except BaseException:self.db.rollback();raise
 def status(self,cid,status):
  with self.db:self.db.execute('UPDATE orders SET status=? WHERE client_id=?',(status,cid));self.event('order_status',{'client_id':cid,'status':status})
 def update(self,cid,snapshot):
  self.db.execute('BEGIN IMMEDIATE')
  try:
   row=self.db.execute('SELECT * FROM orders WHERE client_id=?',(cid,)).fetchone()
   if not row:raise ValueError('unknown intent')
   req=json.loads(row['payload']);filled=float(snapshot['filled']);avg=float(snapshot.get('average',req['price']));fees=float(snapshot['fees'])
   if not all(math.isfinite(x) for x in (filled,avg,fees)) or filled<row['filled']-1e-12 or filled>req['base_qty']+1e-9 or fees<row['fees']-1e-9 or avg<=0:raise ValueError('invalid or regressing broker update')
   dq=filled-row['filled'];cost=filled*avg-row['filled']*row['average'];df=fees-row['fees'];a=self.account(req['price'])
   if dq>1e-12:
    signed=dq if req['side']=='buy' else -dq;qty=a['qty']+signed
    if qty< -1e-8:raise RuntimeError('fill would reverse position')
    basis=(a['qty']*a['basis']+cost)/qty if signed>0 else a['basis'] if qty>1e-12 else 0.
    leg=req.get('leg','Portfolio');pos=self.position(leg);lqty=pos['qty']+signed
    if lqty < -1e-8:raise RuntimeError('leg fill would reverse position')
    lbasis=(pos['qty']*pos['basis']+cost)/lqty if signed>0 else pos['basis'] if lqty>1e-12 else 0.
    if pos['qty']<=1e-12 and signed>0:
     state=dict(req.get('strategy_state',{}));state['entry_price']=avg;meta=canonical(state)
    else:meta=pos['metadata']
    self.db.execute('INSERT OR REPLACE INTO positions VALUES(?,?,?,?)',(leg,max(0.,lqty),lbasis,meta))
    # A specific leg reduction changes the remaining portfolio cost basis.
    legs=self.db.execute('SELECT qty,basis FROM positions').fetchall();accounted=sum(x['qty'] for x in legs)
    unassigned=max(0.,qty-accounted);basis=(sum(x['qty']*x['basis'] for x in legs)+unassigned*basis)/qty if qty>1e-12 else 0.
    self.db.execute('UPDATE account SET cash=?,qty=?,basis=? WHERE id=1',(a['cash']-(cost if signed>0 else -cost)-df,max(0.,qty),basis));self.event('fill',{'client_id':cid,'leg':leg,'delta_base_qty':signed,'cost':cost,'fee':df})
   elif abs(df)>1e-12:
    self.db.execute('UPDATE account SET cash=cash-? WHERE id=1',(df,));self.event('fee_adjustment',{'client_id':cid,'fee':df})
   status=snapshot['status']
   if status not in ('OPEN','PARTIAL','FILLED','CANCELED','REJECTED'):raise ValueError('invalid broker status')
   if status=='FILLED' and abs(filled-req['base_qty'])>1e-8:raise ValueError('FILLED requires total requested quantity')
   self.db.execute('UPDATE orders SET status=?,filled=?,average=?,fees=? WHERE client_id=?',(status,filled,avg,fees,cid));self.event('reconcile',{'client_id':cid,'snapshot':snapshot});self.db.commit()
  except BaseException:self.db.rollback();raise
 def kill(self,reason):
  with self.db:self.db.execute('UPDATE account SET killed=1,kill_reason=? WHERE id=1',(reason,));self.event('kill',{'reason':reason})
 def verify(self):
  parent='0'*64
  for r in self.db.execute('SELECT * FROM journal ORDER BY seq'):
   h=hashlib.sha256((parent+r['at']+r['event']+r['payload']).encode()).hexdigest()
   if r['parent']!=parent or r['hash']!=h:raise RuntimeError('journal chain invalid')
   parent=h
  return {'events':self.db.execute('SELECT count(*) FROM journal').fetchone()[0],'tail_hash':parent}

class PaperBroker:
 def __init__(self,path):
  self.db=sqlite3.connect(path);self.db.row_factory=sqlite3.Row
  self.db.execute('CREATE TABLE IF NOT EXISTS orders(id TEXT PRIMARY KEY,request TEXT,snapshot TEXT)');self.db.execute('CREATE TABLE IF NOT EXISTS inventory(id INTEGER PRIMARY KEY CHECK(id=1),qty REAL)');self.db.execute('INSERT OR IGNORE INTO inventory VALUES(1,0)');self.db.commit()
 def quantity(self):return float(self.db.execute('SELECT qty FROM inventory WHERE id=1').fetchone()[0])
 def seed_position(self,qty):
  with self.db:self.db.execute('UPDATE inventory SET qty=? WHERE id=1',(qty,))
 def submit(self,cid,request,fraction=1.,timeout_after_accept=False):
  old=self.query(cid)
  if old:return old
  if not 0<=fraction<=1:raise ValueError('invalid fill fraction')
  if request['side']=='sell' and (not request.get('reduce_only') or request['base_qty']>self.quantity()+1e-8):raise ValueError('broker reduce-only inventory guard')
  filled=request['base_qty']*fraction;s={'filled':filled,'average':request['price'],'fees':filled*request['price']*.0006,'status':'FILLED' if fraction==1 else 'PARTIAL' if fraction>0 else 'OPEN'}
  with self.db:
   self.db.execute('INSERT INTO orders VALUES(?,?,?)',(cid,canonical(request),canonical(s)));self.db.execute('UPDATE inventory SET qty=qty+? WHERE id=1',(filled if request['side']=='buy' else -filled,))
  if timeout_after_accept:raise TimeoutError('accepted but response lost')
  return s
 def query(self,cid):
  r=self.db.execute('SELECT snapshot FROM orders WHERE id=?',(cid,)).fetchone();return json.loads(r[0]) if r else None
 def complete(self,cid):
  existing=self.query(cid)
  if existing is None:raise ValueError('unknown paper broker order')
  if existing['status'] in ('CANCELED','REJECTED'):raise RuntimeError('terminal canceled/rejected order cannot fill')
  if existing['status']=='FILLED':return existing
  r=self.db.execute('SELECT request FROM orders WHERE id=?',(cid,)).fetchone();req=json.loads(r[0]);s={'filled':req['base_qty'],'average':req['price'],'fees':req['base_qty']*req['price']*.0006,'status':'FILLED'}
  old=self.query(cid);delta=req['base_qty']-old['filled']
  if req['side']=='sell' and delta>self.quantity()+1e-8:raise ValueError('broker reduce-only inventory guard')
  with self.db:
   self.db.execute('UPDATE orders SET snapshot=? WHERE id=?',(canonical(s),cid));self.db.execute('UPDATE inventory SET qty=qty+? WHERE id=1',(delta if req['side']=='buy' else -delta,))
  return s
 def cancel(self,cid):
  s=self.query(cid)
  if s and s['status'] not in ('FILLED','CANCELED','REJECTED'):
   s['status']='CANCELED'
   with self.db:self.db.execute('UPDATE orders SET snapshot=? WHERE id=?',(canonical(s),cid))
  return s
 def close(self):self.db.close()

def dispatch(store,broker,cid,fraction=1.,timeout_after_accept=False):
 row=store.db.execute('SELECT * FROM orders WHERE client_id=?',(cid,)).fetchone()
 if row['status'] not in ('INTENT',):return recover(store,broker)
 store.status(cid,'SENT')
 try:store.update(cid,broker.submit(cid,json.loads(row['payload']),fraction,timeout_after_accept))
 except TimeoutError:store.status(cid,'UNKNOWN');recover(store,broker)

def recover(store,broker):
 for row in store.pending():
  snap=broker.query(row['client_id'])
  if snap:store.update(row['client_id'],snap)
  elif row['status']!='INTENT':store.status(row['client_id'],'UNKNOWN')
 return store.pending()
