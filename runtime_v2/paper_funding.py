"""Forward paper financing: observed public rates, explicit trade-price proxy, exactly once."""
import math,pandas as pd
from runtime_v2.oms import canonical

def settle(store,at,mark,observations,required=True):
 at=pd.Timestamp(at)
 if at.hour%8 or at.minute or at.second:return {'status':'NO_SCHEDULED_8H_EVENT'}
 with store.db:store.db.execute('CREATE TABLE IF NOT EXISTS financing(time TEXT PRIMARY KEY,rate REAL,base_qty REAL,mark_proxy REAL,cost REAL,evidence TEXT)')
 old=store.db.execute('SELECT * FROM financing WHERE time=?',(str(at),)).fetchone()
 rates=[x for x in observations if pd.Timestamp(x['timestamp'])==at]
 if len(rates)!=1:
  if required and store.account(mark)['qty']>1e-12:store.kill('funding_observation_missing:'+str(at))
  return {'status':'UNKNOWN_MISSING_OBSERVATION','time':str(at),'charged':False}
 rate=float(rates[0]['rate'])
 if not math.isfinite(rate):raise ValueError('nonfinite public funding')
 if old:
  if abs(old['rate']-rate)>1e-12:store.kill('funding_revision_requires_review');raise RuntimeError('settled funding observation revised')
  return {'status':'ALREADY_SETTLED','cost':old['cost']}
 qty=store.account(mark)['qty'];cost=qty*mark*rate
 with store.db:
  store.db.execute('UPDATE account SET cash=cash-? WHERE id=1',(cost,));store.db.execute('INSERT INTO financing VALUES(?,?,?,?,?,?)',(str(at),rate,qty,mark,cost,canonical(rates[0])));store.event('funding_proxy',{'time':str(at),'rate':rate,'base_qty':qty,'trade_close_proxy':mark,'cost':cost,'evidence':rates[0].get('evidence'),'exchange_mark_verified':False})
 return {'status':'SETTLED_TRADE_CLOSE_PROXY','cost':cost,'time':str(at)}
