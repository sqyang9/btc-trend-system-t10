"""Account-derived, durable risk gates; research curves are never risk inputs."""
import datetime,math,json

def check(store,mark,at,max_drawdown_pct=25.,max_daily_loss_pct=3.,cap=3.):
 if not math.isfinite(mark) or mark<=0:raise ValueError('invalid account mark')
 a=store.account(mark);at=datetime.datetime.fromisoformat(str(at).replace('Z','+00:00'))
 if at.tzinfo is None:raise ValueError('risk time must be timezone-aware')
 day=at.astimezone(datetime.timezone.utc).date().isoformat()
 store.db.execute('CREATE TABLE IF NOT EXISTS risk_days(day TEXT PRIMARY KEY,start_equity REAL)')
 with store.db:
  store.db.execute('INSERT OR IGNORE INTO risk_days VALUES(?,?)',(day,a['equity']))
  peak=max(a['peak'],a['equity']);store.db.execute('UPDATE account SET peak=? WHERE id=1',(peak,))
 first=store.db.execute('SELECT start_equity FROM risk_days WHERE day=?',(day,)).fetchone()[0]
 dd=(a['equity']/peak-1)*100 if peak>0 else -100.;daily=(a['equity']/first-1)*100 if first>0 else -100.
 reasons=[]
 if a['equity']<=0:reasons.append('nonpositive_equity')
 if dd<=-max_drawdown_pct:reasons.append('max_drawdown')
 if daily<=-max_daily_loss_pct:reasons.append('daily_loss')
 if a['exposure']>cap+1e-8:reasons.append('actual_exposure_above_cap')
 if reasons:store.kill(','.join(reasons))
 return {'equity':a['equity'],'actual_exposure':a['exposure'],'drawdown_pct':dd,'daily_pnl_pct':daily,'pending_orders':len(store.pending()),'killed':bool(store.account(mark)['killed']),'reasons':reasons}
