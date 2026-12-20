"""Confirmed public candles; bounded backfill, atomic publication and append-only lineage."""
from pathlib import Path
import json,datetime
import pandas as pd
from .common import atomic,sha,iso
from runtime_v2.data_quality import inspect_bars,atomic_csv
def refresh(client,data_dir,state_dir,max_pages=2200,now=None):
 now=pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now);p=Path(data_dir)/'btc_usdt_swap_5m.csv';old=pd.read_csv(p);old.timestamp=pd.to_datetime(old.timestamp,utc=True)
 if len(old)<3:raise RuntimeError('approved full historical seed missing')
 if not old.timestamp.is_monotonic_increasing or old.timestamp.duplicated().any():raise RuntimeError('ambiguous historical seed')
 start=old.timestamp.iloc[-3];cursor=None;rows=[];pages=[]
 for n in range(max_pages):
  args={'instId':'BTC-USDT-SWAP','bar':'5m','limit':'100'}
  if cursor:args['after']=str(cursor)
  items=client.get('/market/history-candles',**args)
  if not items:raise RuntimeError('empty data before overlap reached; old CSV retained')
  pages.append(items);earliest=min(int(x[0]) for x in items)
  for x in items:
   t=pd.to_datetime(int(x[0]),unit='ms',utc=True)
   if str(x[8])=='1' and start<=t and t+pd.Timedelta(minutes=5)<=now:rows.append([t,*map(float,x[1:6])])
  if earliest<int(start.timestamp()*1000):break
  if cursor and earliest>=cursor:raise RuntimeError('candle pagination stalled')
  cursor=earliest
 else:raise RuntimeError('bounded backfill exhausted; no partial publication')
 if not rows:raise RuntimeError('no confirmed overlap returned')
 new=pd.DataFrame(rows,columns=['timestamp','open','high','low','close','volume']).drop_duplicates().sort_values('timestamp')
 if new.timestamp.duplicated().any() or start not in set(new.timestamp):raise RuntimeError('conflicting or missing confirmed overlap')
 merged=pd.concat([old,new]).drop_duplicates('timestamp',keep='last').sort_values('timestamp').reset_index(drop=True);quality=inspect_bars(merged,5,now=now,window_days=None,minimum_days=180)
 if not quality['valid']:raise RuntimeError('data gate: '+','.join(quality['reasons']))
 before=sha(p);e=Path(state_dir)/'public_updates'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');e.mkdir(parents=True,exist_ok=False)
 atomic(e/'confirmed_response.json',{'pages':pages,'fetched_at':iso(),'start':str(start),'public':True});atomic_csv(merged,p);report={'at':iso(),'before_sha256':before,'after_sha256':sha(p),'added_rows':len(merged)-len(old),'confirmed_rows_fetched':len(new),'candle_pages':len(pages),'quality':quality,'evidence':str(e)};atomic(e/'publication.json',report)
 from .retention import append_line,rotate_updates
 append_line(Path(state_dir)/'data_lineage.jsonl',json.dumps(report,ensure_ascii=False))
 (e/'.rotatable').touch(exist_ok=False)
 rotate_updates(e.parent)
 return report
