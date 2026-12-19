"""Public, key-free OKX inputs. Atomic 5m publication; no private-account endpoints."""
from pathlib import Path
import datetime,hashlib,json
import pandas as pd
import requests
from runtime_v2.data_quality import inspect_bars,atomic_csv
API='https://www.okx.com/api/v5'
def get(path,params,session=None):
 s=session or requests.Session();r=s.get(API+path,params=params,timeout=15);r.raise_for_status();j=r.json()
 if j.get('code')!='0':raise RuntimeError('public API failure: '+str(j.get('code')))
 return j

def refresh(data_dir,evidence_dir,session=None,now=None):
 data_dir=Path(data_dir);evidence=Path(evidence_dir);evidence.mkdir(parents=True,exist_ok=True);p=data_dir/'btc_usdt_swap_5m.csv'
 if not p.is_file():raise FileNotFoundError('seed the documented canonical 5m CSV first; no unbounded history download')
 now=pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now);old=pd.read_csv(p);old.timestamp=pd.to_datetime(old.timestamp,utc=True);start=old.timestamp.iloc[-3] if len(old)>=3 else old.timestamp.iloc[0];cursor=None;rows=[];pages=[]
 for n in range(40):
  params={'instId':'BTC-USDT-SWAP','bar':'5m','limit':'100'}
  if cursor is not None:params['after']=str(cursor)
  j=get('/market/history-candles',params,session);pages.append(j);items=j['data']
  if not items:break
  times=[int(x[0]) for x in items];earliest=min(times)
  for x in items:
   t=pd.to_datetime(int(x[0]),unit='ms',utc=True)
   if str(x[8])=='1' and start<=t and t+pd.Timedelta(minutes=5)<=now:rows.append([t,*map(float,x[1:6])])
  if earliest<int(start.timestamp()*1000):break
  if cursor is not None and earliest>=cursor:raise RuntimeError('public candle pagination stalled')
  cursor=earliest
 else:raise RuntimeError('update span exceeds bounded public refresh; explicit historical backfill required')
 if not rows:raise RuntimeError('no confirmed overlap returned; old version retained')
 new=pd.DataFrame(rows,columns=['timestamp','open','high','low','close','volume']).drop_duplicates('timestamp').sort_values('timestamp');merged=pd.concat([old,new]).drop_duplicates('timestamp',keep='last').sort_values('timestamp').reset_index(drop=True);quality=inspect_bars(merged,5,now=now,minimum_days=180)
 if not quality['valid']:raise RuntimeError('public data gate: '+','.join(quality['reasons']))
 overlap=old.merge(new,on='timestamp',suffixes=('_old','_new'));changed=int(((overlap[[k+'_old' for k in ('open','high','low','close','volume')]].to_numpy()-overlap[[k+'_new' for k in ('open','high','low','close','volume')]].to_numpy())!=0).any(axis=1).sum())
 meta=get('/public/instruments',{'instType':'SWAP','instId':'BTC-USDT-SWAP'},session)
 if len(meta['data'])!=1 or meta['data'][0]['state']!='live':raise RuntimeError('public contract not live')
 funding=get('/public/funding-rate-history',{'instId':'BTC-USDT-SWAP','limit':'100'},session)
 before=hashlib.sha256(p.read_bytes()).hexdigest();fund_path=data_dir/'public_funding.json';fund_tmp=data_dir/'.public_funding.tmp';fund_tmp.write_text(json.dumps(funding,ensure_ascii=False));fund_tmp.replace(fund_path);atomic_csv(merged,p);after=hashlib.sha256(p.read_bytes()).hexdigest();report={'fetched_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'before_sha256':before,'after_sha256':after,'added_rows':len(merged)-len(old),'overlap_changed_rows':changed,'quality':quality,'contract':meta,'funding':funding,'private_api_used':False,'candle_pages':len(pages)}
 raw={'candles':pages,'instrument':meta,'funding':funding};(evidence/'public_inputs.json').write_text(json.dumps(raw,ensure_ascii=False));(evidence/'refresh.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));return report
