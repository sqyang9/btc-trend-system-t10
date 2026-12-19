"""Independent historical starts and prospectively frozen evaluation; never relabels slices OOS."""
import datetime,hashlib,json
from pathlib import Path
import pandas as pd
from runtime_v2.ledger import replay
from runtime_v2.metrics import summarize

def independent_starts(bundle,spec,starts,initial=10000.):
 rows=[]
 for start in starts:
  at=pd.Timestamp(start);r=replay(bundle,spec,initial=initial,start=at);f=r['frame'];rows.append({'start':str(at),'classification':'HISTORICAL_INDEPENDENT_START_NOT_UNBIASED_OOS','initial_equity':initial,'carry_sleeve_positions_imported':False,**summarize(f.equity.set_axis(f.index+pd.Timedelta(hours=4)),initial,at,f.exposure,r['fills'])})
 return rows

def append_observation(path,observation,contract):
 p=Path(path);at=pd.Timestamp(observation['market_close_at']);c=json.loads(Path(contract).read_text())
 if at<pd.Timestamp(c['prospective_start_utc']):raise ValueError('observation predates prospectively eligible start')
 if observation['runtime_contract_sha256']!=hashlib.sha256(Path(contract).read_bytes()).hexdigest():raise ValueError('cohort source identity changed')
 previous='0'*64;last=None
 if p.exists():
  for line in p.read_text().splitlines():
   r=json.loads(line);claimed=r.pop('hash');computed=hashlib.sha256(json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
   if r['parent']!=previous or computed!=claimed:raise RuntimeError('prospective evidence chain corrupted')
   previous=claimed;last=pd.Timestamp(r['observation']['market_close_at'])
 if last is not None and at<=last:raise ValueError('duplicate/regressing observation; do not overwrite evidence')
 r={'parent':previous,'recorded_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'observation':observation};r['hash']=hashlib.sha256(json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest();p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 return r['hash']
