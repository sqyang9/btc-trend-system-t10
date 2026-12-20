"""Measure actual server uptime; never synthesize24hours from short/mock runs."""
from pathlib import Path
import json,datetime
from .common import utc,iso,atomic
def measure(state,source_sha,now=None):
 now=utc() if now is None else now;p=Path(state)/'observations.jsonl';rows=[]
 if p.exists():
  from .retention import recent_lines
  for line in recent_lines(p):
   x=json.loads(line);t=datetime.datetime.fromisoformat(x['at'])
   if 0<=(now-t).total_seconds()<=86490:rows.append((t,x))
 if not rows:raise RuntimeError('no actual server observations;24h not verified')
 rows.sort(key=lambda x:x[0]);recent=[x for x in rows if x[0]>=now-datetime.timedelta(hours=24)]
 coverage=(rows[-1][0]-rows[0][0]).total_seconds();gaps=[(b[0]-a[0]).total_seconds() for a,b in zip(rows,rows[1:])];maxgap=max(gaps or [float('inf')]);tail_age=(now-rows[-1][0]).total_seconds()
 good=all(x['healthy'] and x['origin']=='actual_exchange' and x['environment']=='demo' and x['source_contract_sha256']==source_sha for _,x in recent)
 passed=bool(recent) and coverage>=86400 and maxgap<=90 and tail_age<=60 and good
 report={'at':iso(),'origin':'actual_server_observation','environment':'demo','source_contract_sha256':source_sha,'passed':passed,'observation_count':len(rows),'covered_seconds':coverage,'maximum_observation_gap_seconds':maxgap,'tail_age_seconds':tail_age,'all_recent_healthy_actual_demo':good,'scope':'24h actual demo worker/confirmed data including bounded120s4h signal-rollover wait without new exposure/position reconciliation/native coverage/persistent risk health; not strategy profitability or future90d OOS'}
 atomic(Path(state)/'soak_report.json',report);return report
