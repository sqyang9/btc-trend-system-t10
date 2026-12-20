"""Read-only server dashboard, localhost binding only. No keys or control endpoints."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import argparse,json,csv,collections,datetime,base64,getpass,hmac
from .common import ROOT,config,utc
def report(cfg):
 state=Path(cfg['state_dir']);status=json.loads((state/'status.json').read_text()) if (state/'status.json').exists() else {'environment':cfg['environment'],'account':None,'positions':{},'risk':{'killed':False},'generated_at_utc':None}
 observations=[]
 p=state/'observations.jsonl'
 if p.exists():
  for line in collections.deque(p.open(),maxlen=17280):
   x=json.loads(line)
   if 'equity' in x and x['equity'] is not None:observations.append({'at':x['at'],'equity':x['equity']})
 fills=[];db=state/'live.sqlite'
 if db.exists():
  import sqlite3
  c=sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True)
  try:
   for at,data in c.execute("SELECT at,payload FROM journal WHERE event='actual_fill' ORDER BY seq DESC LIMIT 1000"):
    x=json.loads(data);fills.append({'at':at,**x})
  finally:c.close()
 candles=[];data=Path(cfg['data_dir'])/'btc_usdt_swap_5m.csv';now=utc()
 if data.exists():
  with data.open() as f:
   reader=csv.DictReader(f);tail=collections.deque(reader,maxlen=48*240)
  groups={}
  for row in tail:
   t=datetime.datetime.fromisoformat(row['timestamp'].replace('Z','+00:00'));start=t.replace(hour=t.hour//4*4,minute=0,second=0,microsecond=0);groups.setdefault(start,[]).append(row)
  for start,rows in groups.items():
   if not rows:continue
   candles.append({'at':str(start),'open':float(rows[0]['open']),'high':max(float(x['high']) for x in rows),'low':min(float(x['low']) for x in rows),'close':float(rows[-1]['close']),'forming':len(rows)<48 or start+datetime.timedelta(hours=4)>now})
 return {'status':status,'equity':observations,'candles':candles,'fills':fills,'as_of_utc':str(now),'scope':'actual cohort equity and actual attributed fills only; historical30000% model is not imported'}
def permitted(headers,port,expected):
 host=headers.get('Host','')
 return (host in {f'127.0.0.1:{port}',f'localhost:{port}'}
         and headers.get('Origin') in (None,'http://'+host)
         and headers.get('Sec-Fetch-Site','none') in ('same-origin','none')
         and hmac.compare_digest(headers.get('Authorization','').encode(),expected))
def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--port',type=int,default=8811);p.add_argument('--bind',choices=['127.0.0.1'],default='127.0.0.1');a=p.parse_args();cfg=config(a.config)
 from .provenance import verify
 verify()
 password=getpass.getpass('Local viewer session password (user viewer, 16+ characters): ')
 if len(password)<16:raise ValueError('session password too short')
 expected=b'Basic '+base64.b64encode(('viewer:'+password).encode())
 class Handler(BaseHTTPRequestHandler):
  def log_message(self,*args):pass
  def do_GET(self):
   if not permitted(self.headers,a.port,expected):
    self.send_response(401);self.send_header('WWW-Authenticate','Basic realm="Local viewer"')
    self.send_header('Cache-Control','no-store');self.end_headers();return
   if self.path=='/':
    page=ROOT/'cloud_okx_l1/dashboard.html'
    if not page.is_file():self.send_error(404,'API only in this build');return
    body=page.read_bytes();ctype='text/html; charset=utf-8'
   elif self.path=='/api/report':
    try:body=json.dumps(report(cfg),ensure_ascii=False,allow_nan=False).encode();ctype='application/json; charset=utf-8'
    except Exception:self.send_error(503,'Report unavailable; inspect worker health');return
   else:self.send_error(404);return
   self.send_response(200);self.send_header('Content-Type',ctype);self.send_header('Cache-Control','no-store');self.send_header('Content-Security-Policy',"default-src 'self'; frame-ancestors 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'");self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
 ThreadingHTTPServer((a.bind,a.port),Handler).serve_forever()
 # Candidate intentionally rejects the old Docker wildcard bind.
if __name__=='__main__':main()
