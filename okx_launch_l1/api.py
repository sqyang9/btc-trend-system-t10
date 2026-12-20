"""Signed REST transport: read-only by default, no mutation retries or redirects."""
from dataclasses import dataclass,field
import os,base64,hmac,hashlib,json,time,urllib.parse
import requests
from .common import utc,finite,HOSTS
class APIError(RuntimeError):
 def __init__(self,code):self.code=str(code);super().__init__('OKX API error '+self.code)
class AuthorizationFault(APIError):
 pass
class ReadUnavailable(APIError):
 """GET read path failed after retries; transient, must not trigger kill/liquidation."""
# Known-transient OKX business codes worth an immediate retry on idempotent GETs.
RETRYABLE_GET_CODES={'50011','50013','50026','51054'}
@dataclass(repr=False)
class Credentials:
 key:str=field(repr=False);secret:str=field(repr=False);passphrase:str=field(repr=False)
 @classmethod
 def from_env(cls):
  names=('OKX_API_KEY','OKX_API_SECRET','OKX_API_PASSPHRASE');v=[os.environ.get(n,'') for n in names]
  if not all(v):raise ValueError('set all three OKX credential environment variables on server; no credential autodiscovery')
  return cls(*v)
 def __repr__(self):return 'Credentials(<redacted>)'
PUBLIC={'/public/time','/public/instruments','/public/position-tiers','/public/mark-price','/market/ticker','/market/history-candles','/public/funding-rate-history'}
PRIVATE={'/account/config','/account/balance','/account/positions','/account/leverage-info','/account/trade-fee','/account/bills','/trade/orders-pending','/trade/order','/trade/fills','/trade/fills-history','/trade/orders-algo-pending','/trade/order-algo'}
MUTATE={'/trade/order','/trade/cancel-order','/trade/order-algo','/trade/cancel-algos','/trade/amend-algos'}
def signature(secret,timestamp,method,path,body=''):
 return base64.b64encode(hmac.new(secret.encode(),(timestamp+method+path+body).encode(),hashlib.sha256).digest()).decode()
class Client:
 def __init__(self,environment='demo',base='https://www.okx.com',credentials=None,allow_mutation=False,session=None):
  if environment not in ('demo','live') or base not in HOSTS:raise ValueError('invalid explicit API environment/host')
  self.environment=environment;self.base=base;self.credentials=credentials;self.allow_mutation=allow_mutation;self.real_transport=session is None;self.session=session or requests.Session();self.session.trust_env=False;self.last_request={}
 def request(self,method,path,params=None,body=None):
  method=method.upper()
  if method not in ('GET','POST'):raise ValueError('unsupported method')
  if method=='GET' and path not in PUBLIC|PRIVATE:raise ValueError('read endpoint not allowlisted')
  if method=='POST' and (not self.allow_mutation or path not in MUTATE):raise PermissionError('mutations disabled or endpoint not allowlisted')
  private=method=='POST' or path not in PUBLIC
  if private and self.real_transport:raise PermissionError('offline review build refuses private transport')
  if private and self.credentials is None:raise ValueError('credentials required for private read/write')
  query=urllib.parse.urlencode(sorted((params or {}).items()));full='/api/v5'+path+('?' +query if query else '')
  data='' if body is None else json.dumps(body,separators=(',',':'),ensure_ascii=False,allow_nan=False);headers={'Content-Type':'application/json'}
  if self.environment=='demo':headers['x-simulated-trading']='1'
  if private:
   ts=utc().isoformat(timespec='milliseconds').replace('+00:00','Z');c=self.credentials
   headers.update({'OK-ACCESS-KEY':c.key,'OK-ACCESS-PASSPHRASE':c.passphrase,'OK-ACCESS-TIMESTAMP':ts,'OK-ACCESS-SIGN':signature(c.secret,ts,method,full,data)})
  attempts=3 if method=='GET' else 1
  for attempt in range(attempts):
   try:
    if self.real_transport:
     # Per-endpoint pacing stays below fills-history10/2s and algo20/2s.
     delay=.25-(time.monotonic()-self.last_request.get(path,0))
     if delay>0:time.sleep(delay)
     self.last_request[path]=time.monotonic()
     if private:
      ts=utc().isoformat(timespec='milliseconds').replace('+00:00','Z');headers.update({'OK-ACCESS-TIMESTAMP':ts,'OK-ACCESS-SIGN':signature(self.credentials.secret,ts,method,full,data)})
    res=self.session.request(method,self.base+full,data=data.encode() if data else None,headers=headers,timeout=(5,15),allow_redirects=False)
   except requests.RequestException:
    if method=='GET' and attempt+1<attempts:time.sleep(.3*(attempt+1));continue
    if method=='GET':raise ReadUnavailable('GET failed') from None
    raise TimeoutError('mutation outcome unknown; reconcile by durable client ID') from None
   if res.status_code in (401,403):raise AuthorizationFault('HTTP_'+str(res.status_code))
   if res.status_code!=200:
    if method=='GET' and res.status_code in (429,500,502,503,504) and attempt+1<attempts:time.sleep(.3*(attempt+1));continue
    if method=='POST':raise TimeoutError('mutation HTTP outcome unknown; reconcile')
    raise ReadUnavailable('HTTP_'+str(res.status_code))
   try:j=res.json()
   except ValueError:raise (ReadUnavailable('response parse failed') if method=='GET' else TimeoutError('response parse failed; outcome unknown')) from None
   if not isinstance(j,dict) or not isinstance(j.get('data'),list):raise (ReadUnavailable('invalid API response') if method=='GET' else TimeoutError('invalid API response; outcome unknown'))
   if str(j.get('code'))!='0':
    code=str(j.get('code','MISSING'))
    if code in {'50100','50101','50102','50103','50104','50105','50106','50107','50110','50111','50112','50113','50114','50119','50120'}:
     raise AuthorizationFault(code)
    if method=='GET':
     if code in RETRYABLE_GET_CODES and attempt+1<attempts:time.sleep(.3*(attempt+1));continue
     raise ReadUnavailable(code)
    # Single-request rejection details may be nested under top-level code 1.
    if code=='1' and len(j['data'])==1 and isinstance(j['data'][0],dict):
     detail=j['data'][0].get('sCode')
     if detail and str(detail)!='0':raise APIError(detail)
    raise APIError(code)
   return j['data']
 def get(self,path,**params):return self.request('GET',path,params)
 def post(self,path,body):
  rows=self.request('POST',path,body=body)
  if not rows:raise TimeoutError('empty mutation acknowledgement')
  for row in rows:
   if str(row.get('sCode','0'))!='0':raise APIError(row['sCode'])
  return rows
