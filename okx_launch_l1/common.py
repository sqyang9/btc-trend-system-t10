"""Production execution utilities. No credential file auto-discovery."""
from pathlib import Path
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
import datetime,json,hashlib,os,math,tempfile
VARIANT='enhanced_mainline_202605'
REVISION='okx_live_trial_1000_T10'
LEGS=('Core','S1','S2')
HOSTS={'https://www.okx.com','https://us.okx.com','https://eea.okx.com'}
ROOT=Path(__file__).resolve().parents[1]
def utc():return datetime.datetime.now(datetime.timezone.utc)
def iso():return utc().isoformat()
def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def finite(x,positive=False):
 v=float(x)
 if not math.isfinite(v) or (positive and v<=0):raise ValueError('missing/nonfinite/invalid numeric input')
 return v
def atomic(path,data):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(dir=p.parent,prefix='.publish-')
 try:
  with os.fdopen(fd,'w') as f:f.write(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False));f.flush();os.fsync(f.fileno())
  os.chmod(tmp,0o600);os.replace(tmp,p)
 finally:
  if os.path.exists(tmp):os.unlink(tmp)
def config(path):
 x=json.loads(Path(path).read_text());required={'environment','api_base','capital_usdt','exclusive_account','state_dir','data_dir'}
 if required-set(x):raise ValueError('configuration fields missing: '+','.join(sorted(required-set(x))))
 if x['environment'] not in ('demo','live'):raise ValueError('environment must explicitly be demo or live')
 if x['api_base'] not in HOSTS:raise ValueError('choose the documented OKX regional API domain; arbitrary hosts are rejected')
 x['capital_usdt']=finite(x['capital_usdt'],True)
 if x['exclusive_account'] is not True:raise ValueError('dedicated account required; shared manual positions are not automatically adopted')
 for k in ('state_dir','data_dir'):
  p=Path(x[k]).expanduser()
  if not p.is_absolute() or p.resolve().is_relative_to(ROOT):raise ValueError(k+' must be absolute and outside immutable release')
 if x.get('variant',VARIANT)!=VARIANT:raise ValueError('only audited strongest enhanced identity supported')
 x.update(variant=VARIANT,revision=REVISION);return x
class Instrument:
 def __init__(self,m):
  if m.get('instId')!='BTC-USDT-SWAP' or m.get('ctType')!='linear' or m.get('ctValCcy')!='BTC' or m.get('settleCcy')!='USDT' or m.get('state')!='live':raise ValueError('unsupported contract')
  self.meta=m;self.size=Decimal(m['ctVal']);self.step=Decimal(m['lotSz']);self.minimum=Decimal(m['minSz']);self.tick=Decimal(m['tickSz'])
  if min(self.size,self.step,self.minimum,self.tick)<=0:raise ValueError('invalid instrument precision')
 def contracts(self,base):
  lots=Decimal(str(base))/self.size/self.step
  _nearest=lots.to_integral_value(rounding=ROUND_HALF_UP)
  # Float accumulation (e.g. 0.0043+0.0043+0.0036=0.012199999999999999) used to floor a
  # whole lot away on every full flatten. Snap only when within 1e-9 lot of an integer.
  n=(_nearest if abs(lots-_nearest)<=Decimal('1e-9') else lots.to_integral_value(rounding=ROUND_DOWN))*self.step
  return n if n>=self.minimum else Decimal(0)
 def base(self,n):return float(Decimal(str(n))*self.size)
 def price(self,p):return format((Decimal(str(p))/self.tick).to_integral_value(rounding=ROUND_DOWN)*self.tick,'f')
 def sz(self,q):return format(self.contracts(q),'f')
 def compatible(self,m):
  return all(str(m.get(k))==str(self.meta.get(k)) for k in ('ctVal','ctValCcy','ctType','lotSz','minSz','tickSz','settleCcy'))
