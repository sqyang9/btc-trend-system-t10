"""Interactive server-only setup. Secrets entered privately; never printed or packaged."""
from pathlib import Path
import os,json,getpass,shlex,gzip,hashlib,argparse
def main():
 p=argparse.ArgumentParser();p.add_argument('environment',choices=['demo','live']);a=p.parse_args();base=Path('/etc/trend-okx-trial1000');state=Path('/var/lib/trend-okx-trial1000')/a.environment;data=Path('/var/lib/trend-okx-trial1000/data');base.mkdir(parents=True,exist_ok=True);state.mkdir(parents=True,exist_ok=True);data.mkdir(parents=True,exist_ok=True)
 cfg=base/(a.environment+'.json');env=base/(a.environment+'.env')
 if cfg.exists() or env.exists():raise SystemExit('Configuration already exists. Preserve it; use a separate reviewed cohort or edit explicitly.')
 print('Environment:',a.environment,'— this step configures only; does not activate orders.')
 print('Use a dedicated USDT-only account, flat/no pending orders, read+trade API with no withdrawals, BTC-USDT-SWAP cross3x/net mode.')
 choice=input('API region: 1 global/www(default), 2 US/AU, 3 EU: ').strip() or '1'
 domains={'1':'https://www.okx.com','2':'https://us.okx.com','3':'https://eea.okx.com'}
 if choice not in domains:raise SystemExit('choose official region1/2/3')
 api_base=domains[choice]
 capital=float(input('Dedicated account actual USDT equity allocated to this strategy: ').strip())
 if capital<=0:raise SystemExit('positive capital required')
 if a.environment=='live' and capital!=1000.:raise SystemExit('this direct-live package requires initial1000USDT exactly')
 if input('Confirm exclusive account (type YES): ').strip()!='YES':raise SystemExit('dedicated-account confirmation required')
 key=getpass.getpass('OKX '+a.environment+' API Key (hidden): ');secret=getpass.getpass('API Secret (hidden): ');passphrase=getpass.getpass('API Passphrase (hidden): ')
 if not all((key,secret,passphrase)):raise SystemExit('all three fields required')
 for value in (key,secret,passphrase):
  if '\n' in value or '\r' in value:raise SystemExit('credential must be a single line')
 with env.open('x') as f:
  for name,value in zip(('OKX_API_KEY','OKX_API_SECRET','OKX_API_PASSPHRASE'),(key,secret,passphrase)):f.write(name+'='+shlex.quote(value)+'\n')
 env.chmod(0o600);cfg.write_text(json.dumps({'environment':a.environment,'api_base':api_base,'capital_usdt':capital,'exclusive_account':True,'variant':'enhanced_mainline_202605','state_dir':str(state),'data_dir':str(data)},indent=2));cfg.chmod(0o600)
 seed=Path('/app/seed/btc_usdt_swap_5m.csv.gz');dest=data/'btc_usdt_swap_5m.csv'
 if not dest.exists():
  raw=gzip.decompress(seed.read_bytes());expected=json.loads(Path('/app/bundle_manifest.json').read_text())['seed_uncompressed_sha256']
  if hashlib.sha256(raw).hexdigest()!=expected:raise SystemExit('seed checksum mismatch')
  with dest.open('xb') as f:f.write(raw)
  dest.chmod(0o600)
 for path in (base,state,data):path.chmod(0o700)
 print('Saved private credentials and configuration. Run read-only preflight next; no orders or scheduler activated.')
if __name__=='__main__':main()
