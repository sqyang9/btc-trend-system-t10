"""Prepare immutable local paper releases and external SQLite state backups. No remote deploy."""
from pathlib import Path
import ast,datetime,hashlib,json,shutil,sqlite3,os,fcntl
ROOT=Path(__file__).resolve().parents[1]
SEARCH=(ROOT,ROOT/'live_operating_layer',ROOT/'dashboard')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def source_files(root=ROOT):
 # Close the local Python import graph without importing or executing business modules.
 pending=[Path('runtime_enhanced/runner.py'),Path('runtime_enhanced/ledger.py'),Path('runtime_enhanced/strategy.py')];seen=set()
 while pending:
  rel=pending.pop();p=root/rel
  if rel in seen or not p.is_file():continue
  seen.add(rel)
  tree=ast.parse(p.read_text(encoding='utf-8-sig'))
  for n in ast.walk(tree):
   names=[x.name for x in n.names] if isinstance(n,ast.Import) else [n.module] if isinstance(n,ast.ImportFrom) and n.module else []
   for name in names:
    # Research helpers also use local bare imports after explicit sys.path additions.
    related=sorted(x for x in root.glob('independent_*') if x.is_dir())
    for base in (root,p.parent,root/'live_operating_layer',root/'dashboard',*related):
     candidate=base/(name.replace('.','/')+'.py')
     if candidate.is_file():pending.append(candidate.relative_to(root));break
 # Public metadata and package marker; no credential or mutable market/account state.
 seen.update(x.relative_to(root) for x in (root/'runtime_enhanced').glob('*.py'))
 seen.update(Path(x) for x in ('runtime_v2/__init__.py','runtime_v2/public_instrument.json','runtime_v2/release.py','runtime_v2/provenance.py','runtime_v2/oos.py','project_governance/tools/checkpoint.py','requirements.txt','deployment/README.md','deployment/requirements.lock.txt'))
 return sorted(x for x in seen if (root/x).is_file())
def build(destination,root=ROOT):
 dest=Path(destination)
 if dest.exists():raise FileExistsError('release destination must be new')
 from runtime_enhanced.provenance import CONTRACT
 files=source_files(root);contract=root/CONTRACT
 if contract.exists():files.append(contract.relative_to(root))
 lock=root/'deployment/requirements.lock.txt'
 if lock.exists():files.append(lock.relative_to(root))
 files=sorted(set(files))
 import importlib.util
 spec=importlib.util.spec_from_file_location('frozen_checkpoint',root/'project_governance/tools/checkpoint.py');scan=importlib.util.module_from_spec(spec);spec.loader.exec_module(scan)
 for rel in files:
  if scan.excluded(rel) or scan.secret_like((root/rel).read_bytes()):raise RuntimeError('release rejected excluded/sensitive file: '+str(rel))
 dest.mkdir(parents=True);manifest={'mode':'PAPER_ONLY','generated_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':{},'private_execution':False,'source_root':str(root),'state_included':False,'data_included':False}
 for rel in files:
  p=dest/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/rel,p);p.chmod(0o444);manifest['files'][str(rel)]=sha(p)
 (dest/'release.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2));verify(dest);return manifest

def verify(release):
 p=Path(release);m=json.loads((p/'release.json').read_text())
 for rel,h in m['files'].items():
  if sha(p/rel)!=h:raise RuntimeError('release hash mismatch: '+rel)
 return {'files':len(m['files']),'mode':m['mode'],'verified':True}

def activate(release,link):
 release=Path(release).resolve();verify(release);link=Path(link)
 if link.exists() and not link.is_symlink():raise RuntimeError('current must be a symlink, never overwrite directory')
 link.parent.mkdir(parents=True,exist_ok=True);tmp=link.with_name(link.name+'.new')
 if tmp.exists() or tmp.is_symlink():raise FileExistsError('stale activation temporary link')
 tmp.symlink_to(release,target_is_directory=True);os.replace(tmp,link);return str(release)

def backup(state,destination):
 state=Path(state);dest=Path(destination)
 if dest.exists():raise FileExistsError('backup destination must be new')
 with (state/'runner.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);dest.mkdir(parents=True);manifest={'source':str(state.resolve()),'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':{}}
  for name in ('account.sqlite','broker.sqlite'):
   if not (state/name).is_file():raise FileNotFoundError(name)
   src=sqlite3.connect('file:'+str(state/name)+'?mode=ro',uri=True);dst=sqlite3.connect(dest/name)
   try:src.backup(dst);assert dst.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
   finally:src.close();dst.close()
   manifest['files'][name]=sha(dest/name)
  report=state/'operating_dashboard.json'
  if report.exists():shutil.copyfile(report,dest/report.name);manifest['files'][report.name]=sha(dest/report.name)
  (dest/'backup.json').write_text(json.dumps(manifest,indent=2));return manifest

def restore(backup_dir,destination):
 src=Path(backup_dir);dest=Path(destination)
 if dest.exists():raise FileExistsError('restore only to a new directory; no live overwrite')
 m=json.loads((src/'backup.json').read_text())
 for name,h in m['files'].items():
  if sha(src/name)!=h:raise RuntimeError('backup corrupt: '+name)
 dest.mkdir(parents=True)
 for name in m['files']:shutil.copyfile(src/name,dest/name)
 return {'restored_to':str(dest),'files':len(m['files']),'note':'paper state only; broker/account consistency still required'}

def health(state,max_age_minutes=15):
 p=Path(state)/'operating_dashboard.json';r=json.loads(p.read_text());reasons=[]
 age=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(r['generated_at_utc'])).total_seconds()/60
 if age>max_age_minutes:reasons.append('cycle_report_stale')
 if not r['data_fresh']:reasons.append('market_data_stale')
 if r['account']['killed']:reasons.append('persistent_kill')
 if abs(r['account']['qty']-r['broker_base_qty'])>1e-8:reasons.append('broker_account_mismatch')
 if r['pending']:reasons.append('pending_orders_need_reconciliation')
 return {'healthy':not reasons,'reasons':reasons,'age_minutes':age,'mode':r['mode'],'journal':r['journal']}
