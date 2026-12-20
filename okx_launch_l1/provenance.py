"""Reject changed source/strategy before accessing the exchange."""
import json
from .common import ROOT,sha,VARIANT,REVISION
CONTRACT='project_governance/OKX_RELEASE_CONTRACT_20261218_T10.json'
def verify(root=ROOT):
 """Local review identity. Never issue an exchange execution contract."""
 manifest_path=root/'local_manifest.json'
 manifest=json.loads(manifest_path.read_text())
 if manifest.get('mode')!='OFFLINE_REVIEW_ONLY' or manifest['revision']!=REVISION:
  raise RuntimeError('invalid review manifest')
 for name,digest in manifest['files'].items():
  path=root/name
  if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or sha(path)!=digest:
   raise RuntimeError('candidate source mismatch: '+name)
 for path in root.rglob('*.py'):
  rel=path.relative_to(root)
  if rel.parts[0] not in {'.venv','venv','.git','runs','data','restored'} and rel.as_posix() not in manifest['files']:
   raise RuntimeError('unlisted module: '+rel.as_posix())
 original=json.loads((root/CONTRACT).read_text())
 if sha(root/CONTRACT)!=manifest['upstream_contract_sha256'] or original['parameters']!=json.loads((root/'project_governance/AUDITED_ENHANCED_CONTRACT_20261001_E2.json').read_text())['parameters']:
  raise RuntimeError('strategy contract mismatch')
 return dict(verified=True,variant=VARIANT,revision=REVISION,contract_sha256=sha(manifest_path),
             source_files=len(manifest['files']),mode='OFFLINE_REVIEW_ONLY',execution_allowed=False)

def verify_original_release(root):
 """Only for an unmodified upstream release tree, never used to authorize this copy."""
 p=root/CONTRACT;m=json.loads(p.read_text())
 if m['variant']!=VARIANT or m['revision']!=REVISION:raise RuntimeError('launch identity mismatch')
 for rel,h in m['files'].items():
  if sha(root/rel)!=h:raise RuntimeError('unreviewed launch source change: '+rel)
 parent=root/'project_governance/AUDITED_ENHANCED_CONTRACT_20261001_E2.json'
 if sha(parent)!=m['parent_E2_sha256']:raise RuntimeError('parentE2 changed')
 if sha(root/'project_governance/AUDITED_OKX_LAUNCH_CONTRACT_20261002_L1A.json')!=m['parent_L1A_sha256']:raise RuntimeError('parentL1A changed')
 if sha(root/'project_governance/AUDITED_OKX_LIVE_TRIAL_CONTRACT_20261007_T1.json')!=m['parent_T1_sha256']:raise RuntimeError('parentT1 changed')
 if sha(root/'project_governance/AUDITED_OKX_LIVE_TRIAL_CONTRACT_20261008_T2.json')!=m['parent_T2_sha256']:raise RuntimeError('parentT2 changed')
 if sha(root/'project_governance/AUDITED_OKX_LIVE_TRIAL_CONTRACT_20261009_T3.json')!=m['parent_T3_sha256']:raise RuntimeError('parentT3 changed')
 if sha(root/'project_governance/AUDITED_OKX_LIVE_TRIAL_CONTRACT_20261010_T4.json')!=m['parent_T4_sha256']:raise RuntimeError('parentT4 changed')
 if sha(root/'project_governance/AUDITED_OKX_LIVE_TRIAL_CONTRACT_20261015_T5.json')!=m['parent_T5_sha256']:raise RuntimeError('parentT5 changed')
 if sha(root/'project_governance/AUDITED_OKX_LIVE_TRIAL_CONTRACT_20261022_T6.json')!=m['parent_T6_sha256']:raise RuntimeError('parentT6 changed')
 if sha(root/'project_governance/AUDITED_OKX_LIVE_TRIAL_CONTRACT_20261022_T7.json')!=m['parent_T7_sha256']:raise RuntimeError('parentT7 changed')
 if sha(root/'project_governance/AUDITED_OKX_LIVE_TRIAL_CONTRACT_20261101_T8.json')!=m['parent_T8_sha256']:raise RuntimeError('parentT8 changed')
 original=json.loads(parent.read_text())
 if m['parameters']!=original['parameters']:raise RuntimeError('strategy/position parameter drift')
 if sha(root/'project_governance/AUDITED_OKX_LIVE_TRIAL_CONTRACT_20261217_T9.json')!='af0d5d407b90333d315ae70410c03a3dc8dd0ab7bb23aa672a1663bbc41f8afe' or m['parent_T9_sha256']!='af0d5d407b90333d315ae70410c03a3dc8dd0ab7bb23aa672a1663bbc41f8afe':raise RuntimeError('wrong T9 parent')
 return dict(verified=True,variant=VARIANT,revision=REVISION,contract_sha256=sha(p),source_files=len(m['files']),min_equity_usdt=m['min_equity_usdt'],risk=m['risk_rules_T10'])
