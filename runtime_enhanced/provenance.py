"""Verify the frozen paper runtime identity before starting any cycle."""
from pathlib import Path
import datetime,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
CONTRACT=Path('project_governance/AUDITED_ENHANCED_CONTRACT_20261001_E2.json')
def verify(root=ROOT):
 p=root/CONTRACT
 if not p.is_file():raise RuntimeError('audited runtime contract missing; freeze/review required')
 m=json.loads(p.read_text())
 from runtime_enhanced.identity import REVISION
 if m['revision']!=REVISION:raise RuntimeError('enhanced contract revision mismatch')
 if m['variant_id']!='enhanced_mainline_202605':raise RuntimeError('enhanced contract identity invalid')
 if m['mode']!='PAPER_ONLY' or m['private_execution_allowed']:raise RuntimeError('contract mode invalid')
 for rel,h in m['code_sha256'].items():
  if hashlib.sha256((root/rel).read_bytes()).hexdigest()!=h:raise RuntimeError('unreviewed source change: '+rel)
 return {'verified':True,'contract_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'revision':m['revision'],'variant_id':m['variant_id'],'prospective_start_utc':m['prospective_start_utc']}
