"""Read only a user-explicit server credential file; no shell expansion or discovery."""
from pathlib import Path
import os,shlex,stat
def load(path):
 p=Path(path)
 if p.is_symlink() or not p.is_absolute():raise ValueError('explicit absolute regular credential file required')
 st=p.stat()
 if not stat.S_ISREG(st.st_mode) or st.st_mode&0o077:raise PermissionError('credential file must have mode0600')
 if st.st_uid not in (0,os.geteuid()):raise PermissionError('credential file owner mismatch')
 allowed={'OKX_API_KEY','OKX_API_SECRET','OKX_API_PASSPHRASE'};values={}
 for line in p.read_text().splitlines():
  if not line.strip() or line.lstrip().startswith('#'):continue
  name,sep,value=line.partition('=')
  if not sep or name not in allowed or name in values:raise ValueError('invalid/duplicate credential variable')
  tokens=shlex.split(value)
  if len(tokens)!=1:raise ValueError('credential value must be one quoted token')
  values[name]=tokens[0]
 if set(values)!=allowed or not all(values.values()):raise ValueError('all three credentials required')
 os.environ.update(values)
