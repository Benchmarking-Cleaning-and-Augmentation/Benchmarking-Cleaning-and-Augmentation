#!/usr/bin/env python3
"""Run beside downloads.json. Reassemble missing full files and verify SHA-256."""
from pathlib import Path
import gzip,hashlib,json,shutil
root=Path(__file__).resolve().parent
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
for entry in json.loads((root/'downloads.json').read_text()):
 target=root/entry['path']
 if not target.exists():
  target.parent.mkdir(parents=True,exist_ok=True)
  temporary=target.with_suffix(target.suffix+'.tmp')
  with temporary.open('wb') as output:
   for part in entry['parts']:
    path=root/part['path'];assert path.stat().st_size==part['bytes'] and sha(path)==part['sha256'],str(path)
    with path.open('rb') as f:shutil.copyfileobj(f,output)
  temporary.replace(target)
 assert target.stat().st_size==entry['bytes'] and sha(target)==entry['sha256'],str(target)
 print('SHA-256 OK:',target)
 if target.name=='topk.csv.gz':
  with gzip.open(target,'rb') as source,target.with_suffix('').open('wb') as output:shutil.copyfileobj(source,output)
  print('Decompressed:',target.with_suffix(''))
