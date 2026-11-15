"""Draft/finalize/verify an immutable input and code lock; L approval is required."""
import argparse, hashlib, importlib.metadata, json, subprocess
from pathlib import Path
from common import DATA, HERE, ROOT, RUNTIME, files_under, git_commit, save_json, sha
PACKAGES=['torch','recbole','numpy','pandas','scipy']

def signature(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def code_hashes():
    paths=[*HERE.glob('*.py'),*HERE.glob('checks/*.py'),HERE/'config.json',HERE/'plan.json',HERE/'PROTOCOL.md',HERE/'requirements.txt']
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)}

def inputs(data=DATA,edits=RUNTIME/'edits'):
    d=files_under(data)
    return {'data':d,'edits':files_under(edits)}

def identity(data=DATA,edits=RUNTIME/'edits'):
    return {'code':code_hashes(),'inputs':inputs(data,edits),
            'packages':{p:importlib.metadata.version(p) for p in PACKAGES}}

def draft(path,data=DATA,edits=RUNTIME/'edits'):
    value=identity(data,edits)
    value.update(protocol='pure-v1',ready=False,code_commit=git_commit(),code_signature=signature(value['code']),
                 inputs_signature=signature(value['inputs']),required_review='Independent session L; no full training before approval')
    value['data_summary']=json.loads((data/'manifest.json').read_text())
    value['edit_summary']=json.loads((edits/'manifest.json').read_text())
    save_json(path,value); return value

def verify(path,data=DATA,edits=RUNTIME/'edits',require_ready=True):
    lock=json.loads(Path(path).read_text())
    if require_ready and not lock.get('ready'): raise ValueError('protocol-lock ready=false: independent L verification pending')
    now=identity(data,edits)
    for key in ['code','inputs','packages']:
        if lock[key]!=now[key]: raise ValueError(f'lock {key} mismatch; do not start training')
    subprocess.run(['git','merge-base','--is-ancestor',lock['code_commit'],'HEAD'],cwd=ROOT,check=True)
    for rel,expected in lock['code'].items():
        try: committed=subprocess.check_output(['git','show',lock['code_commit']+':'+rel],cwd=ROOT)
        except subprocess.CalledProcessError as e: raise ValueError(f'code is not committed: {rel}') from e
        if hashlib.sha256(committed).hexdigest()!=expected: raise ValueError(f'uncommitted code: {rel}')
    if require_ready:
        review=lock.get('independent_review',{})
        if not (review.get('reviewer_session')=='L' and review.get('independent') is True and review.get('passed') is True): raise ValueError('missing L review')
        if review.get('code_signature')!=signature(lock['code']) or review.get('inputs_signature')!=signature(lock['inputs']): raise ValueError('stale L review')
        if sha(HERE/'reviews/session_L.json')!=lock['independent_review_sha256']: raise ValueError('review artifact changed')
    return lock

def publish(path,review_path,data=DATA,edits=RUNTIME/'edits'):
    lock=verify(path,data,edits,False); review=json.loads(Path(review_path).read_text())
    if not (review.get('reviewer_session')=='L' and review.get('independent') is True and review.get('passed') is True): raise ValueError('L review not passed')
    for k in ['code_signature','inputs_signature']:
        if review.get(k)!=lock[k]: raise ValueError('review targets different '+k)
    required=['auc_hand_calculation','candidate_ranking','fixed_sasrec_history','empty_history',
              'train_only_editing','real_data_support','checkpoint_restore','queue_and_lock']
    if not all(review.get('checks',{}).get(k) is True for k in required): raise ValueError('incomplete L verification checklist')
    if Path(review_path).resolve()!=(HERE/'reviews/session_L.json').resolve(): raise ValueError('review must be committed under reviews/session_L.json')
    committed=subprocess.check_output(['git','show','HEAD:experiments/kuairand_pure/reviews/session_L.json'],cwd=ROOT)
    if committed!=Path(review_path).read_bytes(): raise ValueError('L review is not committed')
    lock.update(ready=True,independent_review=review,independent_review_sha256=sha(review_path),review_commit=git_commit())
    save_json(path,lock); return verify(path,data,edits)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=['draft','verify','publish'])
    p.add_argument('--lock',type=Path,default=HERE/'protocol-lock.json'); p.add_argument('--review',type=Path,default=HERE/'reviews/session_L.json')
    a=p.parse_args()
    value=draft(a.lock) if a.action=='draft' else publish(a.lock,a.review) if a.action=='publish' else verify(a.lock)
    print(json.dumps({'ready':value['ready'],'code_commit':value['code_commit'],'code_signature':value['code_signature'],'inputs_signature':value['inputs_signature']},indent=2))
