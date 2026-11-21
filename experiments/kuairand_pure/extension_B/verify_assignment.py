"""Validate B's real inputs; unrelated methods do not block B (user decision)."""
import hashlib,json,subprocess,sys
from pathlib import Path
PURE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PURE))
from common import HERE,ROOT,DATA,RUNTIME,sha,save_json
from protocol_lock import identity,signature

def verify_assignment():
    lock=json.loads((PURE/'protocol-lock.json').read_text())
    if lock.get('ready') is not True:raise ValueError('shared lock is not ready')
    review=lock.get('independent_review',{})
    if not (review.get('independent') is True and review.get('passed') is True and review.get('reviewer_session')=='L'):raise ValueError('missing shared L review')
    if review.get('code_signature')!=signature(lock['code']) or review.get('inputs_signature')!=signature(lock['inputs']):raise ValueError('stale parent review')
    if sha(PURE/'reviews/session_L.json')!=lock['independent_review_sha256']:raise ValueError('review changed')
    now=identity()
    for key in ['code','packages']:
        if now[key]!=lock[key]:raise ValueError(f'B {key} mismatch')
    subprocess.run(['git','merge-base','--is-ancestor',lock['code_commit'],'HEAD'],cwd=ROOT,check=True)
    for rel,expected in lock['code'].items():
        blob=subprocess.check_output(['git','show',lock['code_commit']+':'+rel],cwd=ROOT)
        if hashlib.sha256(blob).hexdigest()!=expected:raise ValueError('uncommitted shared code '+rel)
    if now['inputs']['data']!=lock['inputs']['data']:raise ValueError('B data/split/mapping mismatch')
    needed=['random_drop/train_edited.csv','random_drop/manifest.json']
    for name in needed:
        if now['inputs']['edits'].get(name)!=lock['inputs']['edits'][name]:raise ValueError('B edited input mismatch '+name)
    if json.loads((RUNTIME/'edits/manifest.json').read_text())['random_drop']!=lock['edit_summary']['random_drop']:raise ValueError('B edit summary mismatch')
    ignored={k:{'expected':v,'actual':now['inputs']['edits'].get(k)} for k,v in lock['inputs']['edits'].items() if k not in needed and now['inputs']['edits'].get(k)!=v}
    actual={'data':now['inputs']['data'],'edits':{k:now['inputs']['edits'][k] for k in needed}}
    evidence={'scope':'shared code/packages/all data + random_drop only','parent_lock_sha256':sha(PURE/'protocol-lock.json'),'parent_inputs_signature':lock['inputs_signature'],'assignment_inputs_signature':signature(actual),'ignored_unrelated_edit_mismatches':ignored,'decision':'User explicitly requested proceeding without unrelated CoSeRec gate; shared signed code and B inputs unchanged'}
    save_json(RUNTIME/'B-assignment-verification.json',evidence)
    return lock,evidence
if __name__=='__main__':
    _,e=verify_assignment();print(json.dumps(e,indent=2))
