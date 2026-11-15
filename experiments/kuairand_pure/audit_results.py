"""Audit provenance, completeness, metric ranges, inputs and evaluation supports."""
import argparse,json
from pathlib import Path
from common import HERE, save_json
from run_experiments import audit_queue

def audit(root):
    expected=audit_queue(); rows=[]; seen=set(); errors=[]
    for r in expected:
        key=f"{r['method']}-{r['model']}-s1"; path=root/('session_'+r['shard'])/(key+'.manifest.json')
        if not path.exists(): rows.append(dict(r,state='missing')); continue
        d=json.loads(path.read_text()); rows.append(dict(r,state=d.get('state'),best_epoch=d.get('best_epoch')))
        if key in seen: errors.append('duplicate '+key)
        seen.add(key)
        if d.get('smoke') or not d.get('training_completed') or not d.get('evaluation_completed') or d.get('state')!='completed': errors.append('not completed '+key)
        if d.get('exit_code')!=0: errors.append('exit code '+key)
        if d.get('epochs_trained',301)>300 or d.get('best_epoch',0)%5: errors.append('invalid checkpoint epoch '+key)
        lock=json.loads((HERE/'protocol-lock.json').read_text())
        if d.get('locked_code_commit')!=lock['code_commit']: errors.append('code '+key)
        from common import sha
        if d.get('lock_sha256')!=sha(HERE/'protocol-lock.json'): errors.append('lock '+key)
        if d.get('edited_train_sha256')!=lock['inputs']['edits'][r['method']+'/train_edited.csv']: errors.append('edited input '+key)
        if d.get('config_sha256')!=lock['code']['experiments/kuairand_pure/config.json']: errors.append('config '+key)
        if d.get('data_manifest_sha256')!=lock['inputs']['data']['manifest.json']: errors.append('data '+key)
        if d.get('method')!=r['method'] or d.get('model')!=r['model'] or d.get('seed')!=1: errors.append('identity '+key)
        metrics=json.loads(path.with_name(key+'.metrics.json').read_text())
        for source in ['standard_valid','standard_test','random_test']:
            m=metrics[source]
            expected_support=lock['data_summary']['splits'][source]['warm']
            for field in ['events','positives','negatives','users']:
                if m[field]!=expected_support[field]: errors.append('fixed evaluation support '+source+' '+key)
            if d.get('evaluation_input_hashes',{}).get(source)!=lock['inputs']['data'][source+'.csv']: errors.append('evaluation input '+source+' '+key)
            if any(m[k] is not None and not 0<=m[k]<=1 for k in ['pooled_auc','user_weighted_auc','macro_user_auc']): errors.append('metric range '+key)
            if m['positives']+m['negatives']!=m['events']: errors.append('support '+key)
    return {'expected':18,'completed':sum(x['state']=='completed' for x in rows),'runs':rows,'errors':errors}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=HERE/'results'); a=p.parse_args()
    report=audit(a.root); print(json.dumps(report,indent=2)); save_json(a.root/'audit.json',report)
