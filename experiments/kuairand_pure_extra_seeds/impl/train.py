"""Pure training and fixed-cutoff exposure evaluation (normally run by queue)."""
import argparse, json, resource, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from common import DATA, LOCKED_HERE, RUNTIME, SEED, csv, files_under, git_commit, read, save_json, sha
from models import SequenceExamples, Scorer, make_model, resolved_config
from evaluation import exposure_metrics, flatten_metrics, popularity_metrics, response_metrics

def fit(model,name,train,valid,nusers,nitems,c,run,smoke=False):
    rng=np.random.default_rng(c['seed']); optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
    seq=SequenceExamples(train,c['MAX_ITEM_LIST_LENGTH']) if name=='SASRec' else None
    positives=set((train.user_id.to_numpy()*(nitems+1)+train.item_id.to_numpy()).tolist())
    user_counts=train.groupby('user_id').item_id.nunique()
    if name!='SASRec' and (user_counts>=nitems).any(): raise ValueError('negative sampling has no valid item for a user')
    n=len(seq) if seq is not None else len(train)
    if not n: raise ValueError('no training examples')
    best=float('-inf'); stale=0; best_epoch=None; history=[]
    supported=response_metrics(valid,np.zeros(len(valid)))
    if supported['auc_users']==0: raise ValueError('no supported GAUC validation users')
    epochs=2 if smoke else c['epochs']
    for epoch in range(1,epochs+1):
        start=time.perf_counter(); model.train(); loss_sum=0.; order=rng.permutation(n)
        for offset in range(0,n,c['train_batch_size']):
            idx=order[offset:offset+c['train_batch_size']]
            if seq is not None: batch=seq.batch(idx,c['device'])
            else:
                d=train.iloc[idx]; us=d.user_id.to_numpy(copy=True); it=d.item_id.to_numpy(copy=True)
                neg=rng.integers(1,nitems+1,size=len(d))
                bad=np.array([int(u)*(nitems+1)+int(i) in positives for u,i in zip(us,neg)])
                while bad.any():
                    neg[bad]=rng.integers(1,nitems+1,size=int(bad.sum()))
                    bad=np.array([int(u)*(nitems+1)+int(i) in positives for u,i in zip(us,neg)])
                batch={key:torch.as_tensor(value,device=c['device']) for key,value in [('user_id',us),('item_id',it),('neg_item_id',neg)]}
            optimizer.zero_grad(set_to_none=True); loss=model.calculate_loss(batch)
            if not torch.isfinite(loss): raise ValueError('nonfinite loss')
            loss.backward(); optimizer.step(); loss_sum+=float(loss.detach())*len(idx)
        row={'epoch':epoch,'train_seconds':time.perf_counter()-start,'loss':loss_sum/n}
        if smoke or epoch%c['eval_step']==0:
            start=time.perf_counter(); scorer=Scorer(model,name,train,nusers,c)
            metrics=response_metrics(valid,scorer.events(valid)); score=metrics['user_weighted_auc']
            row.update(valid_gauc=score,validation_seconds=time.perf_counter()-start)
            if score is None: raise ValueError('undefined validation GAUC')
            if score>best:
                best=score; stale=0; best_epoch=epoch
                torch.save({'state_dict':model.state_dict(),'epoch':epoch,'valid_gauc':best,'config':c},run/'best.pth')
            else: stale+=1
            row['consecutive_nonimprovements']=stale
        history.append(row); csv(pd.DataFrame(history),run/'epochs.csv'); print(json.dumps(row),flush=True)
        if stale>=c['nonimprovement_limit']: break
    return best_epoch,best,history

def execute(model_name,method,data,edits,run,device='cpu',smoke=False,lock_identity=None,status_path=None):
    run=Path(run); run.mkdir(parents=True,exist_ok=True)
    if (run/'manifest.json').exists():
        prior=json.loads((run/'manifest.json').read_text())
        if prior.get('state')=='completed': raise RuntimeError('refuse overwriting completed run')
    started=time.time(); identity=lock_identity or {}
    c=resolved_config(model_name,device)
    manifest=dict(identity,dataset='KuaiRand-Pure',protocol=c['protocol'],method=method,model=model_name,seed=SEED,
        smoke=smoke,state='running',started=started,code_commit=git_commit(),config_sha256=sha(LOCKED_HERE/'config.json'),
        data_manifest_sha256=sha(data/'manifest.json'),edited_train_sha256=sha(edits/method/'train_edited.csv'),
        weights={'status':'not_uploaded'},implementation_hashes={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},training_completed=False,evaluation_completed=False)
    def state(value):
        manifest['state']=value; save_json(run/'manifest.json',manifest)
        if status_path is not None: save_json(status_path,manifest)
    manifest['edit_manifest']=json.loads((edits/method/'manifest.json').read_text())
    manifest['evaluation_input_hashes']={s:sha(data/(s+'.csv')) for s in ['standard_valid','standard_test','random_test']}
    manifest['mapping_hashes']={s:sha(data/'train_only'/s) for s in ['users.csv','items.csv','popularity.csv']}
    state('running'); save_json(run/'resolved_config.json',c)
    try:
        train=read(edits/method/'train_edited.csv'); valid=read(data/'standard_valid.csv')
        nusers=len(read(data/'train_only/users.csv')); nitems=len(read(data/'train_only/items.csv'))
        model=make_model(model_name,train,nusers,nitems,c)
        epoch,best,history=fit(model,model_name,train,valid,nusers,nitems,c,run,smoke)
        manifest.update(best_epoch=epoch,best_valid_gauc=best,training_completed=True,epochs_trained=len(history))
        state('training_done')
        checkpoint=torch.load(run/'best.pth',map_location=device,weights_only=True)
        model.load_state_dict(checkpoint['state_dict']); scorer=Scorer(model,model_name,train,nusers,c)
        # Checkpoint restore must reproduce the exact best validation score.
        valid_score=scorer.events(valid); restored=response_metrics(valid,valid_score)['user_weighted_auc']
        if not np.isclose(restored,best,atol=1e-10,rtol=0): raise ValueError('checkpoint restore GAUC mismatch')
        metrics={}; timings={}; frames={}
        for source in ['standard_valid','standard_test','random_test']:
            start=time.perf_counter(); frame=valid if source=='standard_valid' else read(data/(source+'.csv'))
            scores=valid_score if source=='standard_valid' else scorer.events(frame)
            # Export one score per original exposure, labels remain 0/1. Saved outside Git.
            export=frame[['event_id','user_id','item_id','label','tab']].copy(); export['score']=scores
            csv(export,run/(source+'-scores.csv.gz'))
            metrics[source]=exposure_metrics(frame,scores); frames[source]=(frame,scores)
            timings[source]=time.perf_counter()-start
        state('scored')
        common=set(frames['standard_test'][0].user_id)&set(frames['random_test'][0].user_id)
        for source in ['standard_test','random_test']:
            d,s=frames[source]; mask=d.user_id.isin(common).to_numpy()
            # Retain source-specific prevalence and tab supports even in intersection.
            metrics[source+'_shared_users']=exposure_metrics(d[mask].reset_index(drop=True),s[mask])
        start=time.perf_counter(); top=scorer.top(nusers,nitems)
        p=read(data/'train_only/popularity.csv'); pop=np.zeros(nitems+1,dtype=np.int64); head=np.zeros(nitems+1,dtype=bool)
        pop[p.item_id]=p.popularity; head[p.item_id]=p['head'].to_numpy(dtype=bool)
        metrics['full_vocabulary']=popularity_metrics(top,pop,head)
        top_frame=pd.DataFrame({'user_id':np.repeat(np.arange(1,nusers+1),top.shape[1]),
            'rank':np.tile(np.arange(1,top.shape[1]+1),nusers),'item_id':top.ravel()})
        csv(top_frame,run/'top50.csv.gz'); timings['full_vocabulary']=time.perf_counter()-start
        save_json(run/'metrics.json',metrics)
        metric_identity={k:manifest[k] for k in ['dataset','protocol','method','model','seed','code_commit','config_sha256','data_manifest_sha256','edited_train_sha256','best_epoch','best_valid_gauc']}
        metric_identity.update(lock_sha256=manifest.get('lock_sha256'),locked_code_commit=manifest.get('locked_code_commit'),actual_edit_budget=manifest['edit_manifest']['budget'],smoke=smoke)
        csv(flatten_metrics(metrics,metric_identity),run/'metrics.csv')
        manifest.update(evaluation_completed=True,exit_code=0,finished=time.time(),elapsed_seconds=time.time()-started,
            timings=timings,empty_history_users=int((scorer.lengths[1:]==0).sum()),
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            checkpoint_sha256=sha(run/'best.pth'),outputs={p.name:sha(p) for p in run.glob('*') if p.is_file() and p.name not in ['manifest.json']})
        state('completed'); return manifest
    except BaseException as e:
        manifest.update(error=repr(e),exit_code=1,finished=time.time()); state('failed'); raise

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--model',choices=['BPR','LightGCN','SASRec'],required=True)
    p.add_argument('--method',default='baseline'); p.add_argument('--data',type=Path,default=DATA)
    p.add_argument('--edits',type=Path,default=RUNTIME/'edits'); p.add_argument('--run',type=Path,required=True)
    p.add_argument('--device',default='cpu'); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    if not a.smoke: p.error('full runs require run_experiments.py and an independently verified ready lock')
    print(json.dumps(execute(a.model,a.method,a.data,a.edits,a.run,a.device,a.smoke),indent=2))
