"""Seed-parametric exposure export adapter, derived from the L-reviewed Pure execute.

The numerical model, fit, selection, scoring and metric functions are imported
unchanged from the locked Pure pipeline. Only seed/config provenance is added.
See README.md and checks/test_seed_repeats.py for seed-1 equivalence checks.
"""
import json, resource, sys, time
from pathlib import Path
PURE=Path(__file__).resolve().parents[1]/'kuairand_pure'
sys.path.insert(0,str(PURE))
import numpy as np
import pandas as pd
import torch
from common import csv,git_commit,read,save_json,sha
from models import Scorer,make_model,resolved_config
from evaluation import exposure_metrics,flatten_metrics,popularity_metrics,response_metrics
from train import fit

def execute(model_name,method,data,edits,run,device='cpu',smoke=False,lock_identity=None,status_path=None,seed=1):
    if seed not in [1,2,3] or method!='baseline' or model_name not in ['BPR','LightGCN']: raise ValueError('A baseline repetition scope')
    run=Path(run); run.mkdir(parents=True,exist_ok=True)
    if (run/'manifest.json').exists():
        prior=json.loads((run/'manifest.json').read_text())
        if prior.get('state')=='completed': raise RuntimeError('refuse overwriting completed run')
    started=time.time(); identity=lock_identity or {}
    c=resolved_config(model_name,device)
    c['seed']=seed
    manifest=dict(identity,dataset='KuaiRand-Pure',protocol=c['protocol'],method=method,model=model_name,seed=seed,
        smoke=smoke,state='running',started=started,code_commit=git_commit(),config_sha256=sha(PURE/'config.json'),
        data_manifest_sha256=sha(data/'manifest.json'),edited_train_sha256=sha(edits/method/'train_edited.csv'),
        weights={'status':'not_uploaded'},implementation_hashes={p.name:sha(p) for p in PURE.glob('*.py')},training_completed=False,evaluation_completed=False)
    def state(value):
        manifest['state']=value; save_json(run/'manifest.json',manifest)
        if status_path is not None: save_json(status_path,manifest)
    manifest['edit_manifest']=json.loads((edits/method/'manifest.json').read_text())
    manifest['evaluation_input_hashes']={s:sha(data/(s+'.csv')) for s in ['standard_valid','standard_test','random_test']}
    manifest['mapping_hashes']={s:sha(data/'train_only'/s) for s in ['users.csv','items.csv','popularity.csv']}
    state('running'); save_json(run/'resolved_config.json',c)
    manifest['resolved_config_sha256']=sha(run/'resolved_config.json')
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
