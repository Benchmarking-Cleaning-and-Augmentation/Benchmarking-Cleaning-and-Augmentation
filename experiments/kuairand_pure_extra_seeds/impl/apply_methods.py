"""Train-only Pure editing. No validation/test paths are accepted or opened."""
import argparse, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from common import DATA, RUNTIME, METHODS, SEED, csv, ordered, read, save_json, sha

def neighbors(train,nitems,top_n=20):
    u=train.user_id.to_numpy(); i=train.item_id.to_numpy()
    m=sparse.csr_matrix((np.ones(len(u)),(u,i)),shape=(int(u.max())+1,nitems+1))
    m.sum_duplicates(); m.data[:]=1
    co=(m.T@m).tocsr(); norm=np.zeros(nitems+1)
    diag=co.diagonal(); norm[diag>0]=1/np.sqrt(diag[diag>0])
    output=[]
    for item in range(nitems+1):
        row=co.getrow(item); cols=row.indices; vals=row.data*norm[item]*norm[cols]
        keep=(cols!=item)&(vals>0); cols,vals=cols[keep],vals[keep]
        # Match original CoSeRec argpartition top_n, including deterministic library tie behavior.
        if len(cols)>top_n:
            top=np.argpartition(vals,-top_n)[-top_n:]; cols,vals=cols[top],vals[top]
        output.append((cols,vals/vals.sum() if len(vals) else vals))
    return output

def edit(train,negative,nitems,method,seed=SEED):
    rng=np.random.default_rng(seed); budget=int(np.floor(.05*len(train))) if method!='baseline' else 0
    if method=='baseline': return ordered(train.copy()),budget
    if method in ['random_drop','uniform_prune']:
        drop=rng.choice(len(train),budget,replace=False) if method=='random_drop' else rng.permutation(len(train))[:budget]
        keep=np.ones(len(train),bool); keep[drop]=False
        return ordered(train.iloc[keep].copy()),budget
    if method=='repeat_add':
        extra=train.iloc[rng.choice(len(train),budget,replace=True)].copy()
    else:
        forbidden=set(map(tuple,negative[['user_id','item_id']].to_numpy()))
        forbidden.update(map(tuple,train[['user_id','item_id']].to_numpy()))
        users=train.user_id.unique(); spans=train.groupby('user_id').timestamp.agg(['min','max'])
        rows={int(u):g.index.to_numpy() for u,g in train.groupby('user_id',sort=False)}
        weights=np.array([len(rows[u]) for u in users],float); weights/=weights.sum()
        neigh=neighbors(train,nitems) if method=='coserec' else None
        added=[]
        for _ in range(50 if method=='coserec' else 20):
            need=budget-len(added)
            if need<=0: break
            us=rng.choice(users,size=need*3+1,p=weights) if neigh is not None else rng.choice(users,size=need*2)
            items=rng.choice(np.arange(1,nitems+1),size=len(us)) if neigh is None else None
            for j,u in enumerate(us):
                anchor=None
                if neigh is not None:
                    anchor=train.loc[rng.choice(rows[int(u)])]
                    ns,p=neigh[int(anchor.item_id)]
                    if not len(ns): continue
                    item=int(rng.choice(ns,p=p))
                else: item=int(items[j])
                pair=(int(u),item)
                if pair in forbidden: continue
                forbidden.add(pair)
                lo,hi=int(spans.at[u,'min']),int(spans.at[u,'max'])
                # CoSeRec insert immediately before anchor, bounded by user's train span.
                ts=max(lo,int(anchor.timestamp)-1) if anchor is not None else None
                added.append((int(u),item,ts))
                if len(added)==budget: break
        if len(added)!=budget: raise RuntimeError(f'{method}: insufficient candidates {len(added)}/{budget}')
        extra=pd.DataFrame(added,columns=['user_id','item_id','timestamp'])
        if method=='random_add':
            lows=spans['min'].reindex(extra.user_id).to_numpy(dtype='int64')
            highs=spans['max'].reindex(extra.user_id).to_numpy(dtype='int64')
            extra['timestamp']=rng.integers(lows,highs+1)
        extra['label']=1; extra['rating']=1; extra['is_rand']=0
        extra['tab']=-1 # Synthetic, not an observed UI response.
        extra['date']=pd.to_datetime(extra.timestamp,unit='ms',utc=True).dt.tz_convert('Asia/Shanghai').dt.strftime('%Y%m%d').astype(int)
    extra=extra.reset_index(drop=True)
    extra['event_id']=[f'synthetic:{method}:s{seed}:{j:09d}' for j in range(len(extra))]
    return ordered(pd.concat([train,extra[train.columns]],ignore_index=True)),budget

def apply(train_only,out):
    train_only=Path(train_only); out=Path(out)
    train=read(train_only/'train.csv'); negative=read(train_only/'forbidden_pairs.csv')
    nitems=len(read(train_only/'items.csv')); nusers=len(read(train_only/'users.csv'))
    manifests={}
    wanted=os.environ.get('PURE_EXTRA_METHODS',','.join(METHODS)).split(',')
    for method in [m for m in METHODS if m in wanted]:
        d,budget=edit(train,negative,nitems,method)
        target=out/method/'train_edited.csv'; csv(d,target)
        synthetic=d[d.event_id.str.startswith('synthetic:')]
        removed=len(set(train.event_id)-set(d.event_id)); added=len(synthetic)
        if (removed+added)!=budget: raise ValueError('event multiset budget')
        if len(synthetic) and method in ['random_add','coserec']:
            banned=set(map(tuple,negative[['user_id','item_id']].to_numpy()))|set(map(tuple,train[['user_id','item_id']].to_numpy()))
            if any(pair in banned for pair in map(tuple,synthetic[['user_id','item_id']].to_numpy())): raise ValueError('forbidden pair')
        if not d.label.eq(1).all() or not d.event_id.is_unique: raise ValueError('invalid training events')
        manifests[method]={'method':method,'seed':SEED,'input_sha256':sha(train_only/'train.csv'),
            'forbidden_pairs_sha256':sha(train_only/'forbidden_pairs.csv'),'edited_sha256':sha(target),
            'budget':budget,'removed':removed,'added':added,'events':len(d),
            'unique_pairs':len(d[['user_id','item_id']].drop_duplicates()),
            'empty_history_users':nusers-int(d.user_id.nunique()),'active_items':int(d.item_id.nunique()),
            'timestamp_range':[int(d.timestamp.min()),int(d.timestamp.max())],
            'operator':'insert-only' if method=='coserec' else method,
            'coserec':{'sub_frac':0,'top_n':20,'user_weighting':'history_length','stamp':'adjacent'} if method=='coserec' else None,
            'timestamp_rule':'retain original timestamp' if method in ['baseline','random_drop','uniform_prune','repeat_add'] else ('user train span; before anchor by 1ms' if method=='coserec' else 'uniform inside user train span'),
            'future_inputs_read':[]}
        save_json(target.parent/'manifest.json',manifests[method])
    save_json(out/'manifest.json',manifests)
    return manifests

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--train-only',type=Path,default=DATA/'train_only')
    p.add_argument('--out',type=Path,default=RUNTIME/'edits'); a=p.parse_args()
    print(apply(a.train_only,a.out))
