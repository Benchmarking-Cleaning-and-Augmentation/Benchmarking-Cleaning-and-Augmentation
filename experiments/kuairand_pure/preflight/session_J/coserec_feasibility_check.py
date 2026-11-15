"""Scratch review only (session J): can pinned coserec.apply() meet the Pure budget insert-only
with train-only known-negative exclusion? Not a split, not an evaluator, no training."""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
import coserec
d=sys.argv[2]
a=pd.read_csv(d+'log_standard_4_08_to_4_21_pure.csv',usecols=['user_id','video_id','date','time_ms','is_click'])
tr=a[a.date<=20220417]
pos=tr[tr.is_click==1]; hl=pos.groupby('user_id').size(); elig=set(hl[hl>=2].index)
p=pos[pos.user_id.isin(elig)]
train=pd.DataFrame({coserec.USER:p.user_id.astype(str),coserec.ITEM:p.video_id.astype(str),coserec.RATING:1.0,coserec.TIME:p.time_ms}).reset_index(drop=True)
neg=tr[(tr.is_click==0)]; known_neg=set(zip(neg.user_id.astype(str),neg.video_id.astype(str)))
N=len(train); budget=int(np.floor(0.05*N)); print('N',N,'budget',budget,'known-neg pairs',len(known_neg))
for name,held in [('with train known-negative exclusion',known_neg),('without exclusion',None)]:
    t=time.time(); out=coserec.apply(train,None,budget,np.random.default_rng(1),heldout=held,top_n=20,sub_frac=0.0,stamp_mode='adjacent')
    add=out.iloc[N:]; pairs=set(zip(add[coserec.USER],add[coserec.ITEM]))
    print(f'{name}: added {len(add)} / {budget} (met={len(add)==budget}), removed {N-len(out.iloc[:N])}, '
          f'added pairs hitting known negatives {len(pairs & known_neg)}, new items outside vocab {len(set(add[coserec.ITEM])-set(train[coserec.ITEM]))}, '
          f'stamp outside user span {int(((add.set_index(coserec.USER)[coserec.TIME] < train.groupby(coserec.USER)[coserec.TIME].min().reindex(add[coserec.USER]).values)).sum())}, {time.time()-t:.0f}s')
