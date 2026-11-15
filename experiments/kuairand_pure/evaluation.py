"""Exposure-event AUC and unique exposed-candidate ranking; no seen mask."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
KS=(10,20,50)

def auc(y,s):
    # Model scores are float32 and scipy's rankdata keeps that dtype, so rank sums of ~1e9..1e11 would round in float32.
    y=np.asarray(y); s=np.asarray(s,dtype=np.float64)
    if not np.isfinite(s).all(): raise ValueError('nonfinite model score')
    pos=int(y.sum()); neg=len(y)-pos
    if not pos or not neg: return None
    return float((rankdata(s)[y==1].sum()-pos*(pos+1)/2)/(pos*neg))

def response_metrics(d,s):
    s=np.asarray(s,dtype=np.float64)
    d=d[['user_id','label']].copy(); d['score']=s
    if not np.isfinite(s).all(): raise ValueError('nonfinite model score')
    d['rank']=d.groupby('user_id').score.rank(method='average')
    d['positive_rank']=d['rank']*d.label
    groups=d.groupby('user_id').agg(n=('label','size'),p=('label','sum'),r=('positive_rank','sum'))
    good=groups[(groups.p>0)&(groups.p<groups.n)].copy()
    per=(good.r-good.p*(good.p+1)/2)/(good.p*(good.n-good.p))
    return {'pooled_auc':auc(d.label.to_numpy(),np.asarray(s)),
            'user_weighted_auc':float(np.average(per,weights=good.n)) if len(good) else None,
            'macro_user_auc':float(per.mean()) if len(good) else None,
            'events':len(d),'positives':int(d.label.sum()),'negatives':int((d.label==0).sum()),
            'users':len(groups),'auc_users':len(good),'auc_events':int(good.n.sum()),
            'auc_excluded_users':len(groups)-len(good),'auc_excluded_events':len(d)-int(good.n.sum())}

def candidate_metrics(d,s):
    a=d[['user_id','item_id','label']].copy(); a['score']=s
    a=a.groupby(['user_id','item_id'],sort=False).agg(label=('label','max'),score=('score','first')).reset_index()
    a=a.sort_values(['user_id','score','item_id'],ascending=[True,False,True],kind='stable')
    a['position']=a.groupby('user_id').cumcount()+1
    relevant=a.groupby('user_id').label.sum(); support=relevant[relevant>0]
    counts=a.groupby('user_id').size()
    output={'users':len(counts),'positive_users':len(support),'excluded_no_positive_users':int((relevant==0).sum()),
            'unique_pairs':len(a),'candidate_count_quantiles':{str(q):float(counts.quantile(q)) for q in [0,.25,.5,.75,1]},'at_k':{}}
    for k in KS:
        picked=a[a.position<=k].copy(); picked['dcg']=picked.label/np.log2(picked.position+1)
        agg=picked.groupby('user_id').agg(hits=('label','sum'),dcg=('dcg','sum')).reindex(support.index,fill_value=0)
        idcg=np.array([np.sum(1/np.log2(np.arange(1,min(int(n),k)+1)+1)) for n in support])
        output['at_k'][str(k)]={'Recall':float((agg.hits/support).mean()) if len(support) else None,
            'NDCG':float((agg.dcg.to_numpy()/idcg).mean()) if len(support) else None,'support':len(support)}
    return output

def exposure_metrics(d,s,ranking=True):
    out=response_metrics(d,s)
    out['tabs']={str(tab):response_metrics(g,np.asarray(s)[g.index.to_numpy()]) for tab,g in d.reset_index(drop=True).groupby('tab')}
    if ranking: out['exposed_candidate_ranking']=candidate_metrics(d,s)
    return out

def popularity_metrics(top,pop,head):
    n=len(pop)-1; out={}
    for k in KS:
        x=np.asarray(top)[:,:min(k,top.shape[1])]
        counts=np.bincount(x.ravel(),minlength=n+1)[1:n+1]
        sorted_counts=np.sort(counts); total=counts.sum()
        gini=float(2*np.dot(np.arange(1,n+1),sorted_counts)/(n*total)-(n+1)/n) if total else None
        out[str(k)]={'ARP':float(pop[x].mean()),'APLT':float((~head[x]).mean()),
            'Gini':gini,'Coverage':float((counts>0).sum()/n),'users':len(x),'items':n,
            'slots':int(total),'effective_k':x.shape[1]}
    return out

def flatten_metrics(metrics,identity):
    rows=[]
    for source,value in metrics.items():
        if source=='full_vocabulary':
            for k,m in value.items():
                for metric in ['ARP','APLT','Gini','Coverage']:
                    rows.append(dict(identity,eval_source=source,metric=metric,K=int(k),value=m[metric],support=m['users']))
        else:
            for metric in ['pooled_auc','user_weighted_auc','macro_user_auc']:
                rows.append(dict(identity,eval_source=source,metric=metric,K=None,value=value[metric],support=value['events'] if metric=='pooled_auc' else value['auc_events']))
            for k,m in value.get('exposed_candidate_ranking',{}).get('at_k',{}).items():
                for metric in ['Recall','NDCG']:
                    rows.append(dict(identity,eval_source=source,metric=metric,K=int(k),value=m[metric],support=m['support']))
    return pd.DataFrame(rows)
