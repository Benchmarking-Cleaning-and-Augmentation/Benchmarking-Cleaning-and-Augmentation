"""Prepare fixed warm exposure splits; editing receives train-only files."""
import argparse, hashlib, json, tarfile
from pathlib import Path
import numpy as np
import pandas as pd
from common import DATA, HERE, csv, files_under, ordered, save_json, sha
FILES = {'early':'log_standard_4_08_to_4_21_pure.csv',
         'standard_test':'log_standard_4_22_to_5_08_pure.csv',
         'random_test':'log_random_4_22_to_5_08_pure.csv'}
COLS=['user_id','video_id','date','time_ms','is_click','is_rand','tab']

def stats(d):
    return dict(events=len(d), users=int(d.user_id.nunique()), items=int(d.item_id.nunique()),
                positives=int(d.label.sum()), negatives=int((d.label==0).sum()),
                dates=[int(d.date.min()),int(d.date.max())] if len(d) else [],
                tabs={str(k):{'events':len(g),'positives':int(g.label.sum()),'positive_rate':float(g.label.mean())}
                      for k,g in d.groupby('tab')})

def load_raw(path, expected_rand, bounds):
    d=pd.read_csv(path,usecols=COLS)
    if d.isna().any().any(): raise ValueError(f'nulls in {path}')
    for col in COLS:
        if not np.equal(d[col],d[col].astype('int64')).all(): raise ValueError(f'nonintegral {col}')
        d[col]=d[col].astype('int64')
    if not d.is_click.isin([0,1]).all() or not (d.is_rand==expected_rand).all(): raise ValueError('label/is_rand')
    if not d.date.between(*bounds).all(): raise ValueError('date range')
    if (d[['user_id','video_id','time_ms','tab']]<0).any().any(): raise ValueError('negative identifiers/time')
    # Source calendar is China Standard Time; never use local system timezone.
    actual=pd.to_datetime(d.time_ms,unit='ms',utc=True).dt.tz_convert('Asia/Shanghai').dt.strftime('%Y%m%d').astype(int)
    # date is authoritative by pure-v1; source timestamps can fall on prior calendar day.
    d.attrs['date_time_mismatches']=int((actual!=d.date).sum())
    d['event_id']=[f'{path.name}:{n:09d}' for n in range(1,len(d)+1)]
    return d.rename(columns={'video_id':'item_id','time_ms':'timestamp','is_click':'label'})

def train_artifacts(train,out):
    positives=train[train.label==1]
    counts=positives.groupby('user_id').size()
    users=np.sort(counts[counts>=2].index.to_numpy())
    positive=positives[positives.user_id.isin(users)].copy()
    items=np.sort(positive.item_id.unique())
    umap={int(u):i+1 for i,u in enumerate(users)}; imap={int(v):i+1 for i,v in enumerate(items)}
    folder=out/'train_only'; folder.mkdir(parents=True,exist_ok=True)
    csv(pd.DataFrame({'original_user_id':users,'user_id':np.arange(1,len(users)+1)}),folder/'users.csv')
    csv(pd.DataFrame({'original_item_id':items,'item_id':np.arange(1,len(items)+1)}),folder/'items.csv')
    def mapped(d):
        d=d[d.user_id.isin(users)&d.item_id.isin(items)].copy()
        d['user_id']=d.user_id.map(umap); d['item_id']=d.item_id.map(imap)
        return ordered(d)
    warm=mapped(train); positive=warm[warm.label==1].copy(); positive['rating']=1
    csv(warm,folder/'train_exposures.csv'); csv(positive,folder/'train.csv')
    forbidden=warm[warm.label==0][['user_id','item_id']].drop_duplicates().sort_values(['user_id','item_id'])
    csv(forbidden,folder/'forbidden_pairs.csv')
    popularity=positive.groupby('item_id').size().rename('popularity').reset_index()
    popularity=popularity.sort_values(['popularity','item_id'],ascending=[False,True]).reset_index(drop=True)
    popularity['rank']=np.arange(1,len(popularity)+1)
    popularity['head']=popularity['rank']<=round(.2*len(popularity))
    csv(popularity,folder/'popularity.csv')
    return mapped,dict(users=len(users),items=len(items),positive_events=len(positive),
                       positive_unique_pairs=len(positive[['user_id','item_id']].drop_duplicates()),
                       zero_or_one_positive_users=int((counts<2).sum()),
                       train_all_users=int(train.user_id.nunique()),train_positive_users=len(counts))

def prepare(archive,out):
    out=Path(out); raw=out/'raw'; raw.mkdir(parents=True,exist_ok=True)
    expected=json.loads((HERE/'plan.json').read_text())['raw_archive_md5']
    md5=hashlib.md5(Path(archive).read_bytes()).hexdigest()
    if md5!=expected: raise ValueError(f'archive MD5 {md5} != {expected}')
    # Extract exactly approved regular CSV members, not arbitrary archive paths.
    with tarfile.open(archive,'r:gz') as t:
        for filename in FILES.values():
            matches=[m for m in t.getmembers() if Path(m.name).name==filename and m.isfile()]
            if len(matches)!=1: raise ValueError(filename)
            with t.extractfile(matches[0]) as source, (raw/filename).open('wb') as target:
                import shutil
                shutil.copyfileobj(source,target)
    early=load_raw(raw/FILES['early'],0,(20220408,20220421))
    train=early[early.date<=20220417].copy(); valid=early[early.date>=20220418].copy()
    mapping,eligible=train_artifacts(train,out)
    manifest={'archive_sha256':sha(archive),'archive_md5':md5,'raw_files':files_under(raw),
              'timezone':'Asia/Shanghai UTC+08:00; original date authoritative; source timestamp mismatch audited',
              'event_row_number':'1-based data row, excluding CSV header',
              'eligible':eligible,'splits':{},'train_only_hashes':files_under(out/'train_only')}
    splits={'train_exposures':train,'standard_valid':valid}
    for key in ['standard_test','random_test']:
        splits[key]=load_raw(raw/FILES[key],int(key=='random_test'),(20220422,20220508))
    ids=set()
    for key,d in splits.items():
        warm=mapping(d)
        if ids.intersection(warm.event_id): raise ValueError('overlapping event IDs')
        ids.update(warm.event_id)
        if key!='train_exposures': csv(warm,out/(key+'.csv'))
        manifest['splits'][key]={'raw':stats(d),'warm':stats(warm),'excluded_events':len(d)-len(warm),
            'excluded_fraction':(len(d)-len(warm))/len(d),
            'sha256':sha(out/'train_only/train_exposures.csv' if key=='train_exposures' else out/(key+'.csv')),
            'date_timestamp_mismatch_events':int((pd.to_datetime(d.timestamp,unit='ms',utc=True).dt.tz_convert('Asia/Shanghai').dt.strftime('%Y%m%d').astype('int64')!=d.date).sum()),
            'timestamp_min':int(d.timestamp.min()),'timestamp_max':int(d.timestamp.max())}
    # Time-ordered source dates must correspond to disjoint timestamp intervals.
    manifest['timestamp_boundary_overlap_ms']={'train_valid':max(0,int(train.timestamp.max()-valid.timestamp.min())),
        'valid_standard_test':max(0,int(valid.timestamp.max()-splits['standard_test'].timestamp.min()))}
    left=train.groupby('user_id').timestamp.max(); right=valid.groupby('user_id').timestamp.min()
    boundaries=left.to_frame('train_max').join(right.rename('valid_min')).dropna()
    manifest['per_user_train_valid_timestamp_overlap_users']=int((boundaries.train_max>=boundaries.valid_min).sum())
    manifest['all_source_users']=len(set().union(*(set(d.user_id) for d in splits.values())))
    manifest['all_source_items']=len(set().union(*(set(d.item_id) for d in splits.values())))
    save_json(out/'manifest.json',manifest)
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--archive',required=True,type=Path)
    p.add_argument('--out',type=Path,default=DATA); a=p.parse_args()
    print(json.dumps(prepare(a.archive,a.out),indent=2))
