"""Collect historical seed-1 evidence from remote branches without merging variants."""
import io,json,re,subprocess
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent

def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT)
def read(ref,path):return git('show',ref+':'+path)
def main():
    inventory=[]
    refs=git('for-each-ref','--format=%(refname:short)','refs/remotes/origin').decode().splitlines()
    for ref in refs:
        files=git('ls-tree','-r','--name-only',ref).decode().splitlines()
        candidates=[p for p in files if not p.startswith('experiments/baby_products/') and (p.endswith(('.csv','.ipynb')) or (p.endswith(('.json','.md')) and re.search('result|reference|README',p,re.I)))]
        inventory.append({'branch':ref,'commit':git('rev-parse',ref).decode().strip(),'candidates':[{ 'path':p,'blob':git('rev-parse',ref+':'+p).decode().strip()} for p in candidates]})
    (OUT/'branch_inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
    ref='origin/method/coserec';commit=git('rev-parse',ref).decode().strip()
    paths=['results_a100/baseline_colab_t4_results.csv','results_a100/results_ml1m.csv','results_a100/results_amazon_video_games.csv']
    records=[]
    for path in paths:
        raw=read(ref,path); dest=OUT/'sources/method_coserec'/path;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
        df=pd.read_csv(io.BytesIO(raw)); df=df[df.seed==1].copy()
        for row in df.to_dict('records'):
            if path.endswith('baseline_colab_t4_results.csv'):
                dataset='amazon_video_games' if row['run_name'].startswith('amazon_video_games-') else 'ml1m'
                variant='original_train';hardware='Colab T4';quality='recorded_csv_baseline'
            else:
                dataset='amazon_video_games' if 'amazon_video_games' in path else 'ml1m'
                variant='insert+substitute; sub_frac=0.5';hardware='A100';quality='csv_with_manifests_logs_and_rankings'
                mpath=f"results_a100/runs/{dataset}/{row['run_name']}/manifest.json"
                m=json.loads(read(ref,mpath));assert m['seed']==1 and m['sub_frac']==0.5
                for k in ['eval_step','stopping_step','operator','sub_frac','top_n','user_weighting']:
                    row[k]=m.get(k)
                target=OUT/'sources/method_coserec'/mpath;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(read(ref,mpath))
            row.update(dataset=dataset,variant=variant,hardware=hardware,source_quality=quality,source_branch=ref,source_commit=commit,source_path=path,source_blob=git('rev-parse',ref+':'+path).decode().strip())
            records.append(row)
    frame=pd.DataFrame(records)
    assert len(frame)==12 and set(frame.seed)=={1}
    assert not frame.duplicated(['dataset','method','backbone','seed']).any()
    frame.to_csv(OUT/'historical_seed1.csv',index=False)
    for path in ['results_a100/README.md','README.md']:
        p=OUT/'sources/method_coserec'/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(read(ref,path))
    reference=json.loads(read('origin/yunji','reference/ml1m_seed1.json'))
    (OUT/'sources').mkdir(exist_ok=True)
    (OUT/'sources/ml1m_seed1_legacy.json').write_text(json.dumps(reference,ensure_ascii=False,indent=2)+'\n')
    legacy=[]
    for name,metrics in reference['runs'].items():
        model,method=name.split('/')
        legacy.append(dict(dataset='ml1m',method=method,backbone=model,seed=reference['seed'],**metrics,eligibility='excluded_from_primary_comparison',reason='Legacy last-epoch export; random_add held-out leakage risk',source_branch='origin/yunji',source_path='reference/ml1m_seed1.json'))
    pd.DataFrame(legacy).to_csv(OUT/'legacy_seed1_excluded.csv',index=False)
    # Preserve Markdown-only non-LLM controls separately; never silently replace CSV baselines.
    text=read('origin/bonwoo','llard/README.md').decode(); (OUT/'sources/bonwoo_llard_README.md').write_text(text)
    rows=[];dataset=None;model=None
    for line in text.splitlines():
        if line=='**MovieLens-1M**':dataset='ml1m'
        if line=='**Amazon Video Games**':dataset='amazon_video_games'
        if not dataset or not line.startswith('|'):continue
        cells=[x.strip() for x in line.strip('|').split('|')]
        if len(cells)!=9:continue
        if cells[0] in ['BPR','LightGCN','SASRec']:model=cells[0]
        if cells[1] not in ['baseline','head random drop']:continue
        try:values=list(map(float,cells[2:]))
        except ValueError:continue
        rows.append(dict(dataset=dataset,method='baseline' if cells[1]=='baseline' else 'head_random_drop',backbone=model,seed=1,**dict(zip(['recall@20','ndcg@20','arp@20','aplt@20','tail_recall@20','gini@20','coverage@20'],values)),source_branch='origin/bonwoo',source_commit=git('rev-parse','origin/bonwoo').decode().strip(),source_path='llard/README.md',source_quality='rounded_markdown_only',eligibility='auxiliary_not_primary'))
    assert len(rows)==12
    pd.DataFrame(rows).to_csv(OUT/'auxiliary_rounded_seed1.csv',index=False)
    print('Branches scanned:',len(refs),'primary historical seed-1 CSV rows:',len(frame),'excluded legacy:',len(legacy),'auxiliary rounded:',len(rows))
    print(frame.groupby(['dataset','method']).size().to_string())

if __name__=='__main__':main()
