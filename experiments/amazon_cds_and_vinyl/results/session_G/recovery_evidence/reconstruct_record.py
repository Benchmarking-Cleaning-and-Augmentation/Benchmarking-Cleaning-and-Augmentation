"""Recover numerical evidence from this chat's previously observed tool output, not original files."""
from pathlib import Path
import csv,json,statistics,zipfile
P=Path(__file__).parent
metrics=['recall','ndcg','arp','aplt','tail_recall','tail_recall_support','gini','coverage']
values={10:[(.0983079854047596,.0005586441369368028),(.05905410941944083,.0004025649941988142),(74.40655978559204,1.0980629161970055),(.29758656505968334,.010233652567562751),(.0443445503562488,.0005803275299076279),(55392.,0.),(.7645162219493772,.008544674616248487),(.8496176942299802,.011412267824673441)],20:[(.13100466057455304,.00048174713320921393),(.06729171155220383,.0003639300992133009),(72.87207301387409,1.1009758092584585),(.2921615163550647,.009828447701270794),(.059551319083381474,.0011899111225928923),(55392.,0.),(.7549757051873089,.008491579187987687),(.9261385252321808,.007398655207026229)],50:[(.18496184356399412,.0013129894525894777),(.07797179489466828,.0005255006962420875),(69.17956106644279,1.0125903522509545),(.29726807452613907,.008950802762352203),(.08704024648565377,.002087176121516001),(55392.,0.),(.7358806459143827,.008129794178624649),(.9786580135019208,.003309621655700036)]}
with (P/'metrics_summary-recovered-from-chat.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['backbone','method','k','metric','mean','std_ddof1','n_seeds','provenance'])
 for k,pairs in values.items():
  for m,(avg,sd) in zip(metrics,pairs):w.writerow(['SASRec','uniform_prune',k,m,avg,sd,3,'2026-11-27T22:54Z aggregate.py tool output in this chat'])
ndcg=['0.06765127365883428','0.06692356533300062','0.06730029566477658']
with (P/'ndcg20_by_seed-recovered-from-chat.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['seed','test_ndcg20','epochs_completed','best_epoch_zero_based','validation_ndcg20'])
 for i,epochs,best,val,n in zip((1,2,3),(160,130,100),(134,104,74),(.0546,.0543,.0548),ndcg):w.writerow([i,n,epochs,best,val])
assert abs(statistics.mean(map(float,ndcg))-values[20][1][0])<1e-16
assets=[(1,'SASRec-s1-best.pth',69925415,'66d996e18fe62725337f41d04a40fae64152d74a3c5f564fdb1973a24492d254'),(1,'SASRec-s1-topk.csv.gz',59955778,'47265ee058f9c1908446dde96456162127bc91273a7ec858b25d423f2336384a'),(2,'SASRec-s2-best.pth',69924665,'83df2df7d01b494796e9eea6505ffe0b0b353de0d85c07106699163eb7d8c7ed'),(2,'SASRec-s2-topk.csv.gz',60016933,'bd2e7dfb4163a7cb15c45fca9f3b6998f217c571f0792b5453253b319a93881b'),(3,'SASRec-s3-best.pth',69924665,'006efc22560995faa4052928fe49344571b4d87421981541e407ed287796e1e7'),(3,'SASRec-s3-topk.csv.gz',59911556,'9d844e7d8f84564722a3aae69db51998e5dbc89845eda8f017703dc26d1f7c73')]
(P/'expected-assets-recovered-from-chat.json').write_text(json.dumps([dict(seed=s,file=f,bytes=b,sha256=h,provenance='previous verification output in this chat; not proof of current artifact availability') for s,f,b,h in assets],indent=2)+'\n')
(P/'RECOVERY-NOTES.txt').write_text('Recovered from this chat\nThese are transcriptions of previously observed results, not recovered original native metric CSVs. All 24 mean/sample-SD statistics and the three test NDCG@20 values are retained. Original seed2/3 model and Top50 bytes are not reconstructible from hashes. No training was run. Original logs and full per-seed native metric rows remain missing unless found remotely.\n')
with zipfile.ZipFile(P/'chat-record-recovery.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in P.iterdir():
  if f.is_file() and f.name!='chat-record-recovery.zip':z.write(f,f.name)
print('Recovered 24 summary metric rows and 3 seed NDCG20 rows; numerical consistency passed.')
