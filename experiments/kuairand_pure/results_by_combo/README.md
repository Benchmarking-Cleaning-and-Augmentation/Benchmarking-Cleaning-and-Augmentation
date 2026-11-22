# kuairand_pure · 조합별 결과 (seed 1·2·3)

`<method>/<backbone>/seed<k>/`에 같은 조합의 seed가 모여 있습니다. 원본(provenance)은 `../results/`의 session_*/extension_* 폴더이며 그대로 두었습니다. 이 폴더는 `experiments/build_results_by_combo.py`가 원본에서 복사해 만든 것이라 직접 고치지 말고 스크립트를 다시 실행하세요.

각 seed 폴더: `metrics.csv` · `manifest.json` · `status.json` · `log.txt` · `resolved_config.json` · `env/`(환경·데이터 해시) · `edit/`(편집 manifest·provenance·train SHA-256) · `attempts/`(재시작·중단 로그) · `weights.json`(가중치 위치, 업로드 상태) · `top50.csv.xz`(Baby)/`top50.csv.gz`(Pure)(사용자별 top-50 추천 목록, `user_id,rank,item_id`) · `SOURCE.md`. 원본에 해당 파일이 없으면 그 칸은 비어 있으며(만들어 내지 않음) 목록은 [missing_files.csv](missing_files.csv)에 있습니다. KuaiRand-Pure는 편집 정보가 `manifest.json` 안에 있어 `edit/`가 없습니다.

top-50 추천 목록은 `<dataset>/top50/`에 올라온 파일과 학습한 머신이 seed 폴더에 직접 넣은 파일을 모두 쓰며, 재생성해도 유지됩니다. 100MB를 넘는 파일은 `top50.csv.*.part-NN`으로 쪼개고 `cat top50.csv.xz.part-* > top50.csv.xz`로 합칩니다(체크섬은 `top50.sha256`). 가중치·이벤트 점수 파일은 올리지 않습니다. seed 1은 원래 18회 실험이고 seed 2·3은 추가 seed입니다.

`standard_test_user_weighted_auc`는 조합별 seed 간 비교용 대표 지표이며, 전체 지표는 각 폴더의 `metrics.csv`에 있습니다.

| method | backbone | seed 1 | seed 2 | seed 3 |
|---|---|---:|---:|---:|
| baseline | BPR | [0.5759](baseline/BPR/seed1/) | [0.5760](baseline/BPR/seed2/) | [0.5766](baseline/BPR/seed3/) |
| baseline | LightGCN | [0.5736](baseline/LightGCN/seed1/) | [0.5744](baseline/LightGCN/seed2/) | [0.5720](baseline/LightGCN/seed3/) |
| baseline | SASRec | [0.5808](baseline/SASRec/seed1/) | [0.5818](baseline/SASRec/seed2/) | [0.5827](baseline/SASRec/seed3/) |
| random_drop | BPR | [0.5749](random_drop/BPR/seed1/) | [0.5746](random_drop/BPR/seed2/) | [0.5752](random_drop/BPR/seed3/) |
| random_drop | LightGCN | [0.5727](random_drop/LightGCN/seed1/) | [0.5723](random_drop/LightGCN/seed2/) | [0.5714](random_drop/LightGCN/seed3/) |
| random_drop | SASRec | [0.5813](random_drop/SASRec/seed1/) | [0.5800](random_drop/SASRec/seed2/) | [0.5820](random_drop/SASRec/seed3/) |
| random_add | BPR | [0.5740](random_add/BPR/seed1/) | [0.5751](random_add/BPR/seed2/) | [0.5745](random_add/BPR/seed3/) |
| random_add | LightGCN | [0.5736](random_add/LightGCN/seed1/) | [0.5722](random_add/LightGCN/seed2/) | [0.5741](random_add/LightGCN/seed3/) |
| random_add | SASRec | [0.5807](random_add/SASRec/seed1/) | [0.5832](random_add/SASRec/seed2/) | [0.5821](random_add/SASRec/seed3/) |
| repeat_add | BPR | [0.5759](repeat_add/BPR/seed1/) | [0.5757](repeat_add/BPR/seed2/) | [0.5760](repeat_add/BPR/seed3/) |
| repeat_add | LightGCN | [0.5745](repeat_add/LightGCN/seed1/) | [0.5725](repeat_add/LightGCN/seed2/) | [0.5724](repeat_add/LightGCN/seed3/) |
| repeat_add | SASRec | [0.5799](repeat_add/SASRec/seed1/) | [0.5821](repeat_add/SASRec/seed2/) | [0.5813](repeat_add/SASRec/seed3/) |
| uniform_prune | BPR | [0.5755](uniform_prune/BPR/seed1/) | [0.5754](uniform_prune/BPR/seed2/) | [0.5756](uniform_prune/BPR/seed3/) |
| uniform_prune | LightGCN | [0.5717](uniform_prune/LightGCN/seed1/) | [0.5738](uniform_prune/LightGCN/seed2/) | [0.5724](uniform_prune/LightGCN/seed3/) |
| uniform_prune | SASRec | [0.5810](uniform_prune/SASRec/seed1/) | [0.5825](uniform_prune/SASRec/seed2/) | [0.5820](uniform_prune/SASRec/seed3/) |
| coserec | BPR | [0.5768](coserec/BPR/seed1/) | [0.5760](coserec/BPR/seed2/) | [0.5759](coserec/BPR/seed3/) |
| coserec | LightGCN | [0.5730](coserec/LightGCN/seed1/) | [0.5730](coserec/LightGCN/seed2/) | [0.5752](coserec/LightGCN/seed3/) |
| coserec | SASRec | [0.5811](coserec/SASRec/seed1/) | [0.5811](coserec/SASRec/seed2/) | [0.5831](coserec/SASRec/seed3/) |

빠진 칸: 0개 / 54개
