# baby_products · 조합별 결과 (seed 1·2·3)

`<method>/<backbone>/seed<k>/`에 같은 조합의 seed가 모여 있습니다. 원본(provenance)은 `../results/`의 session_*/extension_* 폴더이며 그대로 두었습니다. 이 폴더는 `experiments/build_results_by_combo.py`가 원본에서 복사해 만든 것이라 직접 고치지 말고 스크립트를 다시 실행하세요.

각 seed 폴더: `metrics.csv` · `manifest.json` · `status.json` · `log.txt` · `resolved_config.json` · `env/`(환경·데이터 해시) · `edit/`(편집 manifest·provenance·train SHA-256) · `attempts/`(재시작·중단 로그) · `weights.json`(가중치 위치, 업로드 상태) · `top50.csv.xz`(Baby)/`top50.csv.gz`(Pure)(사용자별 top-50 추천 목록, `user_id,rank,item_id`) · `SOURCE.md`. 원본에 해당 파일이 없으면 그 칸은 비어 있으며(만들어 내지 않음) 목록은 [missing_files.csv](missing_files.csv)에 있습니다. KuaiRand-Pure는 편집 정보가 `manifest.json` 안에 있어 `edit/`가 없습니다.

top-50 추천 목록은 `<dataset>/top50/`에 올라온 파일과 학습한 머신이 seed 폴더에 직접 넣은 파일을 모두 쓰며, 재생성해도 유지됩니다. 100MB를 넘는 파일은 `top50.csv.*.part-NN`으로 쪼개고 `cat top50.csv.xz.part-* > top50.csv.xz`로 합칩니다(체크섬은 `top50.sha256`). 가중치·이벤트 점수 파일은 올리지 않습니다. seed 1은 원래 18회 실험이고 seed 2·3은 추가 seed입니다.

`test_ndcg@20`는 조합별 seed 간 비교용 대표 지표이며, 전체 지표는 각 폴더의 `metrics.csv`에 있습니다.

| method | backbone | seed 1 | seed 2 | seed 3 |
|---|---|---:|---:|---:|
| baseline | BPR | [0.0120](baseline/BPR/seed1/) | [0.0129](baseline/BPR/seed2/) | [0.0130](baseline/BPR/seed3/) |
| baseline | LightGCN | [0.0146](baseline/LightGCN/seed1/) | [0.0145](baseline/LightGCN/seed2/) | [0.0144](baseline/LightGCN/seed3/) |
| baseline | SASRec | [0.0262](baseline/SASRec/seed1/) | [0.0275](baseline/SASRec/seed2/) | [0.0277](baseline/SASRec/seed3/) |
| random_drop | BPR | [0.0125](random_drop/BPR/seed1/) | [0.0128](random_drop/BPR/seed2/) | [0.0125](random_drop/BPR/seed3/) |
| random_drop | LightGCN | [0.0144](random_drop/LightGCN/seed1/) | [0.0138](random_drop/LightGCN/seed2/) | [0.0140](random_drop/LightGCN/seed3/) |
| random_drop | SASRec | [0.0253](random_drop/SASRec/seed1/) | [0.0272](random_drop/SASRec/seed2/) | [0.0267](random_drop/SASRec/seed3/) |
| random_add | BPR | [0.0128](random_add/BPR/seed1/) | [0.0127](random_add/BPR/seed2/) | [0.0125](random_add/BPR/seed3/) |
| random_add | LightGCN | [0.0144](random_add/LightGCN/seed1/) | [0.0137](random_add/LightGCN/seed2/) | [0.0138](random_add/LightGCN/seed3/) |
| random_add | SASRec | [0.0267](random_add/SASRec/seed1/) | [0.0264](random_add/SASRec/seed2/) | [0.0264](random_add/SASRec/seed3/) |
| repeat_add | BPR | [0.0129](repeat_add/BPR/seed1/) | [0.0131](repeat_add/BPR/seed2/) | [0.0128](repeat_add/BPR/seed3/) |
| repeat_add | LightGCN | [0.0146](repeat_add/LightGCN/seed1/) | [0.0147](repeat_add/LightGCN/seed2/) | [0.0144](repeat_add/LightGCN/seed3/) |
| repeat_add | SASRec | [0.0262](repeat_add/SASRec/seed1/) | [0.0262](repeat_add/SASRec/seed2/) | [0.0264](repeat_add/SASRec/seed3/) |
| uniform_prune | BPR | [0.0123](uniform_prune/BPR/seed1/) | [0.0123](uniform_prune/BPR/seed2/) | [0.0128](uniform_prune/BPR/seed3/) |
| uniform_prune | LightGCN | [0.0137](uniform_prune/LightGCN/seed1/) | [0.0139](uniform_prune/LightGCN/seed2/) | [0.0141](uniform_prune/LightGCN/seed3/) |
| uniform_prune | SASRec | [0.0256](uniform_prune/SASRec/seed1/) | [0.0258](uniform_prune/SASRec/seed2/) | [0.0263](uniform_prune/SASRec/seed3/) |
| coserec | BPR | [0.0130](coserec/BPR/seed1/) | [0.0131](coserec/BPR/seed2/) | [0.0126](coserec/BPR/seed3/) |
| coserec | LightGCN | [0.0149](coserec/LightGCN/seed1/) | [0.0145](coserec/LightGCN/seed2/) | [0.0144](coserec/LightGCN/seed3/) |
| coserec | SASRec | [0.0267](coserec/SASRec/seed1/) | [0.0268](coserec/SASRec/seed2/) | [0.0262](coserec/SASRec/seed3/) |

빠진 칸: 0개 / 54개
