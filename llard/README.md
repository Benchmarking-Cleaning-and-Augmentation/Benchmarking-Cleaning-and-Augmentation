# LLaRD-based head drop (Bonwoo)

LLaRD(Wang et al., WWW 2025, "Unleashing the Power of Large Language Model for Denoising Recommendation")의 LLM 지식 생성 방식을 가져와서, **인기(head) 아이템의 학습 상호작용 중 LLM이 noise로 판단한 것부터 5% 예산만큼 제거하는** 데이터 정제 방법입니다. 팀 벤치마크(ML-1M, Amazon Video Games 2023 / BPR, LightGCN, SASRec)에서 같은 예산의 무작위 제거와 비교합니다.

| 방법 | 이름 (`--methods`) | 무엇을 지우나 |
| --- | --- | --- |
| **LLaRD-based head drop** | `llard_head_drop` | head 아이템 상호작용 중 LLM이 고른 순서대로 5% |
| **Head random drop** (대조군) | `head_random_drop` | 같은 head 상호작용 후보에서 같은 개수를 무작위로 |

두 방법은 후보(head 아이템 상호작용), 예산(학습 상호작용의 5%), 유저당 최소 1개 유지 조건이 모두 같습니다. **다른 것은 "어떤 head 엣지를 고르는가"뿐**이므로, 두 방법의 차이가 곧 LLM 판단의 효과입니다.

공유 파일(`src/prepare_data.py`, `run_backbone.py`, `evaluate.py`, `metrics.py`, `intervene.py`, `contract.py`, `run_grid.py`, `config/`, `tests/`)은 수정하지 않았습니다. 두 방법은 팀 계약(`src/interventions/contract.py`)을 따르는 정제 스크립트여서, `run_grid.py --methods llard_head_drop`처럼 다른 방법과 똑같이 실행됩니다.

## 왜 head만 지우나

- 처음에는 LLM noise를 **전체 아이템에서** 제거했습니다. 그런데 noise 중에서 선호 임베딩 cosine이 낮은 쪽부터 지우다 보니 tail 엣지가 학습 데이터 내 비중보다 많이 지워졌습니다(ML-1M: 제거된 엣지의 head 비중 60.4%, 학습 데이터 64.8%. Video Games: 58.5% vs 71.2%). 그 결과 인기 편향이 오히려 커졌습니다.
- 그래서 후보를 head 아이템 상호작용으로 제한했습니다. tail 상호작용은 절대 지우지 않습니다.
- 다만 head를 깎는 것 자체로도 편향은 줄어듭니다. 그래서 같은 후보에서 무작위로 지우는 `head_random_drop`을 대조군으로 함께 돌립니다.
- head = 팀 고정 분할의 학습 상호작용 수 상위 20% 아이템입니다(`data/<ds>/item_stats.csv`의 `group == "head"`). ML-1M은 683개 아이템이 상호작용의 64.8%, Video Games는 5,122개가 71.2%를 차지합니다.

## 파이프라인

```
팀 분할 data/<ds>/{train,valid,test}.csv, item_stats.csv
   │
   │  1. LLM 지식 생성 (데이터셋당 한 번, llard/)
   │     prepare.py        팀 분할 → LLaRD 형식 + 프롬프트용 텍스트
   │     gen_preference.py 아이템/유저 profile → keywords        (Qwen3.6-35B-A3B-FP8, vLLM)
   │     embed.py          profile+keywords 임베딩                (Qwen3-Embedding-8B)
   │     gen_relation.py   유저별 4단계 CoT
   │                         Step 1: 학습 이력 아이템을 High / Medium / Low로 평가
   │                         Step 2: Low 중 noise 식별
   │                         Step 3·4: 2-hop 유저/아이템 (원본 LLaRD 모델용, head drop에는 안 쓰임)
   ▼
data/<ds>/llard/edge_scores.csv   학습 엣지마다 tier(0 noise, 1 Low, 2 Medium, 3 미평가, 4 High)와 cos
   │
   │  2. 정제 (CPU, 수 초, 결정적)
   │     src/interventions/llard_head_drop.py   head 엣지를 (tier, cos) 오름차순으로 예산만큼 제거
   │     src/interventions/head_random_drop.py  head 엣지를 무작위로 같은 개수 제거
   ▼
runs/<ds>/<method>-5pct-<backbone>-s<seed>/train_edited.csv
   │
   │  3. 학습·평가 (팀 run_grid.py: 백본 학습 → top-50 → src/evaluate.py)
   ▼
results/<ds>/*.csv → llard/analysis/collect_results.py → all_runs.csv, summary.csv
```

### 제거 순서 (llard_head_drop)

head 아이템 상호작용만 후보로 두고, 아래 순서로 정렬해 앞에서부터 예산만큼 지웁니다.

1. **tier**: Step 2 noise → Low → Medium → 미평가(Step 1 창 밖의 오래된 이력) → High
2. 같은 tier 안에서는 **cos**(유저와 아이템의 선호 임베딩 cosine)가 낮은 것부터
3. 그래도 같으면 seed로 정한 무작위 순서

5% 예산은 ML-1M 39,986개, Video Games 31,253개입니다. 두 데이터셋 모두 head 후보 중 Step 2 noise가 예산보다 많아서, 실제로 지워지는 것은 전부 LLM이 noise로 판단한 head 엣지입니다. 그중 어떤 것을 지울지는 cos가 정합니다.

## 구성

```
src/interventions/
  llard_head_drop.py   LLaRD-based head drop
  head_random_drop.py  Head random drop (대조군)
llard/
  prepare.py           Phase 5  팀 분할 → LLaRD 형식(traindata/valdata/testdata.npy, id 맵, 텍스트)
  gen_preference.py    Phase 6  item/user profile → keywords → prf_k/usr_prf.pkl, itm_prf.pkl
  embed.py             Phase 7  Qwen3-Embedding-8B로 profile || keywords 인코딩 → prf_k/*_emb_np.pkl
  gen_relation.py      Phase 8  4단계 CoT → edge_scores.csv, cot_traces.jsonl, rel_k/*.npy
  llm_client.py        비동기 vLLM 클라이언트: JSONL 캐시(재시작 가능), 서버 샤딩, JSON schema, 재시도
  common.py            경로, 데이터셋 설정, 모델 이름
  prompts/original/    LLaRD·RLMRec 원본 프롬프트 (그대로 복사)
  prompts/adapted/     실제로 쓴 프롬프트 + 원본과의 diffs/
  scripts/
    submit_all.sh      전체 실험 제출 (지식 생성 → 학습), 1-GPU 잡, 동시 최대 4개
    submit_three_seeds.sh  4개 데이터셋 × 3 seed 실험 제출 (아래 "3-seed 실험" 참고)
    llm_shard.sbatch   LLM 단계의 샤드 1개 (1 GPU, 자체 vLLM 서버, 실패율 검사 포함)
    pref_export.sbatch profile과 keywords 캐시 → prf_k/*.pkl (CPU)
    embed.sbatch       임베딩 (1 GPU)
    finalize.sbatch    결과 수집과 LaTeX 표 생성 (CPU)
    env.sh             파이썬 경로, HF 캐시, vLLM 런타임 설정
    serve_llm.sh       GPU당 vLLM 서버 1개 띄우기/내리기
    knowledge.sbatch   Phase 5–8 (단독 실행용, submit_all.sh는 Phase 7까지만 씀)
    cot_shard.sbatch   CoT 한 단계의 샤드 1개 (1 GPU)
    export.sbatch      CoT 캐시 → edge_scores.csv (CPU)
    run_queue.py       학습 run 목록 (method × backbone × seed), 끝난 run은 건너뜀
    train_array.sbatch run_queue.py의 i번째 run을 GPU 1장에서 실행
  analysis/
    collect_results.py run별 결과 합치기, seed 평균
    edge_popularity.py 제거된 엣지의 인기도 (두 방법이 같은 인기도의 엣지를 지웠는지 확인)
    knowledge_summary.py 지식 생성 통계 (처리량, truncation, hallucination 비율)
    make_tex_tables.py seed 평균과 표준편차로 LaTeX 표 생성 (results/tex/)
  docs/deviations.md   논문·공식 코드와 다르게 한 것과 이유
```

LLM, 임베딩 모델, 데이터셋, 생성된 지식(`data/<ds>/llard/`), 학습 결과(`runs/`, `results/`)는 레포에 없습니다(`.gitignore`).

## 환경

| | 내용 |
| --- | --- |
| 생성용 `envs/llm` | Python 3.12, vLLM 0.32.0, torch 2.13 cu129, transformers 5.19.0 |
| 학습용 `envs/rec` | Python 3.12, RecBole 1.2.1, torch 2.8 cu128, faiss-cpu 1.15.1, numba 0.68.1 |
| LLM | `Qwen/Qwen3.6-35B-A3B-FP8` (commit `95a723d0`), non-thinking, max len 32,768 |
| 임베딩 | `Qwen/Qwen3-Embedding-8B` (commit `1d8ad4ca`), 4096-d |
| GPU | H100 80GB. LLM은 GPU 1장에 서버 1개(TP=1) |

`llard/scripts/env.sh`가 경로를 정합니다. 다른 서버에서는 `LLARD_ENVS=<venv 폴더> HF_HOME=<HF 캐시>`로 바꿔 쓰면 됩니다. Amazon 아이템 텍스트는 Amazon Reviews 2023 `meta_<카테고리>.jsonl.gz`에서 읽으므로 `LLARD_AMAZON_META_DIR=<폴더>`로 위치를 지정합니다. ML-1M 텍스트는 `data/raw/ml-1m/movies.dat`에서 읽습니다. 잡 안에서는 `HF_HUB_OFFLINE=1`이라서 모델을 미리 HF 캐시에 받아 두어야 합니다.

## 실행

모든 명령은 레포 루트에서 실행합니다. 팀 데이터(`data/ml1m`, `data/amazon_video_games`)가 먼저 있어야 합니다(레포 루트 README 참고).

```bash
# 전체: 데이터셋별 지식 생성 → 학습 (baseline, llard_head_drop, head_random_drop × BPR/LightGCN/SASRec, seed 1)
bash llard/scripts/submit_all.sh ml1m amazon_video_games
#   DRY_RUN=1 을 앞에 붙이면 sbatch 명령만 출력
#   끊기거나 실패하면 같은 명령을 다시 실행. 모든 단계가 이어서 돌아감

# 지식이 이미 있으면 학습만, seed 추가
SKIP_KNOWLEDGE=1 QUEUE_ARGS="--seeds 2 3" bash llard/scripts/submit_all.sh ml1m amazon_video_games

# 정제만 단독으로 (GPU 불필요)
source llard/scripts/env.sh
$PY_REC src/interventions/llard_head_drop.py  --data data/ml1m --out runs/test_hd --budget_frac 0.05 --seed 1
$PY_REC src/interventions/head_random_drop.py --data data/ml1m --out runs/test_hr --budget_frac 0.05 --seed 1

# 한 조건만 학습·평가 (팀 파이프라인)
$PY_REC run_grid.py --data data/ml1m --methods llard_head_drop head_random_drop \
    --backbones BPR LightGCN SASRec --seeds 1 --budget_frac 0.05

# 집계와 분석
$PY_REC llard/analysis/collect_results.py --dataset ml1m
$PY_REC llard/analysis/edge_popularity.py --dataset ml1m \
    --runs runs/ml1m/llard_head_drop-5pct-BPR-s1 runs/ml1m/head_random_drop-5pct-BPR-s1
$PY_REC llard/analysis/knowledge_summary.py --datasets ml1m amazon_video_games
```

Smoke test(처음 20명만, `data/<ds>/llard_smoke/`에 따로 씀):

```bash
LLARD_KDIR=llard_smoke LIMIT=20 sbatch --gres=gpu:h100:1 --time=03:00:00 llard/scripts/knowledge.sbatch ml1m
```

## 3-seed 실험 (데이터셋 4개)

데이터셋 4개(ML-1M, Video Games, CDs and Vinyl, Baby Products)에서 baseline, `llard_head_drop`, `head_random_drop`을 BPR, LightGCN, SASRec과 seed 1, 2, 3으로 돌립니다. 모두 108 run이고 끝난 run은 건너뜁니다.

```bash
# 새 Amazon 데이터셋 준비 (CPU, 한 번만)
python src/prepare_presplit.py --train <dir>/CDs_and_Vinyl.train.csv --valid <dir>/CDs_and_Vinyl.valid.csv \
    --test <dir>/CDs_and_Vinyl.test.csv --out data/amazon_cds_and_vinyl
$PY_REC llard/prepare.py --dataset amazon_cds_and_vinyl      # amazon_baby_products도 같은 방식

# 전체 제출
bash llard/scripts/submit_three_seeds.sh
#   DRY_RUN=1 을 앞에 붙이면 sbatch 명령만 출력

# 중간 결과 표 (언제든 실행 가능, CPU)
bash llard/scripts/finalize.sbatch
```

모든 작업이 GPU 1장짜리라서 GPU가 한 장 비는 대로 시작합니다. 제출 순서가 곧 우선순위입니다.

1. `edge_scores.csv`가 없는 데이터셋의 지식 생성. 이 데이터셋의 `llard_head_drop` 학습이 여기에 묶여 있어서 가장 먼저 둡니다. 아이템 단계(profile, keywords) → 유저 단계(profile, keywords) → 임베딩과 CoT(Step 1, 2) → export 순서이고, LLM 단계는 샤드 8개 배열입니다.
2. 그 데이터셋의 `llard_head_drop` 학습 (export가 끝난 뒤).
3. 지식이 필요 없는 run (baseline, `head_random_drop`)과 지식이 이미 있는 데이터셋의 run. 남는 GPU를 채웁니다.
4. 모든 학습 배열이 끝나면 `finalize.sbatch`가 결과를 모아 `results/tex/`에 표를 씁니다. `STATUS.md`에 빠진 run이 나옵니다.

새 두 데이터셋에서는 CoT Step 3, 4를 돌리지 않습니다. head drop은 Step 1, 2의 결과만 읽고, 같은 대화에서 뒤에 오는 Step 3, 4는 그 결과를 바꾸지 않기 때문입니다.

## 지식 생성 출력 (`data/<dataset>/llard/`)

| 파일 | 내용 |
| --- | --- |
| `user_map.csv`, `item_map.csv` | 팀 문자열 id ↔ LLaRD 정수 id |
| `traindata.npy`, `valdata.npy`, `testdata.npy` | LLaRD 형식 `{uid: [iid, ...]}` (시간순) |
| `items.jsonl`, `train_seq.csv` | 프롬프트용 텍스트, 평점 포함 학습 이력 |
| `demographics.csv` | ML-1M 성별/나이/직업. 분석 전용, 프롬프트에 넣지 않음 |
| `prf_k/usr_prf.pkl`, `itm_prf.pkl` | `{id: {"profile", "reasoning", "keywords"}}` |
| `prf_k/usr_emb_np.pkl`, `itm_emb_np.pkl` | (n, 4096) float32, L2 정규화 |
| **`edge_scores.csv`** | 학습 엣지마다 Step 1 등급, Step 2 noise 여부, tier, cos. **head drop의 입력** |
| `cot_traces.jsonl` | 유저별 CoT 기록(후보, 선택, 이유) |
| `cache/<stage>.jsonl` | 모든 요청/응답 원문. 재시작 시 이어서 진행 |
| `stats/*.json` | 처리량, 소요 시간, truncation, hallucination 비율 |

## 주요 결정

자세한 내용은 [docs/deviations.md](docs/deviations.md)에 있습니다.

- LLM은 팀의 LLM 기반 증강(LLMRec)과 같은 Qwen3.6-35B-A3B-FP8입니다. 두 LLM 기반 방법이 같은 생성 모델을 씁니다.
- 팀 고정 분할을 그대로 쓰고, 모델 선택은 valid로 합니다.
- Video Games 리뷰 텍스트는 쓰지 않고, 리뷰 자리에 평점을 넣습니다.
- 민감 속성(성별, 나이, 직업)은 기본적으로 프롬프트에 넣지 않습니다. `--use_sensitive_attrs`를 줄 때만 넣습니다.
- Step 2는 Low 아이템 중 noise를 **모두** 고르게 했습니다(공식 프롬프트는 유저당 1개).

## 결과 (seed 1)

예산은 5%이고 지표는 @20입니다. ↑는 높을수록, ↓는 낮을수록 좋습니다. LLaRD-based head drop은 표에서 `head drop`으로 줄여 썼습니다.

**MovieLens-1M**

| 백본 | 방법 | Recall ↑ | NDCG ↑ | ARP ↓ | APLT ↑ | Tail recall ↑ | Gini ↓ | Coverage ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BPR | baseline | 0.1046 | 0.0904 | 1142 | 0.120 | 0.0213 | 0.853 | 0.613 |
| | head drop | 0.0970 | 0.0859 | 1170 | 0.119 | 0.0210 | 0.862 | 0.593 |
| | head random drop | 0.0969 | 0.0770 | 1180 | 0.119 | 0.0208 | 0.862 | 0.585 |
| LightGCN | baseline | 0.1095 | 0.0937 | 1077 | 0.134 | 0.0266 | 0.840 | 0.625 |
| | head drop | 0.1023 | 0.0875 | 1029 | 0.169 | 0.0311 | 0.822 | 0.672 |
| | head random drop | 0.1003 | 0.0782 | 1094 | 0.141 | 0.0286 | 0.843 | 0.615 |
| SASRec | baseline | 0.2744 | 0.2379 | 617 | 0.386 | 0.1719 | 0.658 | 0.801 |
| | head drop | 0.2725 | 0.2360 | 629 | 0.381 | 0.1703 | 0.662 | 0.809 |
| | head random drop | 0.2699 | 0.2334 | 636 | 0.380 | 0.1685 | 0.665 | 0.804 |

**Amazon Video Games**

| 백본 | 방법 | Recall ↑ | NDCG ↑ | ARP ↓ | APLT ↑ | Tail recall ↑ | Gini ↓ | Coverage ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BPR | baseline | 0.0710 | 0.0313 | 381 | 0.084 | 0.0103 | 0.918 | 0.750 |
| | head drop | 0.0681 | 0.0300 | 346 | 0.096 | 0.0112 | 0.907 | 0.781 |
| | head random drop | 0.0682 | 0.0300 | 349 | 0.099 | 0.0115 | 0.902 | 0.803 |
| LightGCN | baseline | 0.0833 | 0.0370 | 338 | 0.060 | 0.0118 | 0.931 | 0.546 |
| | head drop | 0.0805 | 0.0357 | 311 | 0.068 | 0.0132 | 0.922 | 0.595 |
| | head random drop | 0.0797 | 0.0352 | 314 | 0.074 | 0.0129 | 0.918 | 0.626 |
| SASRec | baseline | 0.1422 | 0.0673 | 303 | 0.143 | 0.0372 | 0.911 | 0.624 |
| | head drop | 0.1408 | 0.0665 | 286 | 0.178 | 0.0438 | 0.877 | 0.792 |
| | head random drop | 0.1336 | 0.0625 | 317 | 0.113 | 0.0257 | 0.939 | 0.420 |

- 같은 개수의 head 엣지를 지울 때, head drop은 6개 조합 중 4개(ML-1M 3개, Video Games SASRec)에서 무작위 제거보다 정확도를 덜 잃었습니다. 나머지 2개(Video Games BPR, LightGCN)는 거의 같았습니다.
- 편향 감소가 가장 뚜렷한 조합은 ML-1M LightGCN과 Video Games SASRec입니다.
- baseline보다 Recall이 높아진 조합은 없습니다.
- seed 하나의 결과이므로, 작은 차이는 seed 2·3으로 확인해야 합니다.

## LLaRD+GCN 데이터 편집 (코드 이름 `consensus_*`)

LLM 신호(LLaRD knowledge)와 기준 LightGCN(teacher)이 둘 다 동의할 때만 학습 데이터를 고칩니다. 표에는 아래 이름을 쓰고, 코드와 파일에는 처음 정한 이름이 그대로 남아 있습니다.

| 표 이름 | 코드 이름 (`--methods`, 결과 파일, run 폴더) | 하는 일 |
| --- | --- | --- |
| LLaRD+GCN head drop | `consensus_drop` | head 상호작용 중 LLM이 noise로 보고 teacher도 그 유저 학습 아이템의 하위 절반으로 보는 것만 지움 (최대 5 %) |
| LLaRD+GCN tail add | `teacher_tail_add` | 위에서 지울 수만큼 유저마다 teacher 상위 tail 아이템을 추가 (지우지는 않음). LLM cosine이 유저 중앙값보다 낮은 아이템은 제외 |
| LLaRD+GCN head-to-tail swap | `consensus_swap` | 위 두 가지를 함께. 지운 head 상호작용 자리에 tail 아이템을 넣음 (같은 시간과 평점) |

- teacher: 같은 seed의 baseline LightGCN 체크포인트. `llard/teacher_scores.py --dataset <ds> --seed <s>`가 `data/<ds>/llard/teacher_s<s>/`에 점수를 씁니다.
- 방법 코드: `src/interventions/_consensus.py`와 이를 부르는 `consensus_drop.py`, `teacher_tail_add.py`, `consensus_swap.py`.
- 3-seed 실험은 LightGCN만 돌렸습니다 (teacher가 LightGCN). BPR와 SASRec은 seed 1 결과만 있습니다.
- 표: `llard/analysis/consensus_collect_3seed.py` → `results/consensus/lightgcn_3seed_summary.md`. 결과 사본은 `llard/results/consensus/`에 있습니다 (`results/`는 git에서 제외됨).
- ML-1M은 원본 train + valid를 이미 본 아이템으로 가리고 다시 채점한 값을 씁니다 (`llard/analysis/fixed_mask_eval.py`). 팀 파이프라인은 편집된 train으로 가리기 때문에, 추가 방법은 유리하고 제거 방법은 불리해집니다. Amazon은 유저당 test 아이템이 1개라 차이가 거의 없어서 공식 값을 씁니다.

## 논문 표와 그림 (Table 2, Table 3, Figure 1)

`llard/analysis/paper_collect.py`가 팀원 브랜치 결과를 모아 LightGCN 기준 표를 만듭니다. 각 방법은 같은 파이프라인, 같은 seed의 baseline과 비교하고, 변화율은 seed 평균끼리의 비율입니다.

| 출처 | 방법 | 비교 기준 |
| --- | --- | --- |
| bonwoo (이 브랜치) | LLaRD head drop, head random drop, LLaRD+GCN 3종 | 내 baseline |
| youngmin (Baby Products) | uniform_prune, random_add, repeat_add, CoSeRec (insert) | youngmin baseline |
| yeji (CDs and Vinyl) | uniform_prune, random_add (seed 1-3), repeat_add, CoSeRec (seed 1) | yeji baseline |
| esther (LLMRec) | LLMRec | 팀 RecBole LightGCN |
| progress report (seed 1) | ML-1M, Video Games의 Random −5 %, CoSeRec | 보고서 값 |

- 입력 사본: `llard/results/paper/inputs/` (다른 브랜치 파일을 그대로 복사).
- 출력: `llard/results/paper/lightgcn_summary.csv`, `table_main_rows.tex`, `table_bias_rows.tex`, `fig_plane_points.json`.
- ML-1M: 내 run은 원본 train + valid mask로 다시 채점한 값. LLMRec은 원래 원본 mask를 쓰고, 추천 목록을 팀 지표 코드로 다시 채점해 Esther 값과 일치함을 확인했습니다 (`llmrec_*_rescored.csv`).
- Amazon: 두 mask 차이가 Recall 0.1 % 정도라 공식 값을 씁니다 (Video Games, Baby uniform_prune 목록으로 확인).
- progress report의 ML-1M seed 1 값(Random −5 %, CoSeRec)은 추천 목록이 없어 다시 채점하지 못했습니다. CoSeRec 체크포인트는 다시 만든 편집 데이터와 id가 맞지 않았습니다. 표에서 ‡로 표시합니다.
