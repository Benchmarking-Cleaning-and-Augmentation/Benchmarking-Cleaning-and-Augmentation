# LLMRec 재현 실험 정리 (DS535)

LLMRec(WSDM 2024)을 팀 벤치마크와 같은 데이터 분할과 지표로 다시 돌린 결과입니다. 원본 저장소의 README는 이 문서 아래쪽의 [원본 README](#원본-readme)에 그대로 남겨 두었습니다.

## 요약

- **정확도**: ML-1M과 ML-1M sparse에서는 LightGCN보다 높습니다(Recall@20 +4.5%, +4.8%). Video Games에서는 조금 낮습니다(−1.0%).
- **인기 편향**: LLMRec은 편향을 해결하지 못했습니다. ML-1M에서는 ARP가 1000에서 1098로 오르고 Coverage는 0.70에서 0.53으로 떨어집니다. ML-1M sparse에서는 ARP가 낮아지지만 Coverage도 함께 떨어집니다.
- **LLM 선호 쌍(u-i aug)**: 확실한 효과가 없습니다. ML-1M sparse에서 LLM 답을 3번 새로 생성해 평균을 내면, 선호 쌍이 있는 쪽과 없는 쪽이 같습니다(0.0496, 0.0497).
- **비주류 취향 사용자**: 데이터가 부족한 ML-1M sparse에서는 비주류 사용자일수록 이득이 큽니다(가장 비주류인 그룹 +15.1%). 데이터가 많은 ML-1M에서는 반대로 주류 사용자에게 이득이 갑니다.
- **논문 수치와의 차이**: 논문은 MovieLens에서 +37%를 보고했지만, 우리는 +4~5%입니다. 데이터 조건과 평가 방식이 다릅니다([아래](#논문과-다른-점)).

## LLMRec 방법

그래프 추천 모델(LightGCN 계열)에 LLM이 만든 정보 세 가지를 더하는 방법입니다. 아이템의 이미지·텍스트 특징도 함께 씁니다.

| 증강 | LLM이 하는 일 | 모델에 들어가는 방식 | 옵션 |
| --- | --- | --- | --- |
| 선호 쌍 (u-i aug) | LightGCN 상위 10개 후보를 보고, 좋아할 것 1개와 싫어할 것 1개를 고릅니다 | BPR 학습 쌍으로 추가합니다 | `aug_sample_rate` |
| 사용자 프로필 | 사용자 기록을 보고 나이대, 선호 장르 같은 프로필을 씁니다 | 텍스트 임베딩으로 바꿔 사용자 표현에 더합니다 | `user_cat_rate` |
| 아이템 속성 | 아이템 제목 등을 보고 감독, 국가, 언어 같은 속성을 씁니다 | 텍스트 임베딩으로 바꿔 아이템 표현에 더합니다 | `item_cat_rate` |

선호 쌍의 잡음은 손실이 큰 쌍을 일부 버리는 방식으로 줄입니다(`prune_loss_drop_rate`). 특징 마스킹 복원은 코드 기본값이 꺼짐(`mask=False`)이라 쓰지 않았습니다.

"LLMRec w/o u-i aug"는 `aug_sample_rate=0`으로 선호 쌍만 뺀 버전입니다. 프로필과 속성은 그대로 쓰므로 LightGCN과는 다른 모델입니다.

## 실험 설정

**데이터셋**

| 데이터셋 | 내용 | train 상호작용 |
| --- | --- | --- |
| `ml1m` | MovieLens-1M, 사용자 6,040명 | 799,721개 (사용자당 평균 132개) |
| `video_games` | Amazon Video Games, 사용자 94,762명 | 625,062개 (사용자당 평균 6.6개) |
| `ml1m_sparse` | `ml1m`에서 사용자당 train 기록을 5개만 무작위로 남긴 데이터(seed 0). val/test는 `ml1m`과 같습니다 | 30,200개 (사용자당 5개) |

`ml1m_sparse`는 논문의 MovieLens(사용자당 약 4.6개)와 밀도를 맞추려고 만들었습니다.

**LLM**: vLLM으로 돌린 Qwen3.6-35B-A3B-FP8을 썼습니다. 논문은 GPT-3.5입니다. 텍스트 임베딩은 OpenAI ada-002 대신 로컬 sentence-transformers 모델을 썼습니다.

**이미지 특징**: ML-1M에는 포스터 이미지가 없어서 `image_feat.npy`를 `text_feat.npy`의 복사본으로 두었습니다.

**지표**: K=20이고, 추천 목록에서 train과 val 아이템은 제외했습니다. tail은 train 인기 상위 20% 밖의 아이템입니다.

**시드**: LLMRec의 시드 1, 2, 3은 모델 학습에만 적용했습니다. LLM 증강, LLM에게 보여 준 LightGCN 후보, sparse 샘플링은 고정했습니다. 비교용 LightGCN (ours)은 시드마다 따로 학습했습니다.

**최종 설정** (val 기준으로 골랐습니다)

| 데이터셋 | 모델 | lr | `user_cat_rate` | 기타 |
| --- | --- | --- | --- | --- |
| ml1m | LLMRec | 5e-4 | 1.0 | patience 10 |
| ml1m | w/o u-i aug | 5e-4 | 0.5 | patience 10 |
| ml1m_sparse | LLMRec | 5e-4 | 0.5 | patience 20 |
| ml1m_sparse | w/o u-i aug | 1e-4 | 0.5 | patience 20 |
| video_games | LLMRec | 5e-4 | 0.5 | patience 10, `--weight_size [64,64,64]` |
| video_games | w/o u-i aug | 5e-4 | 0 | patience 10, `--weight_size [64,64,64]` |

## 원본 코드에서 고친 것

| 문제 | 원본 코드 | 수정 |
| --- | --- | --- |
| 모델 선택 | test 점수가 가장 높은 시점을 골랐습니다 | val 점수로 고릅니다 |
| NDCG | ideal DCG를 맞힌 아이템만으로 계산해 점수가 부풀려졌습니다 | 정답 min(개수, K)개를 기준으로 계산합니다(`eval_topk.py`) |
| test 마스킹 | train 아이템만 제외했습니다 | train과 val 아이템을 모두 제외합니다 |
| `--layers` | 값을 바꿔도 결과가 같습니다 | 층 수는 `--weight_size` 길이로 정합니다 |
| 병렬 실행 | 중간 임베딩 pickle 파일을 서로 덮어씁니다 | 메모리에만 둡니다 |
| LLM 재생성 | sampling seed가 고정돼 같은 답이 나옵니다 | `--gen_seed`를 추가했습니다. 기본값 0은 기존과 같습니다 |

## 결과

"LightGCN (ours)"는 LLMRec 후보를 만들 때 쓴 LightGCN입니다. 팀 LightGCN과 수치가 조금 다릅니다(ML-1M seed 1 Recall/NDCG: 팀 0.1085/0.0930, ours 0.1051/0.0856). LLMRec의 변화폭은 이 줄과 비교합니다.

### 시드 1, 2, 3 평균 ± 표준편차

| 데이터셋 | 모델 | Recall | NDCG | ARP | Gini | Coverage | TailRecall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ML-1M | LightGCN (ours) | 0.1050±0.0007 | 0.0858±0.0003 | 1000.0±14.5 | 0.7978±0.0072 | 0.6972±0.0118 | 0.0357±0.0020 |
| ML-1M | LLMRec | 0.1097±0.0011 | 0.0929±0.0005 | 1098.2±27.4 | 0.8555±0.0027 | 0.5293±0.0126 | 0.0233±0.0003 |
| ML-1M | LLMRec w/o u-i aug | 0.1087±0.0011 | 0.0907±0.0013 | 1031.7±19.1 | 0.8410±0.0007 | 0.5500±0.0093 | 0.0256±0.0011 |
| Video Games | LightGCN (ours) | 0.0853±0.0005 | 0.0380±0.0003 | 378.2±7.7 | 0.9398±0.0025 | 0.5191±0.0072 | 0.0113±0.0002 |
| Video Games | LLMRec | 0.0845±0.0005 | 0.0368±0.0003 | 310.3±17.4 | 0.9516±0.0050 | 0.2619±0.0236 | 0.0092±0.0006 |
| Video Games | LLMRec w/o u-i aug | 0.0864±0.0003 | 0.0385±0.0002 | 337.3±17.3 | 0.9578±0.0022 | 0.1862±0.0066 | 0.0069±0.0003 |
| ML-1M sparse | LightGCN (ours) | 0.0481±0.0006 | 0.0352±0.0001 | 123.1±3.7 | 0.9795±0.0034 | 0.4139±0.0204 | 0.0004±0.0000 |
| ML-1M sparse | LLMRec | 0.0504±0.0011 | 0.0358±0.0007 | 81.1±5.5 | 0.9519±0.0086 | 0.2726±0.0295 | 0.0006±0.0002 |
| ML-1M sparse | LLMRec w/o u-i aug | 0.0484±0.0013 | 0.0349±0.0004 | 86.8±2.8 | 0.9517±0.0041 | 0.3157±0.0144 | 0.0007±0.0000 |

ML-1M sparse 줄은 첫 번째 LLM 생성(g0)의 값입니다. 생성 3회 결과는 아래에 있습니다.

### Seed 1 (팀 표 형식)

| 데이터셋 | 모델 | Recall | NDCG | ARP | Gini | Coverage | TailRecall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ML-1M | LightGCN (ours) | 0.1051 | 0.0856 | 987.7 | 0.7926 | 0.7070 | 0.0363 |
| ML-1M | LLMRec | 0.1093 | 0.0932 | 1133.8 | 0.8588 | 0.5471 | 0.0235 |
| ML-1M | LLMRec w/o u-i aug | 0.1071 | 0.0889 | 1009.1 | 0.8402 | 0.5571 | 0.0266 |
| Video Games | LightGCN (ours) | 0.0850 | 0.0380 | 367.6 | 0.9364 | 0.5283 | 0.0111 |
| Video Games | LLMRec | 0.0843 | 0.0369 | 287.9 | 0.9446 | 0.2932 | 0.0100 |
| Video Games | LLMRec w/o u-i aug | 0.0862 | 0.0382 | 315.1 | 0.9557 | 0.1908 | 0.0073 |
| ML-1M sparse | LightGCN (ours) | 0.0473 | 0.0354 | 127.0 | 0.9831 | 0.3870 | 0.0004 |
| ML-1M sparse | LLMRec | 0.0516 | 0.0363 | 75.8 | 0.9432 | 0.3039 | 0.0008 |
| ML-1M sparse | LLMRec w/o u-i aug | 0.0471 | 0.0347 | 83.8 | 0.9481 | 0.3358 | 0.0007 |

### LLM 생성 반복 (ML-1M sparse)

선호 쌍과 사용자 프로필을 `--gen_seed`로 2번 더 생성했습니다(g1, g2). 아이템 속성과 LightGCN 후보는 고정했고, 생성마다 시드 3개로 학습했습니다. 논문처럼 가장 좋은 생성을 고르지 않고 평균을 냈습니다.

| LLM 생성 | LLMRec Recall / NDCG | w/o u-i aug Recall / NDCG |
| --- | --- | --- |
| g0 | 0.0504 / 0.0358 | 0.0484 / 0.0349 |
| g1 | 0.0493 / 0.0355 | 0.0503 / 0.0360 |
| g2 | 0.0492 / 0.0355 | 0.0505 / 0.0360 |
| 3회 평균 | 0.0496 / 0.0356 | 0.0497 / 0.0356 |

- 같은 조건의 LightGCN (ours)은 0.0481 / 0.0352입니다. 약 +3%의 이득은 유지되지만, 선호 쌍을 빼도 같으므로 이득의 출처는 프로필과 속성으로 보입니다. 다만 프로필과 속성을 따로 끈 실험은 아직 하지 않았습니다.
- 첫 생성에서 보인 선호 쌍 효과(+4%)는 다시 나오지 않았습니다.
- ML-1M과 Video Games는 생성 1회만 했습니다. 두 곳의 선호 쌍 차이도 이 흔들림 안에 있을 수 있습니다.

### 비주류 취향 사용자별 Recall@20

니치 점수는 사용자의 train 기록 중 tail 아이템의 비율입니다. 모델은 전체 사용자로 한 번만 학습했고, 그룹은 평가할 때만 나눕니다. 값은 LightGCN (ours) 대비 변화율이고, LLMRec / w/o u-i aug 순서입니다.

| 니치 점수 | ML-1M | Video Games | ML-1M sparse (생성 3회 평균) |
| --- | --- | --- | --- |
| 0–20% (주류) | +7.0% / +4.8% | −3.8% / −1.7% | +2.8% / +2.9% |
| 20–40% | +3.7% / +4.0% | +0.7% / +3.7% | −0.8% / −0.8% |
| 40–60% | +2.5% / −0.3% | +5.7% / +6.0% | +4.8% / +6.6% |
| 60–100% (비주류) | +1.9% / +4.1% | +0.8% / +3.4% | +15.1% / +13.7% |

그룹별 사용자 수(0–20 / 20–40 / 40–60 / 60–100%)는 다음과 같습니다.

- ML-1M: 1608 / 3124 / 1173 / 135
- Video Games: 38642 / 28908 / 11290 / 15922
- ML-1M sparse: 1514 / 2084 / 1483 / 959

해석할 때 두 가지를 조심해야 합니다. ML-1M의 60–100% 그룹은 135명뿐입니다. ML-1M sparse는 사용자당 기록이 5개라 니치 점수가 0, 20, 40, 60, 80, 100% 여섯 값만 나옵니다.

### LLM 선택 품질

LLM이 고른 아이템이 실제로 val 또는 test에 나온 비율입니다. 생성 1회 기준입니다.

| 데이터셋 | "좋아할 것" | "싫어할 것" | LightGCN 1등 후보 | 후보 평균 |
| --- | --- | --- | --- | --- |
| ML-1M | 14.6% | 9.6% | 14.2% | 11.8% |
| Video Games | 2.3% | 0.9% | 2.7% | 1.4% |
| ML-1M sparse | 3.7% | 4.7% | 4.5% | 4.3% |

ML-1M에서는 LLM이 LightGCN 1등 후보만큼 고르지만, 그래도 선호 쌍의 효과는 작습니다. ML-1M sparse에서는 "싫어할 것"이 "좋아할 것"보다 더 많이 맞아서 거의 무작위 수준입니다.

## 논문과 다른 점

| 항목 | 논문 | 이 실험 |
| --- | --- | --- |
| MovieLens 데이터 | ML-10M 부분집합, 사용자당 약 4.6개, 비공개 | ML-1M 전체와 사용자당 5개로 줄인 `ml1m_sparse` |
| 모델 선택 | 공개 코드 기준 test 점수 | val 점수 |
| NDCG | 공개 코드 기준 맞힌 아이템만으로 ideal DCG 계산 | 표준 방식 |
| 증강 | 5회 생성 후 선택 | 1회 생성 (`ml1m_sparse`만 3회 평균) |
| LLM / 임베딩 | GPT-3.5 / OpenAI ada-002 | Qwen3.6-35B-A3B-FP8 / sentence-transformers |

Netflix 데이터로 논문 조건을 재현하는 실험은 아직 하지 않았습니다. 선호 쌍을 무작위 선택이나 LightGCN 1등으로 바꾼 대조 실험도 아직 없어서, Qwen이 결과에 준 영향은 확정할 수 없습니다.

## 파일

| 파일 | 용도 |
| --- | --- |
| `main.py`, `utility/parser.py` | LLMRec 학습, top-50 저장, `--run_name` |
| `eval_topk.py` | Recall, NDCG, ARP, Gini, Coverage, TailRecall 계산 |
| `summarize_seeds.py` | 시드 평균과 표준편차 표 |
| `niche_users.py` | 니치 점수 그룹별 성능 |
| `diagnose.py` | LLM 선택 품질, 사용자 기록 수별 성능 |
| `data_preprocess/prepare_ml1m.py`, `prepare_amazon.py` | 팀 분할을 LLMRec 형식으로 변환 |
| `data_preprocess/make_sparse.py` | `ml1m_sparse` 생성 |
| `data_preprocess/build_candidates.py` | LightGCN 학습과 후보 생성 |
| `data_preprocess/llm_augment.py` | Qwen으로 증강 생성(`--gen_seed`) |
| `data_preprocess/embed_augmented.py` | LLM 글을 임베딩으로 변환 |
| `runs.sbatch`, `sweep.sbatch`, `lgcn_seeds.sbatch` | Slurm 실행 스크립트 |

데이터(`data/`)와 추천 목록(`results/*.npz`)은 용량이 커서 저장소에 올리지 않습니다.

---

# 원본 README

# LLMRec: Large Language Models with Graph Augmentation for Recommendation

<img src='image/LLMRec.png' />

PyTorch implementation for WSDM 2024 paper [LLMRec: Large Language Models with Graph Augmentation for Recommendation](https://arxiv.org/pdf/2311.00423.pdf).



[Wei Wei](#), [Xubin Ren](https://rxubin.com/), [Jiabin Tang](https://tjb-tech.github.io/), [Qingyong Wang](#), [Lixin Su](#), [Suqi Cheng](#), [Junfeng Wang](#), [Dawei Yin](https://www.yindawei.com/) and [Chao Huang](https://sites.google.com/view/chaoh/home)*.
(*Correspondence)

**[Data Intelligence Lab](https://sites.google.com/view/chaoh/home)@[University of Hong Kong](https://www.hku.hk/)**, Baidu Inc.

<a href='https://llmrec.github.io/'><img src='https://img.shields.io/badge/Project-Page-Green'></a>
<a href='https://llmrec.github.io/'><img src='https://img.shields.io/badge/Demo-Page-purple'></a>
<a href='https://arxiv.org/pdf/2311.00423.pdf'><img src='https://img.shields.io/badge/Paper-PDF-orange'></a> 
[![YouTube](https://badges.aleen42.com/src/youtube.svg)](https://www.youtube.com/channel/UC1wKlPPlP9zKGYk62yR0K_g)


This repository hosts the code, original data and augmented data of **LLMRec**.

-----------

<p align="center">
<img src="./image/llmrec_framework.png" alt="LLMRec" />
</p>

LLMRec is a novel framework that enhances recommenders by applying three simple yet effective LLM-based graph augmentation strategies to recommendation system. LLMRec is to make the most of the content within online platforms (e.g., Netflix, MovieLens) to augment interaction graph by i) reinforcing u-i interactive edges, ii) enhancing item node attributes, and iii) conducting user node profiling, intuitively from the natural language perspective.

-----------

## 🎉 News 📢📢  

- [x] [2024.3.20] 🚀🚀 📢📢📢📢🌹🔥🔥🚀🚀 Because baselines `LATTICE` and `MMSSL` require some minor modifications, we provide code that can be easily run by simply modifying the dataset path.

- [x] [2023.11.3] 🚀🚀 Release the script for constructing the prompt.

- [x] [2023.11.1] 🔥🔥 Release the multi-modal datasets (Netflix, MovieLens), including textual data and visual data.

- [x] [2023.11.1] 🚀🚀 Release LLM-augmented textual data(by gpt-3.5-turbo-0613), and LLM-augmented embedding(by text-embedding-ada-002).

- [x] [2023.10.28] 🔥🔥 The full paper of our LLMRec is available at [LLMRec: Large Language Models with Graph Augmentation for Recommendation](https://arxiv.org/pdf/2311.00423.pdf).

- [x] [2023.10.28] 🚀🚀 Release the code of LLMRec.


## 👉 TODO 

- [ ] Provide different larger version of the datasets.
- [ ] ...


-----------

<h2> Dependencies </h2>

```
pip install -r requirements.txt
```


<h2>Usage </h2>

<h4>Stage 1: LLM-based Data Augmentation</h4>

```
cd LLMRec/LLM_augmentation/
python ./gpt_ui_aug.py
python ./gpt_user_profiling.py
python ./gpt_i_attribute_generate_aug.py
```




<h4>Stage 2: Recommender training with LLM-augmented Data</h4>

```
cd LLMRec/
python ./main.py --dataset {DATASET}
```
Supported datasets:  `netflix`, `movielens`

Specific code execution example on 'netflix':
```
# LLMRec
python ./main.py

# w/o-u-i
python ./main.py --aug_sample_rate=0.0

# w/o-u
python ./main.py --user_cat_rate=0

# w/o-u&i
python ./main.py --user_cat_rate=0  --item_cat_rate=0

# w/o-prune
python ./main.py --prune_loss_drop_rate=0
```





-----------


<h2> Datasets </h2>

  ```
  ├─ LLMRec/ 
      ├── data/
        ├── netflix/
        ...
  ```

<h3> Multi-modal Datasets </h3>
🌹🌹 Please cite our paper if you use the 'netflix' dataset~ ❤️  

We collected a multi-modal dataset using the original [Netflix Prize Data](https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data) released on the [Kaggle](https://www.kaggle.com/) website. The data format is directly compatible with state-of-the-art multi-modal recommendation models like [LLMRec](https://github.com/HKUDS/LLMRec), [MMSSL](https://github.com/HKUDS/MMSSL), [LATTICE](https://github.com/CRIPAC-DIG/LATTICE), [MICRO](https://github.com/CRIPAC-DIG/MICRO), and others, without requiring any additional data preprocessing.

 `Textual Modality:` We have released the item information curated from the original dataset in the "item_attribute.csv" file. Additionally, we have incorporated textual information enhanced by LLM into the "augmented_item_attribute_agg.csv" file. (The following three images represent (1) information about Netflix as described on the Kaggle website, (2) textual information from the original Netflix Prize Data, and (3) textual information augmented by LLMs.)
<div style="display: flex; justify-content: center; align-items: flex-start;">
  <figure style="text-align: center; margin: 10px;">
   <img src="./image/textual_data1.png" alt="Image 1" style="width:270px;height:180px;">
<!--     <figcaption>Textual data in original 'Netflix Prize Data' on Kaggle.</figcaption> -->
  </figure>

  <figure style="text-align: center; margin: 10px;">
    <img src="./image/textual_data2.png" alt="Image 2" style="width:270px;height:180px;">
<!--     <figcaption>Textual data in original 'Netflix Prize Data'.</figcaption> -->
  </figure>

  <figure style="text-align: center; margin: 10px;">
    <img src="./image/textual_data3.png" alt="Image 2" style="width:270px;height:180px;">
<!--     <figcaption>LLM-augmented textual data.</figcaption> -->
  </figure>  
</div>
 
 `Visual Modality:` We have released the visual information obtained from web crawling in the "Netflix_Posters" folder. (The following image displays the poster acquired by web crawling using item information from the Netflix Prize Data.)
 <div style="display: flex; justify-content: center; align-items: flex-start;">
  <figure style="text-align: center; margin: 10px;">
   <img src="./image/visiual_data1.png" alt="Image 1" style="width:690px;height:590px;">
<!--     <figcaption>Textual data in original 'Netflix Prize Data' on Kaggle.</figcaption> -->
  </figure>
</div>
 

<h3> Original Multi-modal Datasets & Augmented Datasets </h3>
 <div style="display: flex; justify-content: center; align-items: flex-start;">
  <figure style="text-align: center; margin: 10px;">
   <img src="./image/datasets.png" alt="Image 1" style="width:480px;height:270px;">
<!--     <figcaption>Textual data in original 'Netflix Prize Data' on Kaggle.</figcaption> -->
  </figure>
</div>


<br>
<p>

<h3> Download the Netflix dataset. </h3>
🚀🚀
We provide the processed data (i.e., CF training data & basic user-item interactions, original multi-modal data including images and text of items, encoded visual/textual features and LLM-augmented text/embeddings).  🌹 We hope to contribute to our community and facilitate your research 🚀🚀 ~

- `netflix`: [Google Drive Netflix](https://drive.google.com/drive/folders/1BGKm3nO4xzhyi_mpKJWcfxgi3sQ2j_Ec?usp=drive_link).  [🌟(Image&Text)](https://drive.google.com/file/d/1euAnMYD1JBPflx0M86O2M9OsbBSfrzPK/view?usp=drive_link)



<h3> Encoding the Multi-modal Content. </h3>

We use [CLIP-ViT](https://huggingface.co/openai/clip-vit-base-patch32) and [Sentence-BERT](https://www.sbert.net/) separately as encoders for visual side information and textual side information.




-----------



<h2> Prompt & Completion Example </h2>
<h4> LLM-based Implicit Feedback Augmentation </h4>

> Prompt 
>> Recommend user with movies based on user history  that each movie with title, year, genre. History: [332] Heart and Souls (1993), Comedy|Fantasy [364] Men with Brooms(2002), Comedy|Drama|Romance Candidate: [121]The Vampire Lovers (1970), Horror [155] Billabong Odyssey (2003),Documentary [248]The Invisible Guest 2016, Crime, Drama, Mystery   Output index of user's favorite and dislike movie from candidate.Please just give the index in [].

> Completion
>> 248   121

<h4> LLM-based User Profile Augmentation </h4>

> Prompt 
>> Generate user profile based on the history of user, that each movie with title, year, genre. History: [332] Heart and Souls (1993), Comedy|Fantasy [364] Men with Brooms (2002), Comedy|Drama|Romance  Please output the following infomation of user, output format: {age: , gender: , liked genre: , disliked genre: , liked directors: , country: , language: }

> Completion
>> {age: 50, gender: female, liked genre: Comedy|Fantasy, Comedy|Drama|Romance, disliked genre: Thriller, Horror, liked directors: Ron Underwood, country: Canada, United States, language: English}


<h4> LLM-based Item Attributes Augmentation </h4>

> Prompt 
>> Provide the inquired information of the given movie. [332] Heart and Souls (1993), Comedy|Fantasy The inquired information is: director, country, language. And please output them in form of: director, country, language 

> Completion
>> Ron Underwood, USA, English



<h2> Augmented Data </h2>

<h4> Augmented Implicit Feedback (Edge) </h4>
For each user, 0 represents a positive sample, and 1 represents a negative sample.
  <figure style="text-align: center; margin: 10px;">
    <img src="./image/u_i.png" alt="Image 2" style="width:150px;height:310px;">
<!--     <figcaption>Textual data in original 'Netflix Prize Data'.</figcaption> -->
  </figure>


<h4> Augmented User Profile (User Node) </h4>
For each user, the dictionary stores augmented information such as 'age,' 'gender,' 'liked genre,' 'disliked genre,' 'liked directors,' 'country,' and 'language.'
  <figure style="text-align: center; margin: 10px;">
    <img src="./image/u.png" alt="Image 2" style="width:900px;height:700px;">
<!--     <figcaption>Textual data in original 'Netflix Prize Data'.</figcaption> -->
  </figure>


##### Augmented item attribute
For each item, the dictionary stores augmented information such as 'director,' 'country,' and 'language.'
  <figure style="text-align: center; margin: 10px;">
    <img src="./image/i.png" alt="Image 2" style="width:500px;height:660px;">
<!--     <figcaption>Textual data in original 'Netflix Prize Data'.</figcaption> -->
  </figure>




<h2> Candidate Preparing for LLM-based Implicit Feedback Augmentation</h2>

 step 1: select base model such as MMSSL or LATTICE
 
 step 2: obtain user embedding and item embedding
 
 step 3: generate candidate
```
      _, candidate_indices = torch.topk(torch.mm(G_ua_embeddings, G_ia_embeddings.T), k=10)  
      pickle.dump(candidate_indices.cpu(), open('./data/' + args.datasets +  '/candidate_indices','wb'))
```
Example of specific candidate data.
```
In [3]: candidate_indices
Out[3]: 
tensor([[ 9765,  2930,  6646,  ..., 11513, 12747, 13503],
        [ 3665,  8999,  2587,  ...,  1559,  2975,  3759],
        [ 2266,  8999,  1559,  ...,  8639,   465,  8287],
        ...,
        [11905, 10195,  8063,  ..., 12945, 12568, 10428],
        [ 9063,  6736,  6938,  ...,  5526, 12747, 11110],
        [ 9584,  4163,  4154,  ...,  2266,   543,  7610]])

In [4]: candidate_indices.shape
Out[4]: torch.Size([13187, 10])
```





-----------

<h1> Citing </h1>

If you find this work helpful to your research, please kindly consider citing our paper.


```
@article{wei2023llmrec,
  title={LLMRec: Large Language Models with Graph Augmentation for Recommendation},
  author={Wei, Wei and Ren, Xubin and Tang, Jiabin and Wang, Qinyong and Su, Lixin and Cheng, Suqi and Wang, Junfeng and Yin, Dawei and Huang, Chao},
  journal={arXiv preprint arXiv:2311.00423},
  year={2023}
}
```


## Acknowledgement

The structure of this code is largely based on [MMSSL](https://github.com/HKUDS/MMSSL), [LATTICE](https://github.com/CRIPAC-DIG/LATTICE), [MICRO](https://github.com/CRIPAC-DIG/MICRO). Thank them for their work.

