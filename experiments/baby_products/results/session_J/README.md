# Session J · Baby Products coserec(증강 전용) × SASRec 최종 결과

이 세션은 coserec SASRec 한 run을 맡았습니다. 아래 단계를 모두 성공했고 종료 코드는 0입니다. 실패 로그는 없습니다.

- 학습
- 최적 체크포인트(epoch 9) 복원
- 사용자 150,777명의 top-50 추천 생성(7,538,850행)
- K=10/20/50 평가

**CoSeRec은 증강(insert)만 적용했습니다(sub_frac 0).** 이 세션에서는 run 이름과 method 라벨이 `coserec_insert`입니다. 같은 고정 소스 `coserec.py`를 sub_frac 0으로 실행하는 래퍼 `coserec_insert.py`를 썼기 때문입니다. 편집된 train의 SHA-256(`b764aac9…`)이 세션 F의 `coserec-s1/train_edited.csv`와 같으므로 세션 F의 `coserec`과 **같은 조건**입니다. 18개 조건을 합칠 때는 `coserec_insert`를 `coserec`으로 취급합니다.

## 테스트 지표 @20

| 백본 | Recall | NDCG | ARP | APLT | Gini | Coverage | Tail recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| SASRec | 0.058908 | 0.026688 | 801.894744 | 0.037053 | 0.980610 | 0.352373 | 0.005632 |

반올림하지 않은 K=10/20/50 전체 지표는 [metrics.csv](metrics.csv)에 있습니다.

| 백본 | 학습한 epoch 수 | 최적 epoch (0부터 셈) | 최적 valid NDCG@20 | 전체 소요 시간 |
|---|---:|---:|---:|---|
| SASRec | 35 | 9 | 0.0267 | 약 8시간 21분 |

- 평가 완료 시각: 2026-11-15 11:27경(한국 시간)
- epoch 9 이후 검증 5번(epoch 14–34) 동안 개선이 없어 조기 종료됐습니다. 검증 NDCG@20은 epoch 4/9/14/19/24/29/34에서 0.0248/0.0267/0.0263/0.0262/0.0264/0.0263/0.0263입니다.
- 소요 시간은 최종 실행 기준이며 데이터 로딩, 학습, 검증, 추천 생성, 평가를 포함합니다.

## 데이터·학습 조건과 출처

- **데이터:** Amazon Reviews 2023 `Baby_Products` 공식 5-core leave-last-out 분할. 사용자 150,777명, 상품 36,013개, train 939,529 / valid 150,777 / test 150,777건. [data-sha256.json](data-sha256.json)의 train, valid, test, item_stats, meta 해시는 세션 F와 같습니다.
- **편집:** 예산 46,976건 전부 co-occurrence cosine 이웃(top 20) 삽입, 제거·치환 0건. train 986,505건. 사용자 가중치 history_length, 타임스탬프 adjacent. manifest에 `"operator": "insert"`, `"direction": "add"`, `"sub_frac": 0.0`이 기록돼 있습니다. 해시는 [edited-train-sha256.json](edited-train-sha256.json)에 있습니다.
- **학습 설정:** seed 1, 최대 300 epochs, eval_step=5, stopping_step=4, valid NDCG@20 기준 모델 선택, 전체 상품 대상 평가. SASRec 2층, hidden 64, max_item_list_length 50, loss CE, learning rate 0.001, train batch 2048. 나머지는 동결된 config 그대로입니다.
- **학습 코드:** `method/coserec` 커밋 `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`의 동결된 코드. 러너는 `claude/modest-hawking-dls2tc` 커밋 `0c5b756`(shard J를 `coserec_insert`로 지정)입니다.
- **환경:** CPU 4코어, 메모리 15GiB, GPU 없음(`--device cpu`). Python 3.12, PyTorch 2.15.0(PyPI 빌드, CUDA 미사용), RecBole 1.2.1, pandas 3.1.1, numpy 2.5.4.
- **메모리 할당기:** 작업 K의 안내에 따라 jemalloc(`LD_PRELOAD`, `MALLOC_CONF=oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1`)을 썼습니다. 할당기만 바뀌며 loss가 소수점까지 같아 결과에는 영향이 없습니다. page fault가 10초당 약 270만 회에서 0회로 줄었고 epoch당 시간은 약 20~22분에서 13.5~15분으로 줄었습니다.
- **함께 보관한 파일:** [manifests/](manifests/), [logs/](logs/), [training-status.json](training-status.json), [data-meta.json](data-meta.json), [package-manifest.json](package-manifest.json)

## 실행 기록

1. 처음에는 shard J가 sub_frac 0.5(insert+substitute)로 시작했으나 데이터 로딩 중에 중단하고 증강 전용으로 바꿨습니다. 그 run은 `training-status.json`에 `aborted`로 남아 있으며 학습한 epoch는 없습니다.
2. jemalloc 없이 epoch 2 초반까지 진행한 run을 jemalloc 설정으로 재시작했습니다.
3. epoch 20까지 진행한 시점에 컨테이너가 재시작돼 프로세스가 사라졌습니다. 그 로그는 [logs/coserec_insert-5pct-SASRec-s1.attempt1-container-restart.log](logs/coserec_insert-5pct-SASRec-s1.attempt1-container-restart.log)에 보존했습니다.
4. 같은 seed로 처음부터 다시 실행해 완료했습니다. epoch 0–20의 train loss와 검증 값이 이전 시도와 소수점까지 같았습니다. 학습 로그는 마지막 `=== restart` 표시 이후가 최종 실행입니다.
5. pandas 3의 `ChainedAssignmentError` 경고는 결측값이 없는 열의 `fillna` 호출에서 나온 것으로, RecBole 입력 파일에 빈 값이 0개라 결과에 영향이 없습니다.

## 가중치 보관

최적 체크포인트는 28,948,631 bytes이며 바이너리는 Git에 넣지 않았습니다. [weights.json](weights.json)에 원본 파일명·크기·SHA-256을 기록했습니다. [WEIGHTS_HANDOFF.md](../../WEIGHTS_HANDOFF.md) 규칙에 따라 기법-모델 이름의 패키지 `coserec-sasrec.tar.gz`(71,097,356 bytes, SHA-256 `c55bea97d1051c934fcc0f6f158df80625151d7870a32708ac6797d871cea083`)를 만들었습니다. 패키지에는 `weights/coserec-sasrec.pth`, 같은 데이터·ID 매핑을 재현할 train/valid/test·item_stats·meta·train_edited, 실제 소스·config, 패키지 버전, manifest, 지표, 로그가 들어 있습니다. top-50 원본 CSV(약 323MB, SHA-256 `a4728bc5…`)는 제외했습니다.

**외부 보관: Google Drive 폴더 [`baby-products-checkpoints`](https://drive.google.com/drive/folders/1sXe_7q2f6BPIbqosmqJzetHnmtuHzxHL)에 올렸습니다.** Drive 연결의 업로드 크기 제한(호출당 약 3MB) 때문에 패키지를 3,000,000바이트 조각 24개(`coserec-sasrec.tar.gz.part00`–`part23`)로 나눠 올렸습니다. 같은 폴더에 조각 체크섬 `coserec-sasrec.parts-sha256.txt`, 패키지 체크섬 `coserec-sasrec.tar.gz.sha256`, 복원 안내 `coserec-sasrec.RESTORE.txt`가 있습니다.

- 업로드 전에 로컬에서 조각을 다시 합쳐 패키지 SHA-256과 내부 가중치 SHA-256이 일치함을 확인했습니다.
- Drive에 올라간 24개 조각의 크기 합계가 71,097,356 bytes로 원본과 같습니다.
- Drive에서 다시 내려받아 체크섬을 확인하는 단계는 아직 하지 않았습니다.
- 폴더는 소유자만 볼 수 있는 비공개 상태입니다. 다른 사람이 받으려면 공유 설정이 필요합니다.

복원은 폴더의 파일을 모두 한 디렉터리에 받은 뒤 다음을 실행합니다.

```bash
sha256sum -c coserec-sasrec.parts-sha256.txt
cat coserec-sasrec.tar.gz.part[0-9][0-9] > coserec-sasrec.tar.gz
sha256sum -c coserec-sasrec.tar.gz.sha256
tar -xzf coserec-sasrec.tar.gz
```
