# 작업 L · Baby Products baseline SASRec 최종 결과

담당 run은 baseline SASRec(seed 1) 하나입니다. 이 run의 학습, 최적 체크포인트 복원, 사용자 150,777명의 top-50 추천 생성, K=10/20/50 평가를 모두 마쳤습니다(exit 0). 실패 로그는 없습니다. BPR과 LightGCN은 세션 A 담당이라 이 세션에서는 학습하지 않았습니다.

## 테스트 지표 @20

| 백본 | Recall | NDCG | ARP | APLT | Gini | Coverage | Tail recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| SASRec | 0.059585 | 0.026157 | 825.109224 | 0.035207 | 0.984420 | 0.292367 | 0.005342 |

K=10/20/50 전체 지표는 반올림하지 않은 값으로 [metrics.csv](metrics.csv)에 있습니다. 위 표는 테스트 성능이고, 아래 표는 검증 성능이므로 서로 다른 값입니다.

| 백본 | 학습한 epoch 수 | 최적 epoch (0부터 셈) | 최적 valid NDCG@20 | 전체 소요 |
|---|---:|---:|---:|---|
| SASRec | 35 | 9 | 0.0272 | 약 8시간 26분 (재시작 이후) |

- 검증 기록(valid NDCG@20)은 epoch 4 0.0241 → **9 0.0272** → 14 0.0268 → 19 0.0267 → 24 0.0269 → 29 0.0269 → 34 0.0265입니다. 5회 연속(`stopping_step+1`) 개선이 없어 epoch 34에서 조기 종료됐고, epoch 9 체크포인트를 복원했습니다.
- 평가 완료 시각은 2026-11-14 20:59 UTC(한국 시간 2026-11-15 05:59경)입니다.
- jemalloc 적용 후 epoch당 약 770~935초, 검증 1회당 약 25~29초가 걸렸습니다. 학습 프로세스는 CPU를 약 2.9코어분 썼고, RSS는 약 6.3GiB였습니다.

## 실행 경위 · 할당기 교체 후 재시작

1. 2026-11-14 11:42 UTC에 `youngmin` `51da0c0`에서 `--shard L --device cpu`로 시작했습니다. 이때 epoch당 1,235~1,261초가 걸렸습니다.
2. glibc malloc이 epoch마다 대량의 page fault를 일으켰습니다. 15초 동안 minflt가 약 413만 회였고, sys 시간이 12초였습니다.
3. epoch 2를 진행하던 12:32 UTC에 큐를 중단했습니다. 작업 K가 공유한 설정으로 같은 명령을 처음부터 다시 실행했습니다.
   ```bash
   export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2
   export MALLOC_CONF="oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1"
   ```
4. 재시작 뒤에는 10초당 minflt 0, sys 0초로 떨어졌고, epoch 0이 809초 만에 끝나 약 34% 빨라졌습니다.
5. 학습 명령과 설정은 그대로 두고 할당기만 바꿨습니다. 재시작 전후 epoch 0·1의 train loss(3618.5128, 3467.1624)가 소수점 넷째 자리까지 같았습니다.
6. [training-status.json](training-status.json)의 `started`는 재시작 시각입니다. 이 경위는 같은 파일의 `note`에 남겼습니다. [logs/baseline-0-SASRec-s1.log](logs/baseline-0-SASRec-s1.log)에는 중단된 첫 실행(epoch 0·1)과 재시작 이후 기록이 이어져 있습니다.

## 데이터·학습 조건과 출처

- **데이터**
  - Amazon Reviews 2023 `Baby_Products`의 공식 5-core leave-last-out 분할입니다.
  - 사용자 150,777명, 상품 36,013개, train 939,529건 / valid 150,777건 / test 150,777건입니다.
  - [data-sha256.json](data-sha256.json)의 train, valid, test, item_stats 해시는 세션 A와 같습니다.
  - `meta.json`은 원본 파일의 절대 경로만 달라 세션 A와 해시가 다르고, 세션 D와는 같습니다.
- **baseline**
  - 편집 0건입니다(train 939,529건 그대로).
  - 출력의 budget=5%(46,976건)는 전체 실험에 공통으로 붙는 예산 표기일 뿐입니다.
  - 편집 소스 출처는 [manifests/baseline-s1.provenance.json](manifests/baseline-s1.provenance.json)에 있습니다.
- **학습 설정**
  - seed 1, 최대 300 epochs, eval_step=5, stopping_step=4입니다.
  - 모델은 valid NDCG@20 기준으로 선택했고, 평가는 전체 상품을 후보로 했습니다.
  - `config/sasrec.yaml`을 그대로 썼습니다: hidden 64, 2층, 2헤드, MAX_ITEM_LIST_LENGTH 50, CE 손실, batch 2048, lr 0.001.
  - 인기도와 head/tail 구분은 편집 전 train으로 고정했습니다.
- **환경**
  - CPU 4코어(Intel Xeon @ 2.10GHz, 클라우드 컨테이너), 메모리 15GiB, GPU 없음(`--device cpu`)입니다.
  - Python 3.12.3, PyTorch 2.15.0(PyPI 빌드, CUDA 미사용), RecBole 1.2.1, pandas 3.1.1, numpy 2.5.4를 썼습니다.
  - `download.pytorch.org`가 차단돼 PyPI의 torch를 설치했습니다.
  - pandas 3의 `ChainedAssignmentError` 경고가 RecBole 데이터 로딩 중에 나오지만 결과에는 영향이 없습니다. 시퀀스 필드에 NaN이 있었다면 바로 다음 `split` 호출에서 실패했을 것입니다.
- **학습 코드**: `method/coserec` 커밋 `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`의 동결된 코드입니다.
- **함께 보관한 파일**: [manifests/](manifests/), [logs/](logs/), [training-status.json](training-status.json), [data-meta.json](data-meta.json), [edited-train-sha256.json](edited-train-sha256.json)

## 가중치·top-50 보관

[WEIGHTS_HANDOFF.md](../../WEIGHTS_HANDOFF.md)의 기법-모델 규칙에 따라 외부 보관용 패키지 `baseline-sasrec.tar.gz`(69,591,710바이트)를 만들었습니다. 크기, SHA-256, 업로드 상태는 [archive.json](archive.json)에 있습니다.

- **가중치**: `weights/baseline-sasrec.pth` 하나입니다. 원본 `SASRec-Nov-14-2026_12-33-53.pth`를 이름만 바꿔 넣었습니다(SHA-256 `5fb93ea6…`).
- **재현 자료**: train, valid, test, item_stats, meta, train_edited를 넣었습니다. 실제 학습에 쓴 코드와 config(`method/coserec` `9cf11dd`), 패키지 버전, 지표, 상태, 로그, manifest도 들어 있습니다.
- **MANIFEST.json**: 패키지 안의 모든 파일 크기·SHA-256과 학습 조건을 적었습니다.
- **제외한 파일**: top-50 원본 CSV(약 308MiB)는 패키지에서 뺐습니다. run 디렉터리에만 있으며, 크기와 해시는 [weights.json](weights.json)에 있습니다.

`.pth`는 RecBole 전체 체크포인트입니다. 설정, state_dict, optimizer 상태가 함께 들어 있습니다. 같은 데이터·ID 매핑·코드와 함께 써야 하며, 신뢰할 수 있는 출처의 파일만 로드해야 합니다.

**외부 보관: Google Drive에 24개 조각으로 업로드했습니다.**

- **위치**: [baby-products-checkpoints 폴더](https://drive.google.com/drive/folders/1sXe_7q2f6BPIbqosmqJzetHnmtuHzxHL)
- **올린 파일**: `baseline-sasrec.tar.gz.part00`~`part23`, 패키지 체크섬 `baseline-sasrec.tar.gz.sha256`, 조각별 체크섬 `baseline-sasrec.tar.gz.parts.sha256`([사본](baseline-sasrec.tar.gz.parts.sha256))
- **나눈 이유**: Drive 연결 도구가 호출 한 번에 약 3.1MB까지만 보낼 수 있습니다. 그래서 `split -b 3000000`으로 나눴고, 마지막 조각만 591,710바이트입니다.
- **확인한 것**:
  - 모든 조각의 Drive `fileSize`가 로컬 조각 크기와 같습니다.
  - 24개 조각을 로컬에서 이어 붙인 결과의 SHA-256이 패키지 해시와 같습니다.
- **확인하지 못한 것**: Drive에서 다시 내려받아 해시를 비교하는 확인은 하지 않았습니다. 연결 도구로는 Drive의 내용 해시를 볼 수 없어서입니다. 처음 내려받을 때 아래 명령으로 꼭 확인하세요.

```bash
# Drive 폴더의 baseline-sasrec.tar.gz.* 파일을 모두 한 디렉터리에 내려받은 뒤
sha256sum -c baseline-sasrec.tar.gz.parts.sha256
cat baseline-sasrec.tar.gz.part?? > baseline-sasrec.tar.gz
sha256sum -c baseline-sasrec.tar.gz.sha256
tar -xzf baseline-sasrec.tar.gz
```

macOS에서는 `sha256sum -c` 대신 `shasum -a 256 -c`를 씁니다. 원본 패키지와 top-50 CSV는 이 클라우드 컨테이너에도 남아 있지만, 컨테이너가 회수되면 사라집니다.
