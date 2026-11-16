# Pure 세션 C · random_add 최종 학습·평가 2/2 완료

random_add × BPR, LightGCN, seed 1 두 run만 순차 실행했다. L 검증 후 ready=true로 발행된 lock(코드 `86fe0d8`)을 이 머신에서 다시 검증하고 시작했으며, 동일 코드·설정·데이터·편집 입력을 유지했다. 기존 Baby Products 실행기와 결과는 보존했다. 두 run 모두 학습, 최적 체크포인트 복원, 일반·무작위 노출 점수 생성, 평가를 끝냈고 종료 코드는 0이다.

| 모델 | 학습 epoch | 최적 epoch | 검증 GAUC | 일반 테스트 GAUC | 무작위 테스트 GAUC | 총 시간 |
|---|---:|---:|---:|---:|---:|---:|
| BPR | 65 | 40 | 0.582869 | 0.574008 | 0.613187 | 4.3분 |
| LightGCN | 190 | 165 | 0.584674 | 0.573580 | 0.602379 | 142.6분 |

## baseline과의 차이 (세션 A, 같은 seed 1, 참고용)

각 칸은 `baseline → random_add (차이)`이다.

| 모델 | 검증 GAUC | 일반 테스트 GAUC | 무작위 테스트 GAUC |
|---|---|---|---|
| BPR | 0.585676 → 0.582869 (-0.0028) | 0.575859 → 0.574008 (-0.0019) | 0.624636 → 0.613187 (-0.0114) |
| LightGCN | 0.585540 → 0.584674 (-0.0009) | 0.573562 → 0.573580 (+0.0000) | 0.620043 → 0.602379 (-0.0177) |

**seed 1 한 번의 결과이며 유의성을 주장하지 않는다.** 검증·일반 테스트 GAUC의 차이는 0.003 이하이고, 무작위 테스트 GAUC는 BPR -0.011, LightGCN -0.018로 더 크게 낮다. 한 seed로는 이 차이를 seed 노이즈와 구분할 수 없고, seed 2, 3 확장 결과가 나오면 그때 함께 본다. 일반·무작위 노출은 양성률·UI·아이템 분포가 달라서 두 평가 소스 숫자의 차이를 인과 효과로 읽지 않는다. 합성 양성의 분포는 꼬리 아이템 쪽으로 치우쳐 있으므로(아래 검토 참고) 전체 vocabulary 인기 집중도 지표의 변화를 선호 예측 개선으로 해석하지 않는다.

## random_add 편집 검토

- 편집 train: 기존 학습 양성 488,927건에 합성 양성 24,446건(5%)을 추가했다. 삭제 0. 합성 쌍은 train 양성 쌍과 train에서 is_click=0으로 관측된 쌍을 제외했고, 사용자는 고정 eligible 집합, 아이템은 고정 vocabulary(7,083개) 안이다.
- 학습 전에 A의 편집 train을 A의 코드 없이 원본 로그에서 직접 만든 기준으로 점검했다(예산 정확히 충족, 금지 쌍·중복·시간 범위 밖·미래 이벤트 복사 모두 0). 근거와 분포 요약은 [preflight/session_C](../../preflight/session_C/README.md)에 있다.
- 합성 양성은 사용자·아이템을 균등 추출했기 때문에 head 아이템 비중이 19.6%로, 실제 양성 이벤트(80.1%)보다 꼬리 쪽에 치우친다.
- 합성 timestamp는 사용자 train 양성 시간 범위 안이다. BPR·LightGCN은 timestamp와 tab을 쓰지 않는다.

## 실행 기록

1. 2026-11-16 04:07 UTC에 큐를 시작했다. BPR은 약 4.3분에 끝났다.
2. 이어서 시작한 LightGCN은 2 epoch 학습 뒤 클라우드 머신이 10:14 UTC에 재시작되어 중단됐다. 완료 결과가 없는 이 시도는 사용하지 않았다. 큐를 다시 실행하자 완료된 BPR은 건너뛰고 LightGCN을 처음부터 다시 학습했다(재시작 후 epoch 1 loss가 재시작 전과 소수 10자리까지 일치했다).
3. 재시작한 LightGCN은 10:16 UTC에 시작해 12:39 UTC에 완료됐다(약 2.4시간).
4. 환경: Intel Xeon vCPU 4개, 메모리 15GiB, GPU 없음, 스레드 4, jemalloc 미사용. Python 3.12, `torch 2.15.0+cpu`, RecBole 1.2.1([environment.json](environment.json), [환경 기록](../../preflight/session_C/environment.txt)). lock이 고정한 `torch==2.15.0+cpu`는 이 환경의 네트워크에서 `download.pytorch.org`와 `download-r2.pytorch.org`를 허용해야 설치할 수 있었다.

[전체 지표](metrics.csv) · [요약](summary.csv) · [완료 검증](completion-check.json) · [상태](status.json) · [가중치 보관](weights.json) · [L 검증](../../reviews/session_L.json) · [고정 lock](../../protocol-lock.json)

원본 가중치·점수·top50은 이 머신의 runtime에 보존했다. 모델별 체크포인트 패키지(각 약 7.8MB)는 로컬 보관이며 업로드 상태는 not_uploaded다. 이 머신은 회수될 수 있으므로 외부 보관 전에는 영구 보존으로 간주하지 않는다. Git에는 작은 지표·manifest·로그·환경·보관 SHA만 올렸다. 단일 seed 결과다. seed 2, 3은 잠금된 18개 밖의 별도 확장이며 `results/extension_C/`에 따로 기록한다.
