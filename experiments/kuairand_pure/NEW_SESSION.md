# KuaiRand-Pure · 각 세션에 복사할 지시문

이 문서는 새 Pure 실험용이다. Baby Products 기존 실행·결과는 보존한다. 먼저 [README](README.md)와 [공통 프로토콜](PROTOCOL.md)을 읽는다. 공통 실행기는 아직 구현 전이며 A가 준비한다. L 검증과 lock `ready=true` 이전에는 전체 학습을 시작하지 않는다. 아래 지시문은 현재 채팅에 복사하는 용도이며 문서를 올렸다고 세션이 자동 실행되는 것은 아니다.

## 세션 A

> `Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation`의 `youngmin`에서 `experiments/kuairand_pure/README.md`, `PROTOCOL.md`, `plan.json`을 읽고 **KuaiRand-Pure 세션 A**를 수행해. 담당은 **baseline × BPR·LightGCN**, seed 1, 총 **2회**야. 추가 책임은 다음과 같아: **공통 prepare/편집/학습/평가/큐 구현과 protocol-lock 발행. baseline 2회.** 독립 머신의 CPU·RAM·디스크·실행 중인 학습을 먼저 확인하고 기존 Baby 작업·파일을 덮어쓰지 마. A의 Pure 전용 실행기와 L 검증, protocol-lock의 ready=true 및 코드/분할/ID mapping/편집 train 해시를 확인한 뒤 담당만 실행해. 공통 구현 전에는 준비·검토만 진행하고 별도 프로토콜로 학습하지 마. is_click=0 노출을 양성으로 넣지 말고, 무작위 테스트 라벨·미래 이력으로 학습·증강·모델 선택을 하지 마. 최대 300 epochs, 5 epochs마다 검증, stopping_step=4와 공통 config를 유지해. 결과는 `experiments/kuairand_pure/results/session_A/`에 CSV·manifest·환경·상태·로그·가중치 보관 상태를 올리고 `youngmin` 최신 변경과 합쳐 푸시해. 학습 시작·추천 생성·평가 성공을 구분해서 보고해. 다른 shard는 실행하지 마.

## 세션 B

> `Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation`의 `youngmin`에서 `experiments/kuairand_pure/README.md`, `PROTOCOL.md`, `plan.json`을 읽고 **KuaiRand-Pure 세션 B**를 수행해. 담당은 **random_drop × BPR·LightGCN**, seed 1, 총 **2회**야. 추가 책임은 다음과 같아: **random_drop 2회. 마지막에 A–L 결과 18개 수집·중복/해시/평가 분모 점검.** 독립 머신의 CPU·RAM·디스크·실행 중인 학습을 먼저 확인하고 기존 Baby 작업·파일을 덮어쓰지 마. A의 Pure 전용 실행기와 L 검증, protocol-lock의 ready=true 및 코드/분할/ID mapping/편집 train 해시를 확인한 뒤 담당만 실행해. 공통 구현 전에는 준비·검토만 진행하고 별도 프로토콜로 학습하지 마. is_click=0 노출을 양성으로 넣지 말고, 무작위 테스트 라벨·미래 이력으로 학습·증강·모델 선택을 하지 마. 최대 300 epochs, 5 epochs마다 검증, stopping_step=4와 공통 config를 유지해. 결과는 `experiments/kuairand_pure/results/session_B/`에 CSV·manifest·환경·상태·로그·가중치 보관 상태를 올리고 `youngmin` 최신 변경과 합쳐 푸시해. 학습 시작·추천 생성·평가 성공을 구분해서 보고해. 다른 shard는 실행하지 마.

## 세션 C

> `Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation`의 `youngmin`에서 `experiments/kuairand_pure/README.md`, `PROTOCOL.md`, `plan.json`을 읽고 **KuaiRand-Pure 세션 C**를 수행해. 담당은 **random_add × BPR·LightGCN**, seed 1, 총 **2회**야. 추가 책임은 다음과 같아: **random_add 2회. 합성 양성의 학습 범위·예산·시간 범위 점검.** 독립 머신의 CPU·RAM·디스크·실행 중인 학습을 먼저 확인하고 기존 Baby 작업·파일을 덮어쓰지 마. A의 Pure 전용 실행기와 L 검증, protocol-lock의 ready=true 및 코드/분할/ID mapping/편집 train 해시를 확인한 뒤 담당만 실행해. 공통 구현 전에는 준비·검토만 진행하고 별도 프로토콜로 학습하지 마. is_click=0 노출을 양성으로 넣지 말고, 무작위 테스트 라벨·미래 이력으로 학습·증강·모델 선택을 하지 마. 최대 300 epochs, 5 epochs마다 검증, stopping_step=4와 공통 config를 유지해. 결과는 `experiments/kuairand_pure/results/session_C/`에 CSV·manifest·환경·상태·로그·가중치 보관 상태를 올리고 `youngmin` 최신 변경과 합쳐 푸시해. 학습 시작·추천 생성·평가 성공을 구분해서 보고해. 다른 shard는 실행하지 마.

## 세션 D

> `Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation`의 `youngmin`에서 `experiments/kuairand_pure/README.md`, `PROTOCOL.md`, `plan.json`을 읽고 **KuaiRand-Pure 세션 D**를 수행해. 담당은 **repeat_add × BPR·LightGCN**, seed 1, 총 **2회**야. 추가 책임은 다음과 같아: **repeat_add 2회. 기존 이벤트 복제와 실제 반복 시청을 구분해 기록.** 독립 머신의 CPU·RAM·디스크·실행 중인 학습을 먼저 확인하고 기존 Baby 작업·파일을 덮어쓰지 마. A의 Pure 전용 실행기와 L 검증, protocol-lock의 ready=true 및 코드/분할/ID mapping/편집 train 해시를 확인한 뒤 담당만 실행해. 공통 구현 전에는 준비·검토만 진행하고 별도 프로토콜로 학습하지 마. is_click=0 노출을 양성으로 넣지 말고, 무작위 테스트 라벨·미래 이력으로 학습·증강·모델 선택을 하지 마. 최대 300 epochs, 5 epochs마다 검증, stopping_step=4와 공통 config를 유지해. 결과는 `experiments/kuairand_pure/results/session_D/`에 CSV·manifest·환경·상태·로그·가중치 보관 상태를 올리고 `youngmin` 최신 변경과 합쳐 푸시해. 학습 시작·추천 생성·평가 성공을 구분해서 보고해. 다른 shard는 실행하지 마.

## 세션 E

> `Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation`의 `youngmin`에서 `experiments/kuairand_pure/README.md`, `PROTOCOL.md`, `plan.json`을 읽고 **KuaiRand-Pure 세션 E**를 수행해. 담당은 **uniform_prune × BPR·LightGCN**, seed 1, 총 **2회**야. 추가 책임은 다음과 같아: **uniform_prune 2회. random_drop과 같은 균등 삭제 분포임을 명시.** 독립 머신의 CPU·RAM·디스크·실행 중인 학습을 먼저 확인하고 기존 Baby 작업·파일을 덮어쓰지 마. A의 Pure 전용 실행기와 L 검증, protocol-lock의 ready=true 및 코드/분할/ID mapping/편집 train 해시를 확인한 뒤 담당만 실행해. 공통 구현 전에는 준비·검토만 진행하고 별도 프로토콜로 학습하지 마. is_click=0 노출을 양성으로 넣지 말고, 무작위 테스트 라벨·미래 이력으로 학습·증강·모델 선택을 하지 마. 최대 300 epochs, 5 epochs마다 검증, stopping_step=4와 공통 config를 유지해. 결과는 `experiments/kuairand_pure/results/session_E/`에 CSV·manifest·환경·상태·로그·가중치 보관 상태를 올리고 `youngmin` 최신 변경과 합쳐 푸시해. 학습 시작·추천 생성·평가 성공을 구분해서 보고해. 다른 shard는 실행하지 마.

## 세션 F

> `Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation`의 `youngmin`에서 `experiments/kuairand_pure/README.md`, `PROTOCOL.md`, `plan.json`을 읽고 **KuaiRand-Pure 세션 F**를 수행해. 담당은 **coserec × BPR·LightGCN**, seed 1, 총 **2회**야. 추가 책임은 다음과 같아: **CoSeRec insert-only 2회. sub_frac=0 및 실제 추가 예산 점검.** 독립 머신의 CPU·RAM·디스크·실행 중인 학습을 먼저 확인하고 기존 Baby 작업·파일을 덮어쓰지 마. A의 Pure 전용 실행기와 L 검증, protocol-lock의 ready=true 및 코드/분할/ID mapping/편집 train 해시를 확인한 뒤 담당만 실행해. 공통 구현 전에는 준비·검토만 진행하고 별도 프로토콜로 학습하지 마. is_click=0 노출을 양성으로 넣지 말고, 무작위 테스트 라벨·미래 이력으로 학습·증강·모델 선택을 하지 마. 최대 300 epochs, 5 epochs마다 검증, stopping_step=4와 공통 config를 유지해. 결과는 `experiments/kuairand_pure/results/session_F/`에 CSV·manifest·환경·상태·로그·가중치 보관 상태를 올리고 `youngmin` 최신 변경과 합쳐 푸시해. 학습 시작·추천 생성·평가 성공을 구분해서 보고해. 다른 shard는 실행하지 마.

## 세션 G

> `Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation`의 `youngmin`에서 `experiments/kuairand_pure/README.md`, `PROTOCOL.md`, `plan.json`을 읽고 **KuaiRand-Pure 세션 G**를 수행해. 담당은 **uniform_prune × SASRec**, seed 1, 총 **1회**야. 추가 책임은 다음과 같아: **uniform_prune SASRec 1회. pruning으로 빈 이력이 생겨도 평가 분모 유지 검증.** 독립 머신의 CPU·RAM·디스크·실행 중인 학습을 먼저 확인하고 기존 Baby 작업·파일을 덮어쓰지 마. A의 Pure 전용 실행기와 L 검증, protocol-lock의 ready=true 및 코드/분할/ID mapping/편집 train 해시를 확인한 뒤 담당만 실행해. 공통 구현 전에는 준비·검토만 진행하고 별도 프로토콜로 학습하지 마. is_click=0 노출을 양성으로 넣지 말고, 무작위 테스트 라벨·미래 이력으로 학습·증강·모델 선택을 하지 마. 최대 300 epochs, 5 epochs마다 검증, stopping_step=4와 공통 config를 유지해. 결과는 `experiments/kuairand_pure/results/session_G/`에 CSV·manifest·환경·상태·로그·가중치 보관 상태를 올리고 `youngmin` 최신 변경과 합쳐 푸시해. 학습 시작·추천 생성·평가 성공을 구분해서 보고해. 다른 shard는 실행하지 마.

## 세션 H

> `Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation`의 `youngmin`에서 `experiments/kuairand_pure/README.md`, `PROTOCOL.md`, `plan.json`을 읽고 **KuaiRand-Pure 세션 H**를 수행해. 담당은 **repeat_add × SASRec**, seed 1, 총 **1회**야. 추가 책임은 다음과 같아: **repeat_add SASRec 1회. 연속 복제의 쉬운 다음 아이템 예측 효과를 별도 명시.** 독립 머신의 CPU·RAM·디스크·실행 중인 학습을 먼저 확인하고 기존 Baby 작업·파일을 덮어쓰지 마. A의 Pure 전용 실행기와 L 검증, protocol-lock의 ready=true 및 코드/분할/ID mapping/편집 train 해시를 확인한 뒤 담당만 실행해. 공통 구현 전에는 준비·검토만 진행하고 별도 프로토콜로 학습하지 마. is_click=0 노출을 양성으로 넣지 말고, 무작위 테스트 라벨·미래 이력으로 학습·증강·모델 선택을 하지 마. 최대 300 epochs, 5 epochs마다 검증, stopping_step=4와 공통 config를 유지해. 결과는 `experiments/kuairand_pure/results/session_H/`에 CSV·manifest·환경·상태·로그·가중치 보관 상태를 올리고 `youngmin` 최신 변경과 합쳐 푸시해. 학습 시작·추천 생성·평가 성공을 구분해서 보고해. 다른 shard는 실행하지 마.

## 세션 I

> `Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation`의 `youngmin`에서 `experiments/kuairand_pure/README.md`, `PROTOCOL.md`, `plan.json`을 읽고 **KuaiRand-Pure 세션 I**를 수행해. 담당은 **random_add × SASRec**, seed 1, 총 **1회**야. 추가 책임은 다음과 같아: **random_add SASRec 1회. 합성 타임스탬프와 label 입력 누출 점검.** 독립 머신의 CPU·RAM·디스크·실행 중인 학습을 먼저 확인하고 기존 Baby 작업·파일을 덮어쓰지 마. A의 Pure 전용 실행기와 L 검증, protocol-lock의 ready=true 및 코드/분할/ID mapping/편집 train 해시를 확인한 뒤 담당만 실행해. 공통 구현 전에는 준비·검토만 진행하고 별도 프로토콜로 학습하지 마. is_click=0 노출을 양성으로 넣지 말고, 무작위 테스트 라벨·미래 이력으로 학습·증강·모델 선택을 하지 마. 최대 300 epochs, 5 epochs마다 검증, stopping_step=4와 공통 config를 유지해. 결과는 `experiments/kuairand_pure/results/session_I/`에 CSV·manifest·환경·상태·로그·가중치 보관 상태를 올리고 `youngmin` 최신 변경과 합쳐 푸시해. 학습 시작·추천 생성·평가 성공을 구분해서 보고해. 다른 shard는 실행하지 마.

## 세션 J

> `Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation`의 `youngmin`에서 `experiments/kuairand_pure/README.md`, `PROTOCOL.md`, `plan.json`을 읽고 **KuaiRand-Pure 세션 J**를 수행해. 담당은 **coserec × SASRec**, seed 1, 총 **1회**야. 추가 책임은 다음과 같아: **CoSeRec insert-only SASRec 1회. F와 편집 train 해시 일치 확인.** 독립 머신의 CPU·RAM·디스크·실행 중인 학습을 먼저 확인하고 기존 Baby 작업·파일을 덮어쓰지 마. A의 Pure 전용 실행기와 L 검증, protocol-lock의 ready=true 및 코드/분할/ID mapping/편집 train 해시를 확인한 뒤 담당만 실행해. 공통 구현 전에는 준비·검토만 진행하고 별도 프로토콜로 학습하지 마. is_click=0 노출을 양성으로 넣지 말고, 무작위 테스트 라벨·미래 이력으로 학습·증강·모델 선택을 하지 마. 최대 300 epochs, 5 epochs마다 검증, stopping_step=4와 공통 config를 유지해. 결과는 `experiments/kuairand_pure/results/session_J/`에 CSV·manifest·환경·상태·로그·가중치 보관 상태를 올리고 `youngmin` 최신 변경과 합쳐 푸시해. 학습 시작·추천 생성·평가 성공을 구분해서 보고해. 다른 shard는 실행하지 마.

## 세션 K

> `Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation`의 `youngmin`에서 `experiments/kuairand_pure/README.md`, `PROTOCOL.md`, `plan.json`을 읽고 **KuaiRand-Pure 세션 K**를 수행해. 담당은 **random_drop × SASRec**, seed 1, 총 **1회**야. 추가 책임은 다음과 같아: **random_drop SASRec 1회. B와 편집 train 해시 일치 확인.** 독립 머신의 CPU·RAM·디스크·실행 중인 학습을 먼저 확인하고 기존 Baby 작업·파일을 덮어쓰지 마. A의 Pure 전용 실행기와 L 검증, protocol-lock의 ready=true 및 코드/분할/ID mapping/편집 train 해시를 확인한 뒤 담당만 실행해. 공통 구현 전에는 준비·검토만 진행하고 별도 프로토콜로 학습하지 마. is_click=0 노출을 양성으로 넣지 말고, 무작위 테스트 라벨·미래 이력으로 학습·증강·모델 선택을 하지 마. 최대 300 epochs, 5 epochs마다 검증, stopping_step=4와 공통 config를 유지해. 결과는 `experiments/kuairand_pure/results/session_K/`에 CSV·manifest·환경·상태·로그·가중치 보관 상태를 올리고 `youngmin` 최신 변경과 합쳐 푸시해. 학습 시작·추천 생성·평가 성공을 구분해서 보고해. 다른 shard는 실행하지 마.

## 세션 L

> `Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation`의 `youngmin`에서 `experiments/kuairand_pure/README.md`, `PROTOCOL.md`, `plan.json`을 읽고 **KuaiRand-Pure 세션 L**를 수행해. 담당은 **baseline × SASRec**, seed 1, 총 **1회**야. 추가 책임은 다음과 같아: **SASRec 공통 어댑터·고정 이력·패딩/빈 이력·평가 손검산을 A와 독립 점검하고 baseline SASRec 1회.** 독립 머신의 CPU·RAM·디스크·실행 중인 학습을 먼저 확인하고 기존 Baby 작업·파일을 덮어쓰지 마. A의 Pure 전용 실행기와 L 검증, protocol-lock의 ready=true 및 코드/분할/ID mapping/편집 train 해시를 확인한 뒤 담당만 실행해. 공통 구현 전에는 준비·검토만 진행하고 별도 프로토콜로 학습하지 마. is_click=0 노출을 양성으로 넣지 말고, 무작위 테스트 라벨·미래 이력으로 학습·증강·모델 선택을 하지 마. 최대 300 epochs, 5 epochs마다 검증, stopping_step=4와 공통 config를 유지해. 결과는 `experiments/kuairand_pure/results/session_L/`에 CSV·manifest·환경·상태·로그·가중치 보관 상태를 올리고 `youngmin` 최신 변경과 합쳐 푸시해. 학습 시작·추천 생성·평가 성공을 구분해서 보고해. 다른 shard는 실행하지 마.

## 결과 제출 공통 규칙

- 지표 키: dataset/protocol/model/method/seed/eval_source/metric/K/support. standard_test와 random_test를 한 숫자로 섞지 않는다.
- 같은 기법의 편집 train은 세 백본에서 해시가 같아야 한다(F/J, B/K 등). baseline과 비교하는 사용자·후보·평가 로그도 동일해야 한다.
- 일반 Git에는 작은 지표·manifest·실행 상태·텍스트 로그만 올린다. `logs/`가 .gitignore에 걸리는지 git diff --cached로 확인한다. 원본 데이터·대형 체크포인트는 기존 결과를 덮어쓰지 않는 별도 패키지/보관 절차를 쓴다.
- 다른 머신의 절대경로는 공유 링크가 아니다. 가중치 보관 여부는 not_uploaded/uploaded_verified로 구분한다.
- 실패 시 로그와 상태를 보존한다. 같은 머신에 새 큐를 중복 실행하거나 epochs·후보·예산을 개인별로 줄이지 않는다.
- B는 18개 조건의 누락·중복·해시·분모를 점검하고, 단일 seed 결과임을 표시한 요약을 작성한다.
