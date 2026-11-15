# Baby Products 가중치 보관 · 기법-모델 이름 규칙

공용 Release: https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/baby-products-checkpoints-v1

**파일명은 세션 문자(A/B/C 등)가 아니라 `기법-모델`을 사용합니다. 모델 하나당 패키지 하나를 만듭니다.** 모두 seed 1인 현재 실험의 규칙입니다. 다른 seed나 재실험이면 `-s2`, `-v2`처럼 구분하고 기존 파일을 덮어쓰지 않습니다.

| 기법·모델 | 패키지 이름 | 패키지 안 가중치 |
|---|---|---|
| baseline BPR | `baseline-bpr.tar.gz` | `weights/baseline-bpr.pth` |
| baseline LightGCN | `baseline-lightgcn.tar.gz` | `weights/baseline-lightgcn.pth` |
| baseline SASRec | `baseline-sasrec.tar.gz` | `weights/baseline-sasrec.pth` |
| CoSeRec SASRec | `coserec-sasrec.tar.gz` | `weights/coserec-sasrec.pth` |
| random_add LightGCN | `random-add-lightgcn.tar.gz` | `weights/random-add-lightgcn.pth` |
| uniform_prune BPR | `uniform-prune-bpr.tar.gz` | `weights/uniform-prune-bpr.pth` |

method 이름의 `_`는 파일명에서 `-`로 바꾸고 모델명은 소문자로 씁니다. `uniform_augmentation`은 random_add와 같은 결과이므로 중복 모델로 올리지 않습니다. 실험 조건과 원본 파일명·체크섬은 manifest에 보존합니다.

## 현재 보관 상태

Release는 생성됐지만 이 세션에서는 `uploads.github.com`의 인증이 HTTP 401로 실패해 **첨부파일 업로드는 아직 미완료**입니다. GitHub API로 저장소·Release 접근은 성공했습니다. 인증이 수정되기 전에는 외부 백업 완료로 간주하지 않습니다. 다른 세션은 자신의 인증으로 업로드를 진행할 수 있습니다.

기존 `baby-products-baseline-A.tar.gz`는 로컬 보존용 이전 묶음입니다. 새로 배포할 파일은 **baseline-bpr.tar.gz, baseline-lightgcn.tar.gz**이며 각각 가중치 1개, 일치하는 train/valid/test·train_edited·item_stats·meta, 실제 소스·config, 패키지 버전, 지표·로그를 담습니다. top-50 원본 CSV는 제외합니다. 원본 가중치 파일은 그대로 보존합니다. 패키지별 크기·SHA-256은 [archive.json](results/session_A/archive.json)에 있습니다.

## 다른 세션에 복사할 지시문

> `youngmin`의 `experiments/baby_products/WEIGHTS_HANDOFF.md` 규칙으로 완료한 가중치를 공용 Release `baby-products-checkpoints-v1`에 보관해줘. 세션 문자로 묶지 말고 **기법-모델 하나당 패키지 하나**를 만들어. 예를 들어 CoSeRec SASRec은 `coserec-sasrec.tar.gz`, 내부 가중치는 `weights/coserec-sasrec.pth`야. 원본 체크포인트는 보존하고, manifest에 원본 파일명·SHA-256·seed·실제 학습 설정과 소스 커밋을 적어줘. 동일 데이터·ID 매핑을 재현할 자료, 지표와 로그도 포함해. 각 패키지와 `.sha256`을 올리고 기존 자산은 덮어쓰지 마. 업로드 후 다시 다운로드해 체크섬을 확인하고 링크를 보고해. 실행하지 않은 모델은 포함하지 마. 토큰 값은 채팅이나 Git 파일에 넣지 마.

## 업로드 예시 · coserec-sasrec

아래는 파일명 예시입니다. 자신의 완료한 기법·모델로 바꿉니다. `archive-root/coserec-sasrec/` 안에 `weights/coserec-sasrec.pth`, 조건·출처·체크섬과 필요한 재현 자료를 준비한 뒤 실행합니다.

```bash
cd archive-root
tar -czf coserec-sasrec.tar.gz coserec-sasrec
sha256sum coserec-sasrec.tar.gz > coserec-sasrec.tar.gz.sha256
gh release upload baby-products-checkpoints-v1 \
  coserec-sasrec.tar.gz coserec-sasrec.tar.gz.sha256 \
  --repo Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation
```

macOS에서는 `sha256sum` 대신 `shasum -a 256`을 사용합니다. 각 asset은 2GiB 미만으로 유지합니다. 초과하면 `coserec-sasrec.tar.gz.part00`처럼 기법-모델 이름을 유지하며 분할하고 조각·원본 체크섬과 복원 명령을 기록합니다. `--clobber`는 사용하지 않습니다.

## 이 머신의 baseline 업로드 재개

업로드 서버에서 유효한 인증이 확보된 뒤 실행합니다. API 접근 성공만으로 asset 업로드도 된다고 가정하지 않습니다.

```bash
gh release upload baby-products-checkpoints-v1 \
  /workspace/artifacts/baseline-bpr.tar.gz \
  /workspace/artifacts/baseline-bpr.tar.gz.sha256 \
  /workspace/artifacts/baseline-lightgcn.tar.gz \
  /workspace/artifacts/baseline-lightgcn.tar.gz.sha256 \
  --repo Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation
```

## 다운로드·검증

다음은 업로드가 완료된 뒤 새 디렉터리에서 사용합니다. private 저장소라면 읽기 권한이 있는 GitHub 계정 인증이 필요합니다.

```bash
mkdir baseline-download
cd baseline-download
gh release download baby-products-checkpoints-v1 \
  --repo Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation \
  --pattern 'baseline-bpr.tar.gz*' --pattern 'baseline-lightgcn.tar.gz*'
sha256sum -c baseline-bpr.tar.gz.sha256 baseline-lightgcn.tar.gz.sha256
tar -xzf baseline-bpr.tar.gz
tar -xzf baseline-lightgcn.tar.gz
```

macOS 검증은 `shasum -a 256 -c FILE.sha256`입니다. 체크포인트 재사용 시 동일 데이터·ID 매핑과 소스 설정을 유지하고 신뢰할 수 있는 파일만 로드합니다. 업로드 후 asset URL·크기·다시 다운로드한 SHA-256까지 확인해야 외부 보관 완료입니다.
