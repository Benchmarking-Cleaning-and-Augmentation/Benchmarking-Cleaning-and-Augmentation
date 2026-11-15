# Baby Products 가중치 보관·전달 가이드

**현재 상태:** Release는 생성됐지만 이 세션의 업로드 서버 인증(HTTP 401) 문제로 A 패키지와 첨부파일은 아직 올라가지 않았습니다. 아래 다운로드 명령은 자산 업로드가 완료된 뒤 사용합니다. 다른 세션은 자기 인증으로 아래 업로드 절차를 사용할 수 있습니다.

공용 Release: https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/baby-products-checkpoints-v1

저장소: `Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation`
Release 태그: `baby-products-checkpoints-v1`

## 이 세션의 파일 받기

GitHub CLI가 저장소에 접근할 수 있는 환경에서 새 다운로드 디렉터리를 만들고 실행합니다. 비공개 저장소라면 읽기 권한이 있는 계정의 인증이 필요합니다. 토큰은 채팅이나 명령 인자에 넣지 않습니다.

```bash
mkdir -p baseline-A-download
cd baseline-A-download
gh release download baby-products-checkpoints-v1 \
  --repo Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation \
  --pattern 'baby-products-baseline-A.tar.gz' \
  --pattern 'baby-products-baseline-A.tar.gz.sha256'
sha256sum -c baby-products-baseline-A.tar.gz.sha256
tar -xzf baby-products-baseline-A.tar.gz
```

macOS에서는 체크섬 확인을 `shasum -a 256 -c baby-products-baseline-A.tar.gz.sha256`으로 할 수 있습니다.

A 패키지는 baseline BPR·LightGCN 두 모델만 포함합니다. baseline SASRec은 작업 L 담당이므로 포함하지 않습니다. 두 원본 RecBole 체크포인트, 정확히 일치하는 train/valid/test·item_stats·meta, 실제 사용 소스·config, 패키지 버전과 평가 결과·로그를 묶었습니다. top-50 원본 CSV는 포함하지 않습니다. 체크포인트를 재사용할 때 동일 데이터와 ID 매핑을 유지해야 합니다.

패키지 SHA-256:
`ad77995523b29934f8c584d63a18b58cc76ce491e7354b54272eb68d4a1a9362`
크기: 338542156 bytes.

## 다른 세션에게 전달할 지시문

> 작업 완료 후 학습한 `.pth`를 현재 머신 로컬에만 두지 말고 공용 GitHub Release `baby-products-checkpoints-v1`에 보관해줘. 먼저 해당 세션의 학습·추천 생성·평가가 성공했는지 확인해. 원본 체크포인트, manifest, 실제 소스 커밋·config, 패키지 버전, 지표 CSV, 로그, 재사용에 필요한 동일 데이터 또는 데이터 식별·재현 절차를 묶고 각 파일의 SHA-256을 기록해. 압축 파일 이름은 자기 작업 문자에 맞춰 `baby-products-session-B.tar.gz`처럼 고유하게 하고 checksum 파일을 같이 올려. 기존 A 패키지나 다른 세션 파일을 덮어쓰지 마. 업로드 후 원격 파일명·크기와 다운로드한 파일의 SHA-256을 확인하고 Release URL, asset URL, 크기·체크섬을 보고해. `.pth`나 데이터는 일반 Git 커밋에 넣지 마. GitHub 인증이 없으면 안전한 연결 경로를 확인하고, 토큰 값은 채팅에 요구하지 마.

## A 패키지 업로드 재개

현재 세션에서 `api.github.com`의 저장소·Release API 인증은 성공했으나 `uploads.github.com`의 동일 인증은 HTTP 401 Bad credentials로 실패했습니다. GitHub CLI와 직접 HTTPS 요청 모두 같은 결과였습니다. 저장소 읽기/쓰기 권한 응답은 정상으로 확인됐으므로 토큰 부재로 단정하지 않습니다. 업로드 경로에서 유효한 인증을 제공해야 합니다. 토큰 값은 채팅이나 Git 파일에 넣지 않습니다.

인증이 수정된 현재 머신에서 기존 Release에 다음 명령으로 첨부합니다. 새 Release를 다시 만들거나 기존 파일을 덮어쓰지 않습니다.

```bash
gh release upload baby-products-checkpoints-v1 \
  /workspace/artifacts/baby-products-baseline-A.tar.gz \
  /workspace/artifacts/baby-products-baseline-A.tar.gz.sha256 \
  --repo Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation
```

업로드 후 별도 디렉터리로 다시 다운로드하고 SHA-256을 검증한 뒤 Release 본문의 업로드 대기 표시를 갱신합니다.

## 다른 세션의 업로드 명령 예시

아래는 **세션 B의 예시**입니다. 실제 담당 문자에 맞춰 파일명을 바꾸고, 자신의 완료된 파일만 포함합니다. B/C 등의 묶음에 SASRec이 다른 작업으로 이전됐다면 자신이 실행하지 않은 모델을 포함했다고 표시하지 않습니다.

압축할 보관 디렉터리에는 자신이 사용한 체크포인트와 재현 정보를 넣습니다. 비밀 값·자격 증명·환경 변수 전체 덤프는 포함하지 않습니다.

```bash
# 예: archive-root/baby-products-session-B/ 에 파일을 준비한 뒤
cd archive-root
tar -czf baby-products-session-B.tar.gz baby-products-session-B
sha256sum baby-products-session-B.tar.gz > baby-products-session-B.tar.gz.sha256
# macOS: shasum -a 256 baby-products-session-B.tar.gz > baby-products-session-B.tar.gz.sha256
gh release upload baby-products-checkpoints-v1 \
  baby-products-session-B.tar.gz baby-products-session-B.tar.gz.sha256 \
  --repo Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation
```

`--clobber`는 사용하지 않습니다. 동일 이름이 이미 있으면 기존 파일을 확인하고 필요한 경우 `-v2` 등 새 이름을 사용합니다. 각 asset은 GitHub Release의 파일 크기 제한(2GiB) 안에 있어야 합니다. 이를 넘으면 용도별로 묶거나 분할하고 각 조각과 원본의 체크섬·복원 명령을 함께 기록합니다.

```bash
gh release view baby-products-checkpoints-v1 \
  --repo Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation \
  --json url,assets
```

최종 확인은 빈 디렉터리에 자기 asset과 checksum을 다시 내려받아 checksum 검증을 통과하는 것입니다. GitHub Release의 자산 링크가 확인되기 전에는 외부 보관 완료라고 보고하지 않습니다. 체크포인트는 pickle 기반 객체를 포함할 수 있으므로 신뢰할 수 있는 파일만 로드합니다.
