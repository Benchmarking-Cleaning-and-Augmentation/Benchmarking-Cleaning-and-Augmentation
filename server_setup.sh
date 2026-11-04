#!/usr/bin/env bash
# 새 GPU 서버 1회 설정 (Youngmin Im). x86_64 / aarch64(GH200) 둘 다.
#
#   bash server_setup.sh
#
# 하는 일
#   1) 시스템 패키지 (python3-venv, tmux, xz)
#   2) .venv 생성. --system-site-packages 라서 이미지에 깔린 CUDA torch 를 그대로 씀
#   3) torch 가 CUDA 를 못 쓰면 드라이버 CUDA 버전에 맞는 휠 설치 (cu128~cu118)
#   4) RecBole 와 런타임 의존성 (README "설치 주의사항": --no-deps 필수)
#   5) ML-1M, Amazon Video Games 데이터 준비 + ML-1M 기준값 대조
#   6) coserec_insert 1 run 을 dry-run 으로 계획만 확인
set -euo pipefail
cd "$(dirname "$0")"

SUDO=""
[ "$(id -u)" -ne 0 ] && SUDO="sudo"

echo "== 1) 시스템 패키지 =="
if command -v apt-get >/dev/null; then
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq python3-venv python3-pip tmux xz-utils curl >/dev/null
fi

echo "== GPU 드라이버 확인 =="
# CUDA 툴킷은 필요 없다 (pip 의 torch 휠에 CUDA 런타임이 들어 있음). 드라이버만 있으면 된다.
if ! command -v nvidia-smi >/dev/null || ! nvidia-smi >/dev/null 2>&1; then
  if [ "${INSTALL_DRIVER:-0}" = "1" ] && command -v apt-get >/dev/null; then
    $SUDO apt-get install -y -qq ubuntu-drivers-common >/dev/null
    $SUDO ubuntu-drivers install
    echo "드라이버 설치 끝. 'sudo reboot' 후 다시 bash server_setup.sh"
    exit 1
  fi
  echo "ERROR: NVIDIA 드라이버가 없음 (nvidia-smi 실패)." >&2
  echo "  자동 설치: INSTALL_DRIVER=1 bash server_setup.sh  -> 재부팅 -> 다시 실행" >&2
  echo "  또는 대여 화면에서 'NVIDIA driver' / 'CUDA' 가 들어간 이미지로 다시 만들기" >&2
  exit 1
fi
nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader

echo "== 2) 가상환경 =="
[ -d .venv ] || python3 -m venv --system-site-packages .venv
# shellcheck disable=SC1091
. .venv/bin/activate
python -m pip install -q --upgrade pip

echo "== 3) torch =="
if python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "이미지에 CUDA torch 있음, 그대로 씀"
else
  # 드라이버가 지원하는 최대 CUDA 버전(nvidia-smi 오른쪽 위)에 맞는 휠을 고른다
  DRV=$(nvidia-smi | grep -oE "CUDA Version: [0-9]+\.[0-9]+" | grep -oE "[0-9]+\.[0-9]+" || echo 12.8)
  CU=$(python -c "v=tuple(map(int,'$DRV'.split('.'))); print('cu128' if v>=(12,8) else 'cu126' if v>=(12,6) else 'cu124' if v>=(12,4) else 'cu121' if v>=(12,1) else 'cu118')")
  echo "드라이버 CUDA $DRV -> torch $CU 휠"
  # 이미지에 CPU 전용 torch 가 있으면 pip 가 '이미 설치됨'으로 건너뛰므로 그때만
  # --ignore-installed 로 venv 안에 CUDA 빌드를 따로 깐다. 3~4GB 라 진행률을 보여준다.
  FORCE=""
  python -c "import torch" 2>/dev/null && FORCE="--ignore-installed"
  echo "torch 다운로드 (CUDA 라이브러리 포함 3~4GB, 회선에 따라 5~15분)"
  python -m pip install $FORCE --progress-bar on torch --index-url "https://download.pytorch.org/whl/$CU"
fi
python - <<'PY'
import platform, torch
assert torch.cuda.is_available(), "torch 가 CUDA 를 못 씀. nvidia-smi 와 torch 빌드 확인"
print(f"torch {torch.__version__} | {platform.machine()} | {torch.cuda.get_device_name(0)}")
PY

echo "== 4) RecBole + 런타임 의존성 =="
python -m pip install -q -r requirements.txt --no-deps
python -m pip install -q -r requirements-runtime.txt
python -m pip install -q psutil tabulate thop plotly

echo "== 5) 데이터 =="
if [ ! -f data/ml1m/train.csv ]; then
  mkdir -p data/raw/ml
  curl -fsSL -o data/raw/ml/ml-1m.zip https://files.grouplens.org/datasets/movielens/ml-1m.zip
  python -c "import zipfile; zipfile.ZipFile('data/raw/ml/ml-1m.zip').extractall('data/raw/ml')"
  python src/prepare_data.py --raw data/raw/ml/ml-1m/ratings.dat --out data/ml1m
fi
python check_reference.py --data data/ml1m --data_only

if [ ! -f data/amazon_video_games/train.csv ]; then
  CAT=Video_Games
  BASE=https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/last_out_w_his
  mkdir -p data/raw/amazon
  for S in train valid test; do
    curl -fsSL -o "data/raw/amazon/$CAT.$S.csv.gz" "$BASE/$CAT.$S.csv.gz"
  done
  python src/prepare_presplit.py \
    --train data/raw/amazon/$CAT.train.csv.gz \
    --valid data/raw/amazon/$CAT.valid.csv.gz \
    --test  data/raw/amazon/$CAT.test.csv.gz \
    --out   data/amazon_video_games
fi

echo "== 6) 계획 확인 (학습 안 함) =="
python run_grid.py --data data/ml1m --methods coserec_insert coserec \
  --backbones BPR LightGCN SASRec --seeds 1 --budget_frac 0.05 --dry_run

echo
echo "설정 완료. 다음: MACHINE=<번호> N_MACHINES=<대수> bash server_run.sh"
