#!/usr/bin/env bash
# CoSeRec 남은 20 run 을 GPU N 장에 나눠 돌린다 (Youngmin Im).
# "담당(MACHINE)" 하나 = GPU 한 장. 서버에 GPU 가 여러 장이면 MACHINES 로 여러
# 담당을 한 번에 띄우고, 각자 CUDA_VISIBLE_DEVICES 로 GPU 를 하나씩 맡는다.
#
#   (4장 서버) MACHINES="1 2 3 4" N_MACHINES=6 bash server_run.sh
#   (2장 서버) MACHINES="5 6"     N_MACHINES=6 bash server_run.sh
#   (1장 서버) MACHINE=1 N_MACHINES=4 bash server_run.sh
#   PLAN_ONLY=1 N_MACHINES=6 bash server_run.sh    # 배분표만 보기
#
# run 목록 (각각 ml1m, amazon_video_games)
#   coserec_insert (Insert 만)              BPR LightGCN SASRec × seed 1 2 3
#   coserec (Insert+Substitute 반반)        SASRec × seed 1   (timestamp 수정 후 재실행)
#     MIX_SEEDS="1 2 3" 이면 반반도 seed 3개: SASRec × 1 2 3, BPR LightGCN × 2 3 (32 run)
# coserec 반반의 BPR/LightGCN 은 A100 2026-11-02 seed 1 결과를 참고용으로 그대로 쓴다
# (README 6.1). 그 A100 run 과 이름(coserec-5pct-SASRec-s1)이 같으니 결과를 합칠 때
# A100 쪽 SASRec 행은 버린다.
#
# 배분: run 별 예상 시간으로 가장 긴 것부터 가장 한가한 서버에 넣는다(LPT).
# 모든 서버가 같은 목록과 같은 규칙으로 계산하므로 서로 통신할 필요가 없다.
#
# 한 서버 안에서는 PARALLEL 개(기본 3)를 동시에 띄운다. ML-1M 은 CPU 쪽이
# 병목이라 겹쳐도 손해가 적고, Amazon 은 검증이 GPU 를 꽉 써서 이득이 작다
# (amazon_parallel.sh 주석 참고). run 마다 results 파일을 따로 써서 동시에
# 끝나도 행이 빠지지 않는다.
#
# 끝나면 out/m<번호>.tar 에 결과(csv, manifest, topk, 로그, 체크포인트)를 묶는다.
# 끊겨도 같은 명령을 다시 실행하면 끝난 run 은 건너뛴다 (run_grid 가 resumable).
set -uo pipefail
cd "$(dirname "$0")"
[ -f .venv/bin/activate ] && . .venv/bin/activate

# 여러 담당을 한 서버에서: i 번째 담당에 GPU (i mod GPU수) 를 준다.
# 담당이 GPU 보다 많으면(예: 1장 서버에 MACHINES='3 4') 한 GPU 를 나눠 쓴다.
if [ -n "${MACHINES:-}" ] && [ "${PLAN_ONLY:-0}" != "1" ]; then
  mkdir -p logs
  # 'GPU n:' 줄만 센다 (MIG 조각은 그 아래 'MIG ...' 줄로 따로 나온다)
  NGPU=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')
  [ "$NGPU" -ge 1 ] || NGPU=1
  N_LOCAL=$(echo $MACHINES | wc -w)
  i=0
  for m in $MACHINES; do
    gpu=$((i % NGPU))
    echo "담당 $m -> GPU $gpu / $NGPU장 (로그: logs/machine$m.log)"
    N_LOCAL=$N_LOCAL CUDA_VISIBLE_DEVICES=$gpu MACHINE=$m MACHINES= bash "$0" > "logs/machine$m.log" 2>&1 &
    i=$((i + 1))
    sleep 5
  done
  wait
  echo "이 서버의 담당 전부 끝남 $(date '+%F %T')"
  ls -lh out/
  exit 0
fi

MACHINE="${MACHINE:-1}"
N_MACHINES="${N_MACHINES:-1}"
PARALLEL="${PARALLEL:-3}"
BUDGET_FRAC="${BUDGET_FRAC:-0.05}"
KEEP_CKPT="${KEEP_CKPT:-1}"
SEEDS="${SEEDS:-1 2 3}"     # coserec_insert 의 seed. 모든 서버에서 같은 값이어야 한다
MIX_SEEDS="${MIX_SEEDS:-1}" # coserec(반반) 의 seed. BPR/LightGCN seed 1 은 A100 결과를 쓰므로 제외

# 동시에 도는 학습 프로세스끼리 CPU 코어를 나눠 쓴다. torch 는 기본으로 코어를 전부
# 잡아서, 한 서버에 프로세스가 여러 개면 서로 빼앗느라 CPU 위주인 ML-1M run 이 느려진다.
if [ -z "${OMP_NUM_THREADS:-}" ]; then
  OMP_NUM_THREADS=$(( $(nproc) / (PARALLEL * ${N_LOCAL:-1}) ))
  [ "$OMP_NUM_THREADS" -ge 1 ] || OMP_NUM_THREADS=1
  export OMP_NUM_THREADS MKL_NUM_THREADS=$OMP_NUM_THREADS
fi

plan() {
  python - "$MACHINE" "$N_MACHINES" "${PLAN_ONLY:-0}" "$SEEDS" "$MIX_SEEDS" <<'PY'
import sys
machine, n, show_all = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1"
seeds = [int(s) for s in sys.argv[4].split()]
mix_seeds = [int(s) for s in sys.argv[5].split()]
# 예상 시간(시간), A100 80GB 2026-11-02 실측 기준 (Amazon 은 3개 병렬 실측에서 환산).
cost = {("ml1m", "BPR"): 0.1, ("ml1m", "LightGCN"): 0.7, ("ml1m", "SASRec"): 1.5,
        ("amazon_video_games", "BPR"): 1.5, ("amazon_video_games", "LightGCN"): 1.5,
        ("amazon_video_games", "SASRec"): 1.2}
jobs = []
for ds in ("ml1m", "amazon_video_games"):
    for b in ("BPR", "LightGCN", "SASRec"):
        for s in seeds:
            jobs.append((ds, "coserec_insert", b, s))
    for s in mix_seeds:
        jobs.append((ds, "coserec", "SASRec", s))
        if s != 1:
            for b in ("BPR", "LightGCN"):
                jobs.append((ds, "coserec", b, s))
order = sorted(range(len(jobs)), key=lambda i: (-cost[jobs[i][0], jobs[i][2]], i))
load, assigned = [0.0] * n, [[] for _ in range(n)]
for i in order:
    m = min(range(n), key=lambda k: (load[k], k))
    load[m] += cost[jobs[i][0], jobs[i][2]]
    assigned[m].append(jobs[i])
if show_all:
    print(f"{len(jobs)} runs, 합계 약 {sum(load):.1f} GPU시간, 서버 {n}대")
    for k in range(n):
        print(f"\n[서버 {k + 1}] 약 {load[k]:.1f}h (순차 기준)")
        for j in assigned[k]:
            print("   ", *j)
else:
    for j in assigned[machine - 1]:
        print(*j)
PY
}

if [ "${PLAN_ONLY:-0}" = "1" ]; then plan; exit 0; fi

JOBS="$(plan)"
mkdir -p results/parts logs out

# RecBole 은 Config 를 만들 때 CUDA_VISIBLE_DEVICES 를 설정값 gpu_id(기본 0)로
# 덮어쓴다. 그대로 두면 한 서버의 담당이 전부 GPU 0 에 몰리므로, gpu_id 만 바꾼
# 설정 사본을 담당별로 만들어 넘긴다. 하이퍼파라미터는 그대로다.
CONFIGS=config
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  CONFIGS="work/configs_gpu$CUDA_VISIBLE_DEVICES"
  mkdir -p "$CONFIGS"
  for y in config/*.yaml; do
    { cat "$y"; printf "\ngpu_id: '%s'\n" "$CUDA_VISIBLE_DEVICES"; } > "$CONFIGS/$(basename "$y")"
  done
fi
echo "서버 $MACHINE/$N_MACHINES, GPU ${CUDA_VISIBLE_DEVICES:-기본}, 동시 $PARALLEL 개, 시작 $(date '+%F %T')"
echo "$JOBS" | sed 's/^/  /'

run_job() {
  local ds=$1 m=$2 b=$3 s=$4
  local extra=()
  # 동료 Amazon baseline 과 같은 학습 설정 (manifest: eval_step 5, stopping_step 4)
  [ "$ds" = amazon_video_games ] && extra=(--eval_step 5 --stopping_step 4)
  local tag="$ds.$m.$b.s$s"
  local t0=$SECONDS
  python run_grid.py --data "data/$ds" --methods "$m" --backbones "$b" --seeds "$s" \
    --budget_frac "$BUDGET_FRAC" --device cuda --quiet \
    --runs "runs/$ds" --logs "logs/$ds" --work_dir "work/$ds" --configs "$CONFIGS" \
    --results "results/parts/$tag.csv" "${extra[@]}" > "logs/grid.$tag.log" 2>&1
  local rc=$?
  echo "[$(date +%T)] $tag exit=$rc ($(( (SECONDS - t0) / 60 ))분)"
}

while read -r ds m b s; do
  [ -z "${ds:-}" ] && continue
  while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do wait -n; done
  echo "[$(date +%T)] start $ds $m $b s$s"
  run_job "$ds" "$m" "$b" "$s" &
  sleep 20   # 증강 단계가 동시에 디스크를 두드리지 않게 엇갈림
done <<< "$JOBS"
wait

# 같은 서버의 다른 담당과 폴더를 같이 쓰므로, 합치기와 묶기는 자기 run 만 다룬다
TAG="$(python -c "print(f'{$BUDGET_FRAC * 100:g}pct')")"
PARTS=() FILES=()
[ -f "logs/machine$MACHINE.log" ] && FILES+=("logs/machine$MACHINE.log")
while read -r ds m b s; do
  [ -z "${ds:-}" ] && continue
  part="results/parts/$ds.$m.$b.s$s.csv"
  d="runs/$ds/$m-$TAG-$b-s$s/"
  [ -f "$part" ] && PARTS+=("$part") && FILES+=("$part")
  [ -f "logs/grid.$ds.$m.$b.s$s.log" ] && FILES+=("logs/grid.$ds.$m.$b.s$s.log")
  [ -f "logs/$ds/$m-$TAG-$b-s$s.log" ] && FILES+=("logs/$ds/$m-$TAG-$b-s$s.log")
  for f in manifest.json topk.csv; do [ -f "$d$f" ] && FILES+=("$d$f"); done
  [ "$KEEP_CKPT" = "1" ] && [ -d "${d}recbole_ckpt" ] && FILES+=("${d}recbole_ckpt")
done <<< "$JOBS"

echo "== 결과 합치기 =="
if [ ${#PARTS[@]} -gt 0 ]; then
  python - "$MACHINE" "${PARTS[@]}" <<'PY'
import sys, pandas as pd
df = pd.concat([pd.read_csv(p) for p in sys.argv[2:]], ignore_index=True)
df.to_csv(f"results/results_m{sys.argv[1]}.csv", index=False)
cols = ["run_name", "recall@20", "ndcg@20", "arp@20", "aplt@20",
        "tail_recall@20", "gini@20", "coverage@20"]
print(df[[c for c in cols if c in df.columns]].to_string(index=False))
PY
  FILES+=("results/results_m$MACHINE.csv")
else
  echo "끝난 run 이 없음: logs/grid.*.log 확인"
fi

echo "== 묶기 =="
tar -cJf "out/m$MACHINE.tar.xz" "${FILES[@]}"
echo "완료 $(date '+%F %T'): $(pwd)/out/m$MACHINE.tar.xz ($(du -h "out/m$MACHINE.tar.xz" | cut -f1))"
echo "로컬에서: scp <user>@<server>:$(pwd)/out/m$MACHINE.tar.xz ."
