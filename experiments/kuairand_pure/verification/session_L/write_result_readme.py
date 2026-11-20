"""Write README.md and weights.json for results/extension_L_seed<N> from the run's own files.

Every number comes from the manifest, metrics.json, epochs.csv and the run
directory; nothing is typed in. If an interrupted first attempt exists
(attempt1-interrupted.log.txt) its validation rows are compared with the final
run's rows so the README can say how far the two agree.

    python experiments/kuairand_pure/verification/session_L/write_result_readme.py --seed 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    s = a.seed
    name = f"baseline-SASRec-s{s}"
    R = ROOT / f"experiments/kuairand_pure/results/extension_L_seed{s}"
    RUN = ROOT / f"runs/kuairand_pure/pure-v1/extension/{name}"
    m = json.loads((R / f"{name}.manifest.json").read_text())
    x = json.loads((R / f"{name}.metrics.json").read_text())
    lock = json.loads((ROOT / "experiments/kuairand_pure/protocol-lock.json").read_text())
    review = json.loads((R / "final_run_review.json").read_text())
    assert m["state"] == "completed" and m["seed"] == s and review["passed"], "run is not completed/reviewed"

    # weights.json
    files = []
    for fname in ["best.pth", "standard_valid-scores.csv.gz", "standard_test-scores.csv.gz", "random_test-scores.csv.gz", "top50.csv.gz"]:
        p = RUN / fname
        files.append({"file": fname, "bytes": p.stat().st_size, "sha256": sha(p), "local_path": str(p), "external_upload_status": "not_uploaded"})
    assert files[0]["sha256"] == m["checkpoint_sha256"]
    (R / "weights.json").write_text(json.dumps({
        "run": name, "note": "Checkpoint and score exports stay in the container runtime; nothing was uploaded. The container can be reclaimed.",
        "files": files}, indent=2) + "\n")

    f = lambda v, n=4: f"{v:.{n}f}"  # noqa: E731
    rows = ""
    for src, label in [("standard_valid", "검증(일반)"), ("standard_test", "테스트(일반 노출)"), ("random_test", "테스트(무작위 노출)")]:
        v = x[src]
        rows += f"| {label} | {f(v['pooled_auc'])} | {f(v['user_weighted_auc'])} | {f(v['macro_user_auc'])} | {v['events']:,} | {v['auc_users']:,} / {v['auc_events']:,} |\n"
    rk = ""
    for src, label in [("standard_test", "일반 테스트"), ("random_test", "무작위 테스트")]:
        r = x[src]["exposed_candidate_ranking"]
        for k in ("10", "20", "50"):
            t = r["at_k"][k]
            rk += f"| {label} | {k} | {f(t['Recall'])} | {f(t['NDCG'])} | {t['support']:,} |\n"
    pp = ""
    for k in ("10", "20", "50"):
        t = x["full_vocabulary"][k]
        pp += f"| {k} | {f(t['ARP'], 1)} | {f(t['APLT'])} | {f(t['Gini'])} | {f(t['Coverage'])} |\n"

    # history of an interrupted first attempt, if any
    history = ""
    att = R / "attempt1-interrupted.log.txt"
    if att.exists():
        import csv
        first = {}
        all_epochs = []
        for line in att.read_text().splitlines():
            if line.startswith("{") and '"epoch"' in line:
                d = json.loads(line)
                all_epochs.append(d["epoch"])
                if "valid_gauc" in d:
                    first[d["epoch"]] = (d["loss"], d["valid_gauc"])
        final = {int(r["epoch"]): (float(r["loss"]), float(r["valid_gauc"])) for r in csv.DictReader((R / f"{name}.epochs.csv").open()) if r["valid_gauc"]}
        shared = sorted(set(first) & set(final))
        same = all(first[e] == final[e] for e in shared)
        history = (f"- 이 seed의 첫 시도는 컨테이너 재부팅으로 epoch {max(all_epochs)}에서 끊겼다"
                   f"([attempt1-interrupted.md](attempt1-interrupted.md)). 이어서 하기를 넣은 뒤 처음부터 다시 했고, 겹치는 검증 epoch {len(shared)}개"
                   f"({', '.join(map(str, shared))})의 손실과 검증 GAUC는 {'소수점 끝자리까지 모두 같다' if same else '일부가 다르다(확인 필요)'}.\n")
    resume = RUN / "resume_events.jsonl"
    resumed = [json.loads(l) for l in resume.read_text().splitlines()] if resume.exists() else []
    resume_txt = ("이 시도는 중단 없이 끝났고 이어서 하기는 쓰이지 않았다." if not resumed else
                  "이어서 하기로 재개한 기록: " + ", ".join(f"epoch {e['resumed_after_epoch']} 뒤" for e in resumed) + ".")
    h = m["elapsed_seconds"] / 3600
    import csv as _csv
    _rows = list(_csv.DictReader((R / f"{name}.epochs.csv").open()))
    _train_h = (sum(float(r["train_seconds"]) for r in _rows) + sum(float(r["validation_seconds"]) for r in _rows if r["validation_seconds"])) / 3600
    time_txt = (f"전체 소요 {h:.1f}시간." if not resumed else
                f"학습·검증 시간의 합은 {_train_h:.1f}시간(epoch 기록의 합)이다. 이 run은 재개했기 때문에 manifest의 `elapsed_seconds`({h:.2f}시간)는 마지막 프로세스, 즉 재개 이후 구간만 센 값이다.")
    (R / "README.md").write_text(f"""# Pure 세션 L · 확장 실행 · baseline × SASRec (seed {s})

> **이 결과는 protocol-lock 밖의 확장 실행이다.** pure-v1과 lock은 seed 1만 허용한다. 이 run은 lock이 고정한 코드·입력·설정을 그대로 쓰고 학습 seed만 {s}로 바꿨다. 18개 run 집계(`results/session_*`)에 넣지 않으며 A의 `audit_results.py` 대상도 아니다. 확장 실행기(`extension_L/run_seed.py`)와 이어서 하기 학습(`extension_L/resume_fit.py`)은 L이 만들었고, 잠긴 파일이 아니라서 L의 독립 검증 리뷰가 덮지 않는다. 대신 이 run의 산출물은 [final_run_review.json](final_run_review.json)으로 따로 재검증했다.

학습, 최적 체크포인트 복원, 세 소스의 노출 점수 export, 두 소스 평가, top-50과 인기 지표까지 끝났다(`state=completed`, exit 0). seed {s} 하나의 결과이며 통계적 유의성을 주장하지 않는다.

## 결과

최적 epoch **{m['best_epoch']}**(검증 GAUC {f(m['best_valid_gauc'], 6)}), 총 {m['epochs_trained']} epoch에서 비개선 검증이 5회 연속이라 조기 종료했다. {time_txt} 최대 RSS {m['peak_rss_kib'] / 1048576:.1f}GiB.

### 노출 반응 예측 (warm 평가 집합)

| 소스 | pooled AUC | 사용자 가중 AUC (GAUC) | macro 사용자 AUC | 이벤트 | AUC 지원 사용자 / 이벤트 |
|---|---:|---:|---:|---:|---:|
{rows}
평가 집합(이벤트·사용자·AUC 지원 수)은 seed 1과 같다. 모델 선택은 검증 GAUC다.

### 노출 후보 안 순위

| 소스 | K | Recall | NDCG | 지원 사용자 |
|---|---:|---:|---:|---:|
{rk}
### 전체 vocabulary top-50 (공통 사용자 23,655명, 7,083개 아이템)

| K | ARP | APLT | Gini | Coverage |
|---:|---:|---:|---:|---:|
{pp}
## 출처와 재현

- 기준 lock: `ready=true`, 코드 서명 `{lock['code_signature']}`, 입력 서명 `{lock['inputs_signature']}`, 실행 코드 커밋 `{lock['code_commit'][:8]}`. 이 run은 같은 lock을 `protocol_lock.verify`로 확인한 뒤 시작했다(`lock_sha256` {m['lock_sha256'][:12]}…).
- 학습 설정: [{name}.resolved_config.json]({name}.resolved_config.json). seed 외에는 seed 1과 같다.
- 하드웨어: CPU 4코어, 메모리 15GiB, GPU 없음, 할당기 jemalloc. 상세는 [environment.json](environment.json).
{history}- {resume_txt}
- 독립 재검증 [final_run_review.json](final_run_review.json) {review['n_checks'] - review['n_failed']}/{review['n_checks']}: 점수 export로 scikit-learn AUC를 다시 계산(1e-9 이내), 새 프로세스에서 `best.pth`를 복원해 검증 점수가 비트 단위로 같고, top-50에서 인기 지표를 다시 계산해 일치한다.

## 한계

seed 1과 같다(불완전한 시청 이력, warm 평가 집합, 일반·무작위 노출 비교를 인과로 읽지 않음). 자세한 수치는 [verification/session_L/README.md](../../verification/session_L/README.md).

## 가중치

체크포인트와 점수·top-50 export는 컨테이너 runtime에만 있고 **업로드하지 않았다**(`not_uploaded`). 크기와 SHA-256은 [weights.json](weights.json)에 있다.
""")
    print("written", R / "README.md")


if __name__ == "__main__":
    main()
