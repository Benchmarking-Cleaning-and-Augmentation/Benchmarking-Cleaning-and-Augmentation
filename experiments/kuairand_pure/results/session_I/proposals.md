# Session I → A, L 제안 (lock 발행 전)

I는 공통 코드를 고치지 않았습니다. 아래는 제안이며 결정은 A가, 재검증은 L이 합니다.

## 1. cgroup v1 머신에서 큐가 학습 전에 죽습니다 (필수)

`run_experiments.py` 36–38행은 환경 기록을 만들면서 아래 두 파일을 무조건 읽습니다.

```python
'cpu_max':Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
'memory_max':Path('/sys/fs/cgroup/memory.max').read_text().strip(),
```

I의 머신은 cgroup v1 구조(`/sys/fs/cgroup/cpu`, `cpuacct`, `cpuset`, `blkio`, `devices`)이고 두 파일이 없습니다. `Path.read_text()`가 `FileNotFoundError`를 냅니다. 이 읽기는 flock 획득과 `verify()` 뒤, 첫 run 시작 전에 있어서 **`ready=true`가 된 다음에야 드러납니다.** 지금은 `verify()`가 `ready=false`로 먼저 거부합니다.

- 이 머신에서 확인한 v1 대체 값: `cpu/cpu.cfs_quota_us`=-1(제한 없음), `cpu/cpu.cfs_period_us`=100000, `memory/memory.limit_in_bytes`=9223372036854771712(제한 없음). 실제로 쓸 수 있는 자원은 4코어(`sched_getaffinity`), MemTotal 약 15.7GiB입니다.
- 다른 머신이 v2라서 A의 smoke는 통과했을 것이고, 세션마다 cgroup 버전이 다를 수 있습니다. 같은 문제가 다른 세션에도 생길 수 있습니다.
- 제안: 두 값을 읽을 수 없으면 `"unavailable"`로 기록하고 계속 진행합니다. 예시:

```python
def _cg(*paths):
    for p in paths:
        try: return Path(p).read_text().strip()
        except OSError: pass
    return 'unavailable'
# cpu_max   : _cg('/sys/fs/cgroup/cpu.max')
# memory_max: _cg('/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory/memory.limit_in_bytes')
```

- 이 변경은 `run_experiments.py`를 바꾸므로 코드 서명이 달라집니다. 새 draft lock과 L의 재검증이 필요합니다. 어차피 L 검증 전이라 지금 반영하면 추가 비용이 가장 작습니다.
- 이 파일은 학습 결과나 지표에 영향을 주지 않는 환경 기록입니다.

## 2. 할당기(jemalloc) 기록 (정보)

Baby Products의 SASRec은 CE 로짓(2048×36,013)이 배치마다 새로 할당돼 CPU 시간의 약 3분의 1이 커널(sys)에서 낭비됐고, jemalloc 설정(`MALLOC_CONF=oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1`)으로 epoch 시간이 약 45% 줄었습니다. 학습 결과(epoch 0 train loss)는 같았습니다.

Pure의 SASRec 로짓은 2048×7,083이라 약 59MB로 훨씬 작아서 같은 효과가 있을지는 모릅니다. 최종 run 시작 시 `/proc/<pid>/stat`의 minflt와 sys 시간을 먼저 재고, 필요할 때만 jemalloc을 씁니다. PROTOCOL.md 5절대로 사용 여부와 설정을 run의 `environment.json` `allocator_env`에 기록합니다. 코드나 학습 설정은 바꾸지 않습니다.
