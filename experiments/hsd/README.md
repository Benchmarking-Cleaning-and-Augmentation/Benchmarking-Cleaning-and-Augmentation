# HSD 실험 보관

이 업로드는 **현재 채팅에서 직접 증거를 확인한 CDS & Vinyl × BPR seeds 1·2·3**을 보관한다.

- [CDS & Vinyl / BPR — 3-seed 집계](results/amazon_cds_and_vinyl/bpr/README.md)
- [범위와 미확인 항목](upload-scope.json)

요청된 경로 규칙: results/<dataset>/<backbone>/seed_<seed>/. dataset은 ml1m, amazon_video_games, amazon_cds_and_vinyl; backbone은 bpr, lightgcn, sasrec. 증거 없는 결과·수치는 생성하지 않았다.

사용자가 제시한 다른 조건의 전체 진행 상태는 참고 정보이며, 이 채팅의 CSV·manifest·로그·체크포인트가 없어 완료/진행 여부를 독립 확인하지 못했다. 현재 작업 공간에 진행 중인 학습 프로세스가 없으므로 다른 채팅의 seed3을 이 채팅에서 이어서 확인·업로드할 수 있다고 주장하지 않는다.

후속 작업: 해당 채팅/작업 공간에서 기존 최종 CSV·manifest·로그·실제 최적 .pth·topk·편집 train·원본 데이터 해시·실제 설정을 제공/연결한 뒤 같은 경로와 seed별 Release 태그로 업로드한다. 진행 중 seed는 학습·최종 평가 성공을 확인한 뒤 추가하고 세 seed 모두 성공한 조합만 n_seeds=3으로 집계한다. 새 학습을 시작하거나 기존 프로세스를 종료하지 않았다.

## 다른 채팅에서 이미 보관한 결과

아래 링크는 최신 yeji 브랜치에 이미 존재한 결과다. 이 업로드에서는 수정·재학습·가중치 재검증하지 않았다.

- [amazon_cds_and_vinyl / lightgcn](results/amazon_cds_and_vinyl/lightgcn/README.md)
- [amazon_video_games / bpr](results/amazon_video_games/bpr/README.md)
- [ml1m / bpr](results/ml1m/bpr/README.md)
- [ml1m / lightgcn](results/ml1m/lightgcn/README.md)
- [amazon_cds_and_vinyl / sasrec](results/amazon_cds_and_vinyl/sasrec/README.md)
- [amazon_video_games / lightgcn](results/amazon_video_games/lightgcn/README.md)
- [ml1m / sasrec](results/ml1m/sasrec/README.md)
