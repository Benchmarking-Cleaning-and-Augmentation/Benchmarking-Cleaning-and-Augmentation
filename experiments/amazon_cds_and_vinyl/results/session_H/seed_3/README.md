# CDS & Vinyl · H · repeat_add × SASRec · seed 3

상태: **completed**. 신규 실행 1건, 재사용 0건. 원본 seed 1 결과는 상위 session_H에 보존합니다.

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Tail support@20 | Gini@20 | Coverage@20 |
|---|---|---|---|---|---|---|---|---|---|
| SASRec | completed | 0.1350947721915464 | 0.07014473522821964 | 68.86370200846007 | 0.30444476734799314 | 0.06372761409589832 | 55392.0 | 0.7360042808548659 | 0.9411883182275932 |

최적 epoch(0부터 시작): 159. 검증 NDCG@20: 0.0572. 소요 시간(학습·추천·평가, 대기 제외): 4 days, 16:50:31.359942.
원본 train 1,305,012행, valid/test 각 123,876행, item_stats 89,370행. 요청 편집 65,251건; 적용 65251건; 편집 후 1370263행. 편집 seed와 학습 seed 모두 3입니다. 평가 분할과 인기도 통계는 원본 그대로 사용합니다.

조건: {"device": "cpu", "budget_frac": 0.05, "epochs": 300, "eval_step": 5, "stopping_step": 4, "valid_metric": "NDCG@20", "topk": 50, "ks": [10, 20, 50], "train_batch_size": 2048, "eval_batch_size": 4096, "max_item_list_length": 50, "seed": 3}.
고정 윤지 src/intervene.py --method repeat_add --budget_frac 0.05 및 고정 CoSeRec src/run_backbone.py·src/evaluate.py·config/sasrec.yaml을 사용합니다. 원본 코드와 설정은 수정하지 않습니다. 별도 checkpoint_backbone.py는 원래 Trainer.fit을 호출하고 매 epoch 모델·옵티마이저·난수·loader generator·조기 종료 상태를 저장합니다. 순차 실행 seed 2 → seed 3, 실패 시 자동 재시작하지 않습니다.

metrics.csv는 완료된 최종 테스트 K=10·20·50 결과를 바이트 그대로 복사합니다. weights.json은 Top-50에 실제 사용한 best.pth의 경로·크기·SHA-256을 기록합니다. 가중치와 Top-50 압축본은 /workspace/downloads/session_H/seed_3에 따로 보존합니다. 결과 ZIP은 같은 다운로드 폴더의 session_H-seed-3-results.zip입니다.

누락: 최종 산출물 누락 없음. 실제 로그는 logs/, 입력 해시는 data-sha256.json, 편집 train 해시는 edited-train-sha256.json, 실행 설정·상태는 training-status.json과 manifests/에 있습니다. 코드 ZIP의 선언 커밋과 기존 재사용 검토는 상위 session_H의 provenance 자료를 따릅니다.

## GitHub 업로드 상태

[Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/cds-vinyl-H-repeat-add-SASRec-seed-3) · [최적 가중치](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/untagged-02302afd165d02e92935/SASRec-best-final.pth) · [Top-50 CSV 압축본](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/untagged-02302afd165d02e92935/SASRec-topk.csv.gz)

Release 첨부파일의 크기·SHA-256을 로컬 검증본과 대조했습니다.
