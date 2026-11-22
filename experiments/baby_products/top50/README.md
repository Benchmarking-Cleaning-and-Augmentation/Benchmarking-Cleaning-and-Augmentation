# Baby Products top-50 recommendation files (in Git)

One `<run>.json` record plus the `<run>.topk.csv.xz` file per run. Format of the decompressed CSV: `user_id,rank,item_id`,
150,777 users x 50 = 7,538,850 rows. Restore with `xz -d -k <run>.topk.csv.xz`. Model weights are **not** included.

Runs here were added by the session that trained them (session J: coserec x SASRec seed 1 and 2; session F seed 3: coserec x LightGCN).
Earlier seed-1 top-50 files of other sessions are in `../results/session_C/archives/` and `../results/session_K/outputs/`.
