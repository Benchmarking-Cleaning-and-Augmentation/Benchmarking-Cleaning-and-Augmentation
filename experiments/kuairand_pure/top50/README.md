# KuaiRand-Pure top-50 files on Google Drive

One JSON per run, named `<method>-<backbone>-s<seed>.json`. This README describes the records written by session H (`repeat_add-SASRec-s1/s2/s3.json`: the `top50.csv.gz` files of the three KuaiRand-Pure runs it trained). Other sessions write their own records in this folder, with their own fields, and are not described here. The files are in the Google Drive folder `kuairand-pure-top50` (https://drive.google.com/drive/folders/12_KDqJ4EHRkTZoMxPkm8pb83v6BqhD2N), uploaded as 3,000,000-byte parts because the Drive connector carries about 3 MB per call. Restore with the command in each record or in the folder's `RESTORE-repeat_add-SASRec-split-top50.md`.

- Seed 1 is the locked pure-v1 run; seeds 2 and 3 are extension runs outside the 18 locked runs.
- Only the top-50 files were uploaded. The model weights (`best.pth`) and the event score files (`*-scores.csv.gz`) were not uploaded and stay on the machine that trained them (not committed either).
- The interrupted attempts of seeds 1 and 2 have no `top50.csv.gz` (they stopped before scoring), so there is nothing to upload for them.

Git copies: `coserec-SASRec-s1/s2/s3.top50.csv.gz` (session J) are stored in this folder next to their `.json` records (`upload_status: in_git`); the Drive records above are for the other runs.
