# G recovery evidence — originals unavailable for seeds 2/3

These files preserve numerical evidence transcribed from previously observed tool output in the originating chat. They are **not recovered native per-seed metrics CSVs** and do not establish availability of the missing seed 2/3 binary artifacts.

- `metrics_summary-recovered-from-chat.csv`: all 24 K10/20/50 metric means and sample standard deviations (ddof=1, n=3), from aggregate.py output at 2026-11-27T22:54Z.
- `ndcg20_by_seed-recovered-from-chat.csv`: the three recorded test NDCG@20 values, completed epoch counts and best epoch indices.
- `expected-assets-recovered-from-chat.json`: sizes and SHA256 from prior verification output; hashes cannot recreate missing bytes.
- `remote-G-copy-search.json`: G path search across the repository's 14 branches during recovery.
- `reconstruct_record.py`: exact transcription and consistency check used for this recovery.

Seed 1's 54 published files, best checkpoint and Top50 gzip were recovered from GitHub. Their sizes and SHA256 match the earlier receipt. Decompressed Top50 SHA256 matches, with 123876 users, 50 unique items per user and 6193800 rows. Existing seed_1 files and Release assets were preserved without reposting.

The accessible Cloud workspace no longer contains original seed2/3 artifacts. No matching model or Top50 gzip Release digests were found. Their original binary files, logs and native metric CSVs remain unrecovered. No retraining was performed. Platform-level disk/snapshot recovery remains unresolved.

Recorded test NDCG@20 mean ± sample SD: 0.06729171155220383 ± 0.0003639300992133009. This is preserved historical evidence, not a newly evaluated result.
