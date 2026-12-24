# Track effective rank and kNN accuracy during finetuning

- **Approved:** 2026-12-24 (in chat). One phase. **Status:** done

## Goal
See during training whether the features still improve (kNN) and whether they collapse (effective rank).

## What is measured
Always the EMA teacher, last layer, normalised output (`x_norm_clstoken`, `x_norm_patchtokens`), with all bands.

| Metric | Data | N |
|---|---|---|
| `monitor/erank_cls` | CLS of the MMEarth hold-out tiles | 1,827 |
| `monitor/erank_patch` | 16 random patch tokens of each of those tiles (the same ones every time) | 29,232 |
| `monitor/erank_cls_knn` | CLS of the m-so2sat train tiles | 19,992 |
| `monitor/knn_val_acc` | m-so2sat: neighbours from train, scored on valid; test is never read | 19,992 / 986 |

Effective rank = exp(entropy of the normalised singular values), as RankMe, but on centred features.
kNN: k = 20, temperature 0.07, 224 px, as the benchmark's kNN. A check runs at step 0 and every `--monitor-every` steps.

## Why these settings (measured 2026-12-24 on existing runs)
- Effective rank grows with N (hold-out CLS, plain DINOv3: 593 at 1,024 tiles, 676 at 1,827), so N is fixed.
  The hold-out has only 1.8 tiles per feature dimension; `erank_cls_knn` (about 20) is the better absolute value.
- Patch tokens: 814 at 8 per tile, 818 at 16.
- Random 5,000-tile train subsets move m-so2sat kNN by up to 1.6 points (std), so all train tiles are used.
- Effective rank does not rank the runs: P8 has the lowest on m-eurosat (494; plain DINOv3 527) and the best kNN
  there (88.5; 86.3). It is a collapse alarm; kNN is the saturation signal. kNN on 986 tiles has a standard
  error of about 1.6 points.

## Files
- `finetuning/monitor.py` (new), `finetuning/scripts/train.py`: `--monitor-every` (0 = off, the default),
  `--knn-dir`, `--knn-task`, `--knn-k`
- `finetuning/tests/test_monitor.py` (new), `finetuning/tests/test_train.py`, `README.md`
- Not touched: `lora.py`, `model.py`, `objective.py`

## Progress log
- 2026-12-24: implemented on the GPU server. Full suite: 327 passed, 2 skipped (before: 309 passed, 2 skipped).
  Losses and checkpoints are bit-identical with and without monitoring (CPU test).
- Smoke run (20 steps, batch 64, CUDA): step 0 gives kNN 0.43712 and `erank_cls_knn` 619.18, the same as the
  cached benchmark features of plain DINOv3. Also at step 0: `erank_cls` 675.6, `erank_patch` 818.1. One check
  takes about 1 minute at patch 16; patch 8 has 4 times the tokens and was not timed.
- The `seconds` value in `log.jsonl` includes the time of the checks.
- 2026-12-24: each erank is also logged as `*_pct` = 100 x erank / min(N - 1, D). Plain DINOv3: 66.0
  (`erank_cls`), 79.9 (`erank_patch`), 60.5 (`erank_cls_knn`).
