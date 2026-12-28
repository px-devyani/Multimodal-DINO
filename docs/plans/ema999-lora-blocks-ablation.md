# Plan: EMA 0.999 and LoRA-block ablation, with F1 and per-class scores
- **Date:** 2026-12-24
- **Research:** none; builds on [finetuned-10ep-vs-dino.md](../results/finetuned-10ep-vs-dino.md)
- **Status:** In progress (approved 2026-12-24)

## Goal
- Know whether a slower teacher (EMA 0.999 instead of 0.994) changes the 10-epoch result.
- Know how the number of blocks with LoRA (0, 3, 6, all 24) changes it.
- Classification results also give macro-F1 and per-class accuracy; segmentation results give mIoU and per-class IoU.

## Out of scope
- Other settings, other training seeds, any change to `lora.py`, `model.py`, `objective.py` or `train.py`.
- New metrics in the training monitor.

## Approach

### Runs
All four at EMA 0.999. The 3-block run is then also the EMA test, against the finished 0.994 run.

| Run (`weights/finetuned/...`) | LoRA blocks | EMA | |
|---|---|---|---|
| `lora3-rgbfrozen-nodrop-noanchor-cuda-10ep` | first 3 | 0.994 | done, evaluated |
| `lora3-rgbfrozen-nodrop-noanchor-ema999-cuda-10ep` | first 3 | 0.999 | new |
| `lora0-rgbfrozen-nodrop-noanchor-ema999-cuda-10ep` | none | 0.999 | new |
| `lora6-rgbfrozen-nodrop-noanchor-ema999-cuda-10ep` | first 6 | 0.999 | new |
| `lora24-rgbfrozen-nodrop-noanchor-ema999-cuda-10ep` | all 24 | 0.999 | new |

With 0 blocks only the extra-band patch embedding trains, so the RGB-only features stay those of DINOv3.
Everything else is as in the finished run. Both options already exist, so training needs no code:

```
python -u finetuning/scripts/train.py --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
    --device cuda --out weights/finetuned/<run> --lora-blocks <0|3|6|24> --ema 0.999 \
    --batch-size 64 --steps 3880 --eval-every 388 --save-every 388 --workers 16 \
    --monitor-every 388 --knn-dir /workspace/dataset/geobench/classification_v1.0 --mlflow-experiment ablations
```

### Metrics
- **Segmentation: no code.** `compare_segmentation.py` already writes mIoU and per-class IoU (JSON and Markdown).
  They go into the results document.
- **Classification, per class:** "per-class accuracy" is the share of a class's tiles that are predicted as that class
  (recall). For multi-label tasks it is the share of the tiles with the class for which it is predicted at threshold
  0.5. Counting "class correctly absent" too would give rare classes a high score for never being predicted.
- **Classification, overall:** macro-F1, the mean of the per-class F1. Multi-label tasks keep micro-F1 and mAP and get
  macro-F1 as well. Classes with no tile in the split are left out of the mean.
- The learning rate and k are still chosen as before (accuracy or micro-F1 on valid), so earlier scores stay the same.
- Per-class accuracy and F1 for valid and test go into the task's JSON file. `summary.csv` gets one `macro_f1` row more per
  method, which `compare_results.py` shows without a change.

## Files to change
| File | Change | Why |
|---|---|---|
| `benchmarking/probes.py` | per-class accuracy and F1, macro-F1, in all four evaluation functions | the new metrics |
| `benchmarking/scripts/evaluate.py` | `macro_f1` row in `summary.csv` and in the printout | |
| `benchmarking/tests/test_probes.py`, `test_evaluate.py` | new tests; expected row counts | |
| `README.md` | the reported metrics | |
| `docs/results/ema999-lora-blocks-ablation.md` | new | the result |

## Phases
### Phase 1: Metrics
- [x] Tests first: per-class accuracy, per-class F1 and macro-F1 equal scikit-learn's on random labels, single- and
  multi-label; a class absent from the split is left out; a class never predicted scores 0; accuracy, micro-F1, mAP and
  the chosen setting are the same as before.
- [x] Existing tests that must change: those that count the rows of `summary.csv` expect one more row per method. No
  other assertion changes.
- [x] Changes: `probes.py`, `evaluate.py`, `README.md`.
- [x] Verify: `.venv/bin/pytest -q` on the Mac, and on the server when it is reachable.

### Phase 2: Training (does not depend on Phase 1)
- [x] Check the server: GPU free, dataset, weights and finished run still there, same commit as the Mac.
- [x] Start the four runs (tmux `ema999-lora3`, then `ema999-queue`), one after the other: 3, 0, 6, 24 blocks. A run whose folder exists is
  not started.
- [ ] Verify: `config.json` of each run differs from the finished run only in EMA, LoRA blocks and output folder;
  the step 0 monitor values equal plain DINOv3's (kNN 43.71).

### Phase 3: Evaluation and write-up (needs Phases 1 and 2)
- [x] The same 6 classification and 6 segmentation tasks as the finished run, 12 bands and RGB only.
- [x] Rerun the probes of the baseline and the finished run from their cached features, to get the new metrics for them.
- [x] Verify: their old scores come out unchanged. Results document with macro-F1, per-class accuracy, mIoU and
  per-class IoU, with class names.

## Risks
- **The server's SSH port can change** (14464 to 14540 on 2026-12-24). Datasets, features and the finished run exist only there.
- **24 blocks may not fit in GPU memory** at batch 64. A smaller batch would change the comparison, so I would stop and ask.
- **Slower teacher:** 0.999 averages over about 1,000 of the 3,880 steps, 0.994 over about 170. The teacher lags more.
- **One seed per run:** differences of about 1.5 points or less are within noise. Rare classes have few tiles, so their
  per-class scores are noisy.

## Compute
The finished run (3 blocks) was expected to take about 34 minutes on this GPU. More blocks cost more backward time, which was
not measured; the first 100 steps of each run will show it.

## Decisions
- LoRA ablation at EMA 0.999 (user, 2026-12-24).
- Per-class accuracy is recall, as proposed in the approved plan.

## Progress log
- **Phase 3 (2026-12-26): done.** Results: [ema999-lora-blocks-ablation.md](../results/ema999-lora-blocks-ablation.md).
  104 of 108 old scores are unchanged. Four of the EMA 0.994 run differ (at most 1.2 points, m-so2sat) because of the other
  GPU: the code from before the metrics change gives the same new values there.
- **Phase 2 (2026-12-24): running.** The 3-block run started at 11:31 UTC. Its config differs from the finished run only in EMA
  and output folder, and its step 0 kNN is 43.71. The 0, 6 and 24-block runs are queued behind it
  (`results/logs/ema999-queue.log` on the server).
- **Phase 1 (2026-12-24): done.** On the same random data the old and new code give identical scores, sweeps and chosen
  settings for all four probe functions. Mac: 397 passed, 7 skipped. Server: 402 passed, 2 skipped, counting one
  MLflow test that needs git history and passed once the temporary test copy had it.
