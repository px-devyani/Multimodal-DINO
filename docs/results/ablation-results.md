# Ablation results: finetuning choices on Sentinel-2 classification

- **Date:** 2026-12-18
- **Plan:** [multispectral-gain-diagnosis-ablations.md](../plans/multispectral-gain-diagnosis-ablations.md), Phase 5
- **Status:** in progress. Two of the eleven planned runs are here: A0 (the existing run) and A9 (no anchor
  loss). The other runs have not been trained.

## Result so far

**Turning the anchor loss off (A9) is better than keeping it (A0) on all eight numbers**, and it is the first
finetuned model that beats the original weights on a linear probe (m-so2sat, +2.5 points).

- **m-so2sat:** the largest change. A0 lost 4.3 points of kNN accuracy against the original weights; A9 gains
  1.4. The linear probe goes from −0.4 to +2.5.
- **m-bigearthnet:** A9 is 0.6 to 1.4 points above A0 on all four numbers, but still below the original
  weights on three of them (linear micro-F1 −0.7, linear mAP −1.7, kNN micro-F1 −0.3).
- **m-eurosat:** no difference between A0 and A9 (0.1 points or less).
- Without the anchor the RGB-only features move away from plain DINOv3: the anchor distance on the hold-out
  set ends at 0.247, against 0.004 with the anchor. This drift did not hurt on these three tasks.

This is one training seed per run and test sets of about 1,000 tiles, so differences under about 1.5 points
are within noise. Only the m-so2sat change is clearly larger than that.

## Runs

Both runs: ViT-L/16 SAT-493M weights, LoRA rank 16 in the first 3 blocks, RGB patch embedding frozen, no band
dropout, KoLeo 0.1, 2,000 steps, batch 16, seed 0, EMA teacher at step 2000 evaluated on 12 Sentinel-2 bands.

| Run | Change | Folder | Hold-out anchor distance at step 2000 |
|---|---|---|---|
| A0 | none (anchor weight 1.0) | `weights/finetuned/lora3-rgbfrozen-nodrop-anchor` | 0.004 |
| A9 | anchor weight 0 | `weights/finetuned/lora3-rgbfrozen-nodrop-noanchor` | 0.247 |

The baseline is the original weights on the RGB channels of the same preprocessing
(`dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff-fixedrgb`).

Other hold-out numbers at step 2000, A0 → A9: CLS loss 0.041 → 0.037, patch loss 0.183 → 0.167, KoLeo
0.104 → 0.103, effect of the extra bands on the teacher's features 0.492 → 0.489. With weight 0 the anchor
distance is still measured, without gradient. It rises steadily during A9: 0.003 at step 200, 0.101 at 600,
0.170 at 1000, 0.233 at 1600, 0.247 at 2000.

## Test scores (%)

Hyperparameters are chosen on the validation split. kNN is run once; the linear probe is run with seeds 0, 1
and 2 and shown as mean ± sample std. m-eurosat and m-so2sat are scored by accuracy, m-bigearthnet by micro-F1
at a 0.5 threshold and by mAP. Deltas are in points.

| Task | Method | Metric | Baseline | A0: anchor 1.0 | A9: anchor 0 | A9 − baseline | A9 − A0 |
|---|---|---|---|---|---|---|---|
| m-eurosat | kNN | accuracy | 87.40 | 88.40 | 88.50 | +1.10 | +0.10 |
| m-eurosat | linear | accuracy | 95.23 ± 0.21 | 95.07 ± 0.35 | 95.10 ± 0.30 | −0.13 | +0.03 |
| m-so2sat | kNN | accuracy | 46.15 | 41.89 | 47.57 | +1.42 | +5.68 |
| m-so2sat | linear | accuracy | 55.10 ± 0.81 | 54.73 ± 0.41 | 57.61 ± 0.70 | +2.50 | +2.87 |
| m-bigearthnet | kNN | micro-F1 | 64.32 | 62.63 | 63.98 | −0.34 | +1.35 |
| m-bigearthnet | kNN | mAP | 63.48 | 66.11 | 66.92 | +3.44 | +0.81 |
| m-bigearthnet | linear | micro-F1 | 64.65 ± 0.18 | 63.39 ± 0.22 | 63.99 ± 0.08 | −0.66 | +0.60 |
| m-bigearthnet | linear | mAP | 68.85 ± 0.22 | 66.37 ± 0.10 | 67.15 ± 0.01 | −1.70 | +0.78 |

The baseline and A0 numbers are the ones already reported in
[s2-baseline-vs-finetuned.md](s2-baseline-vs-finetuned.md); they were not re-run.

## Limits

- One training seed per run. The run-to-run spread of the finetuning itself is not known, so a repeat of A0
  or A9 with another seed is needed before the 0.6 to 1.4 point differences on m-bigearthnet can be trusted.
- No paired intervals (Phase 1 of the plan is not built). The ± is the spread over linear-probe seeds only,
  not over test tiles.
- Three tasks. m-brick-kiln and benv2 were not run for A9.
- m-so2sat lacks bands B1 and B9, which the model gets as zeros. Whether the anchor made the model more
  sensitive to missing bands (hypothesis H5) was not tested.
- The A9 features were extracted while `benchmarking/scripts/extract_features.py` and
  `benchmarking/features.py` had uncommitted changes from other work (a `--window` option). At the default
  size without a window, which is what was used, those changes do not alter the extraction path; this was
  read from the diff, not checked by re-extracting.

## Reproduce

```bash
python finetuning/scripts/train.py --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
    --out weights/finetuned/lora3-rgbfrozen-nodrop-noanchor --device mps --lora-blocks 3 --steps 2000 \
    --warmup 200 --eval-every 200 --save-every 200 --anchor-weight 0 --mlflow-experiment ablations

BD=~/dataset/geobench/classification_v1.0
TAG=lora3-rgbfrozen-nodrop-noanchor-teacher-step2000
python benchmarking/scripts/extract_features.py --task m-eurosat --benchmark-dir $BD \
    --adapter weights/finetuned/lora3-rgbfrozen-nodrop-noanchor
python benchmarking/scripts/evaluate.py --task m-eurosat --features features/m-eurosat/$TAG --seed 0
python benchmarking/scripts/evaluate.py --task m-eurosat --features features/m-eurosat/$TAG --seed 1 --skip-knn
python benchmarking/scripts/evaluate.py --task m-eurosat --features features/m-eurosat/$TAG --seed 2 --skip-knn
python benchmarking/scripts/compare_results.py \
    --baseline dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff-fixedrgb \
    --finetuned $TAG --reference lora3-rgbfrozen-nodrop-anchor-teacher-step2000 \
    --reference-name "A0: anchor 1.0" --tasks m-eurosat m-so2sat m-bigearthnet
```

For m-bigearthnet, add `--multilabel` to the three `evaluate.py` calls. Training took 50 minutes on MPS.

Since 2026-12-21 `--anchor-weight` defaults to 0. A0 was trained when the default was 1.0: to reproduce it,
use the command above with `--anchor-weight 1` and the A0 folder as `--out`.

MLflow: experiment `ablations`, run `lora3-rgbfrozen-nodrop-noanchor`. Logs:
`results/logs/train-lora3-rgbfrozen-nodrop-noanchor.log` and `results/logs/<task>-noanchor.log`. Weights,
features and results are not in git.
