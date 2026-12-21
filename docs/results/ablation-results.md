# Ablation results: finetuning choices on Sentinel-2 classification

- **Date:** 2026-12-18
- **Plan:** [multispectral-gain-diagnosis-ablations.md](../plans/multispectral-gain-diagnosis-ablations.md), Phase 5
- **Status:** in progress. Two of the eleven planned runs are here: A0 (the existing run) and A9 (no anchor
  loss). The other runs have not been trained. One extra run outside the plan, P8 (patch size 8 and trainable
  RGB patch embedding), was added on 2026-12-21.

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

## Extra run P8: patch size 8 and trainable RGB patch embedding, no anchor (2026-12-21)

Not one of the eleven planned runs. Plan:
[finetuning-patch8-rgb-unfrozen-noanchor.md](../plans/finetuning-patch8-rgb-unfrozen-noanchor.md).

**P8 is not better than A9, and on m-so2sat and m-bigearthnet it is worse.**

- **m-eurosat:** no difference (kNN +0.3, linear +0.2 against A9; within noise).
- **m-so2sat:** kNN 5.0 points below A9 and 3.6 below the original weights; linear probe 1.9 below A9 and
  0.7 above the original weights (within the seed spread).
- **m-bigearthnet:** below A9 on all four numbers (1.1 to 3.2 points) and below the original weights on three
  (linear mAP −3.8).

P8 differs from A9 in three ways at once, so the cause cannot be read from this run:

1. Patch size 8 for RGB and the extra bands (A9: 16). The 8 px RGB kernel starts as the pretrained kernel
   with each 2 × 2 block summed, so at step 0 the model equals plain DINOv3 on the tile enlarged 2× by nearest
   neighbour. It was trained on 128 px tiles (16 × 16 tokens) and evaluated at 224 px (28 × 28 tokens).
2. The RGB patch-embedding kernel and bias train (A9: frozen).
3. Each batch of 16 ran in four passes of 4 tiles with the gradients added (`--micro-batch 4`), because one
   pass does not fit in 16 GB. The tiles, masks and update per step are as for one pass, except that KoLeo
   (weight 0.1) compares 4 tiles, not 16.

Everything else is as A9. Folder `weights/finetuned/lora3-rgbtrain-patch8-nodrop-noanchor`, 1,082,368 trainable
values. Hold-out at step 2000, A9 → P8 (the token grids differ, so not like for like): CLS loss 0.037 → 0.034,
patch loss 0.167 → 0.164, KoLeo 0.103 → 0.052, anchor distance 0.247 → 0.276, effect of the extra bands on the
teacher's features 0.489 → 0.153. The extra bands change P8's features about a third as much as A9's; why was
not investigated.

| Task | Method | Metric | Baseline | A0: anchor 1.0 | A9: anchor 0 | P8 | P8 − baseline | P8 − A9 |
|---|---|---|---|---|---|---|---|---|
| m-eurosat | kNN | accuracy | 87.40 | 88.40 | 88.50 | 88.80 | +1.40 | +0.30 |
| m-eurosat | linear | accuracy | 95.23 ± 0.21 | 95.07 ± 0.35 | 95.10 ± 0.30 | 95.27 ± 0.25 | +0.03 | +0.17 |
| m-so2sat | kNN | accuracy | 46.15 | 41.89 | 47.57 | 42.60 | −3.55 | −4.97 |
| m-so2sat | linear | accuracy | 55.10 ± 0.81 | 54.73 ± 0.41 | 57.61 ± 0.70 | 55.75 ± 0.94 | +0.65 | −1.86 |
| m-bigearthnet | kNN | micro-F1 | 64.32 | 62.63 | 63.98 | 62.57 | −1.75 | −1.41 |
| m-bigearthnet | kNN | mAP | 63.48 | 66.11 | 66.92 | 63.68 | +0.20 | −3.24 |
| m-bigearthnet | linear | micro-F1 | 64.65 ± 0.18 | 63.39 ± 0.22 | 63.99 ± 0.08 | 62.92 ± 0.41 | −1.73 | −1.07 |
| m-bigearthnet | linear | mAP | 68.85 ± 0.22 | 66.37 ± 0.10 | 67.15 ± 0.01 | 65.01 ± 0.20 | −3.84 | −2.14 |

Same probes, seeds and protocol as the table below; the baseline, A0 and A9 numbers are the ones already
reported, not re-run.

Limits specific to P8:

- One training seed, as for the other runs; differences under about 1.5 points are within noise.
- The m-bigearthnet linear probe picks learning rate 1.0, the top of the grid, on all three seeds; a wider
  grid was not tried.
- The baseline and A9 see 196 tokens per tile at evaluation, P8 sees 784. P8 at a smaller evaluation size
  (112 px gives the 196 tokens) was not run.
- The Mac slept for about 36 minutes during training (steps 1190 to 1200); the process continued by itself.

Reproduce: the training command is in the plan; evaluation is the block under "Reproduce" below with
`--adapter weights/finetuned/lora3-rgbtrain-patch8-nodrop-noanchor` and
`TAG=lora3-rgbtrain-patch8-nodrop-noanchor-teacher-step2000`. Extraction took 13 minutes for m-eurosat, 126 for
m-so2sat and 78 for m-bigearthnet on MPS. Logs: `results/logs/train-lora3-rgbtrain-patch8-nodrop-noanchor.log`
and `results/logs/<task>-patch8.log`.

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
