# 10-epoch finetuned model vs DINOv3 RGB on the Sentinel tasks

- **Date:** 2026-12-24
- **Plan:** [finetuned-vs-dino-sentinel-tasks.md](../plans/finetuned-vs-dino-sentinel-tasks.md)
- **Status:** in progress. Done: classification (Phases 2 and 3), m-SA-crop-type and m-cashew-plant (Phase 4). Open:
  CloudSEN12, Burn Scars, Fields of the World, PASTIS-R.

## Result so far: classification
**The finetuned model is not better overall.** On the linear probe it is clearly better on two of six tasks, clearly
worse on two, and the same within noise on two.

- **TreeSatAI:** +7.1 linear, +10.0 kNN (micro-F1), and here the gain does come from the extra bands. But the tiles have
  only 6 x 6 real pixels, and the 12 raw band averages without any model do about as well
  ([below](#treesatai-the-gain-is-spectral)).
- **m-so2sat:** linear probe +3.2 points. kNN shows no gain (−1.0, within noise).
- **m-bigearthnet and benv2:** the linear probe is lower, −1.7 and −0.7 micro-F1, −3.1 and −1.0 mAP. These two share a
  source and are not independent evidence.
- **m-eurosat, m-brick-kiln:** no clear difference.
- **On the other five tasks the extra bands add almost nothing.** With them set to 0 the linear probe is the same (differences
  −0.3 to +1.1, every interval includes 0). The m-so2sat gain is there without them too (+3.5), so it comes from the
  finetuning of the RGB path, not from the bands. On m-so2sat the bands lower kNN by 4.0 points.

## Result so far: segmentation
**No gain on m-SA-crop-type:** −0.6 mIoU points on valid and −0.4 on test, both within noise. The extra bands add nothing
(−0.2 / +0.2). The patch features are not clearly worse than before the finetuning, but nothing suggests they are better
([below](#segmentation)).

## Models

| | Weights | Input |
|---|---|---|
| Baseline | `dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth`, unchanged | RGB, fixed scale |
| Finetuned | `lora3-rgbfrozen-nodrop-noanchor-cuda-10ep`, EMA teacher, step 3880 | the same RGB + 9 extra bands |
| Finetuned, RGB only | the same | the same RGB, extra bands 0 |

## Test scores (%)
Settings chosen on valid. kNN once; linear probe as the mean of seeds 0, 1, 2 (sample std over seeds at most 0.81).

| Task | Method | Metric | Baseline | Finetuned | Finetuned, RGB only |
|---|---|---|---|---|---|
| m-eurosat | kNN | accuracy | 87.40 | 88.90 | 87.60 |
| m-eurosat | linear | accuracy | 95.23 | 95.77 | 94.67 |
| m-brick-kiln | kNN | accuracy | 93.59 | 94.89 | 94.29 |
| m-brick-kiln | linear | accuracy | 97.67 | 97.50 | 97.37 |
| m-so2sat | kNN | accuracy | 46.04 | 45.03 | 48.99 |
| m-so2sat | linear | accuracy | 55.10 | **58.28** | **58.55** |
| m-bigearthnet | kNN | micro-F1 | 64.32 | 63.70 | 63.00 |
| m-bigearthnet | kNN | mAP | 63.50 | 62.73 | 64.87 |
| m-bigearthnet | linear | micro-F1 | **64.65** | 62.98 | 63.13 |
| m-bigearthnet | linear | mAP | 68.85 | 65.79 | 65.68 |
| benv2 | kNN | micro-F1 | 71.31 | 70.94 | 70.38 |
| benv2 | kNN | mAP | 63.67 | 62.38 | 63.88 |
| benv2 | linear | micro-F1 | **73.16** | 72.49 | 72.51 |
| benv2 | linear | mAP | 66.31 | 65.33 | 65.15 |
| TreeSatAI | kNN | micro-F1 | 31.12 | **41.07** | 32.54 |
| TreeSatAI | kNN | mAP | 18.63 | 23.21 | 18.92 |
| TreeSatAI | linear | micro-F1 | 41.21 | **48.26** | 40.53 |
| TreeSatAI | linear | mAP | 23.87 | 28.30 | 23.37 |

## Differences with 95% intervals
In points, accuracy or micro-F1. Paired bootstrap over the test tiles (2,000 resamples), averaged over the probe seeds.
Bold: the interval does not include 0. mAP was not bootstrapped.

| Task | Method | Finetuned − baseline | RGB only − baseline | Extra bands (finetuned − RGB only) |
|---|---|---|---|---|
| m-eurosat | kNN | +1.5 [−0.9, +4.0] | +0.2 [−1.9, +2.4] | +1.3 [−0.9, +3.6] |
| m-eurosat | linear | +0.5 [−0.7, +1.8] | −0.6 [−1.9, +0.8] | +1.1 [−0.1, +2.3] |
| m-brick-kiln | kNN | +1.3 [−0.2, +2.9] | +0.7 [−0.7, +2.0] | +0.6 [−0.9, +2.0] |
| m-brick-kiln | linear | −0.2 [−0.8, +0.5] | −0.3 [−1.0, +0.4] | +0.1 [−0.5, +0.7] |
| m-so2sat | kNN | −1.0 [−4.4, +2.4] | +2.9 [−0.4, +6.2] | **−4.0 [−7.1, −0.8]** |
| m-so2sat | linear | **+3.2 [+0.5, +5.9]** | **+3.5 [+1.1, +6.0]** | −0.3 [−2.9, +2.3] |
| m-bigearthnet | kNN | −0.6 [−1.9, +0.6] | **−1.3 [−2.6, −0.1]** | +0.7 [−0.6, +2.0] |
| m-bigearthnet | linear | **−1.7 [−2.6, −0.8]** | **−1.5 [−2.5, −0.6]** | −0.2 [−1.1, +0.9] |
| benv2 | kNN | −0.4 [−0.9, +0.1] | **−0.9 [−1.4, −0.5]** | **+0.6 [+0.1, +1.0]** |
| benv2 | linear | **−0.7 [−1.2, −0.2]** | **−0.7 [−1.1, −0.2]** | 0.0 [−0.5, +0.5] |
| TreeSatAI | kNN | **+10.0 [+8.2, +11.7]** | +1.4 [−0.1, +3.1] | **+8.5 [+6.8, +10.3]** |
| TreeSatAI | linear | **+7.1 [+5.6, +8.4]** | −0.7 [−1.9, +0.5] | **+7.7 [+6.2, +9.3]** |

## TreeSatAI: the gain is spectral
Each tile covers 60 m, which is 6 x 6 Sentinel-2 pixels enlarged to 304 x 304, so there is almost no image to look at.
As a reference, the same probes on each tile's mean value per band (z-scored on train), without any model:

| Input | kNN micro-F1 | kNN mAP | Linear micro-F1 | Linear mAP |
|---|---|---|---|---|
| Baseline (DINOv3, RGB) | 31.1 | 18.6 | 41.2 | 23.9 |
| Finetuned, 12 bands | 41.1 | 23.2 | 48.3 | 28.3 |
| Raw means, 3 RGB bands | 28.9 | 17.3 | 17.8 | 20.7 |
| Raw means, 12 bands | 45.3 | 27.3 | 43.8 | 28.6 |

- **The finetuned model does pass on information from the extra bands** that RGB does not have.
- **It does not add to that information:** 12 numbers per tile are better with kNN and equal in linear mAP. Only the
  linear micro-F1 is higher with the model.
- **All scores are low.** Always predicting the four most common classes gives 40.1 micro-F1, close to the baseline's
  41.2. mAP is the more telling number here.
- **The gain is not a learning-rate effect.** The baseline's probe picked the highest rate of the grid (1.0). With rates up
  to 20 the result is the same: finetuned 48.3, baseline 40.2, RGB only 39.6. The raw-mean linear rows use that wider
  grid.

The data as checked on the whole file: 4,000 / 1,000 / 2,000 tiles (the paper says 20,000 / 4,000 / 4,000), 12 bands,
reflectance x 10,000, L2A judging by the brightness of B9. Two tiles are empty, one in train and one in
valid; they are kept. The nearest train tile is at least 259 m from any test tile.

## Segmentation
A linear head on frozen patch tokens, mean of three seeds. Settings are picked on 20% of the train places. mIoU in %,
valid / test.

### m-SA-crop-type
1,494 / 250 / 264 places in train / valid / test, 9 crop classes, all 12 bands.

| Features | All pixels | Boundary | Interior |
|---|---|---|---|
| Baseline | 35.2 / 31.9 | 29.4 / 26.0 | 37.9 / 34.7 |
| Finetuned | 34.6 / 31.6 | 29.0 / 25.8 | 37.2 / 34.2 |
| Finetuned, RGB only | 34.8 / 31.4 | 29.2 / 25.8 | 37.4 / 33.9 |

| Difference (points, 95% interval over places) | Valid | Test |
|---|---|---|
| Finetuned − baseline | −0.6 [−1.4, +0.2] | −0.4 [−1.2, +0.4] |
| RGB only − baseline | −0.4 [−1.2, +0.3] | −0.6 [−1.2, +0.0] |
| Extra bands (finetuned − RGB only) | −0.2 [−0.8, +0.5] | +0.2 [−0.5, +0.8] |

- **Did the finetuning hurt the patch features?** `erank_patch` fell from 818 to 776. All four differences to the baseline
  are negative but small, and each interval includes 0. A loss of more than about 1.4 points is unlikely, and so is a
  gain of more than about 0.4. The one interval that excludes 0 is RGB only on interior test pixels, −0.7 [−1.5, −0.0].
- **The extra bands hold information this model does not use.** Joining Panopticon to the same DINOv3 tokens gave +2.3 / +2.5
  points on the same tiles, most of it from the bands
  (`dino-panopticon-feature-diagnosis.md`, branch `panopticon-fusion`).
- **This task needs a model, unlike TreeSatAI:** the 12 raw band averages of each patch give 15.0 / 15.0, RGB alone 4.9 / 6.1.
- **The baseline reproduces the earlier run** (35.1 / 31.9).
- **The head's settings do not decide it.** Every feature set picked the corner of the grid (learning rate 0.01, weight decay
  1.0). With rates up to 0.3 and decay up to 10 each picks the same setting again.

### m-cashew-plant: not reliable
Both test places are also in the training tiles, on the same dates, and only two places are tested. B8A is a copy of B8 in
the files, so the finetuned model gets 0 for it. Kept out of the conclusions.

| Features | All pixels | Boundary | Interior |
|---|---|---|---|
| Baseline | 34.2 / 24.9 | 25.1 / 19.8 | 52.4 / 40.9 |
| Finetuned | 34.1 / 25.3 | 25.1 / 20.4 | 51.9 / 42.0 |
| Finetuned, RGB only | 33.9 / 25.1 | 24.9 / 20.4 | 51.6 / 40.1 |

Finetuned − baseline: −0.2 [−1.0, +0.6] on valid (16 places), +0.4 on test (no interval from 2 places).

## Compared with the 2,000-step run A9
A9 is from [ablation-results.md](ablation-results.md). It also used batch 16 instead of 64, so this is not a test of
training length alone.

| Task | Metric | A9 kNN | 10 epochs kNN | A9 linear | 10 epochs linear |
|---|---|---|---|---|---|
| m-eurosat | accuracy | 88.50 | 88.90 | 95.10 | 95.77 |
| m-so2sat | accuracy | 47.57 | 45.03 | 57.61 | 58.28 |
| m-bigearthnet | micro-F1 | 63.98 | 63.70 | 63.99 | 62.98 |
| m-bigearthnet | mAP | 66.92 | 62.73 | 67.15 | 65.79 |

No clear benefit from the longer run, and lower scores on m-bigearthnet.

## The monitor's kNN looked better than the test result
During training `monitor/knn_val_acc` (m-so2sat, valid, CLS token, k = 20) rose from 43.7 to 47.3. The same kNN on test
is 45.3 for the baseline and 44.8 for the finetuned model. At k = 50 valid shows no gain either (44.5 and 44.5). A gain
of 3.6 points on 986 tiles at one k was not reliable.

The benchmark's kNN also uses other features than the monitor: the CLS token joined with the mean patch token.

## How to read the numbers
- **The baseline reproduces the earlier scores** within 0.11 points (m-so2sat kNN 46.04, before 46.15).
- **One training run.** The intervals cover the test tiles, not another training seed.
- **36 classification differences were tested,** so one or two intervals can exclude 0 by chance.
- **"RGB only" is not a model trained on RGB.** It was finetuned with 12 bands and sees 3.
- **Missing bands:** m-so2sat has no B1 and B9, m-brick-kiln no B6 and B9. They are 0 for the finetuned model.
- On m-bigearthnet and in one run each of m-so2sat, m-brick-kiln the linear probe picked the highest learning rate of the
  grid for some seeds (m-bigearthnet: 2 of 9 runs).

Features: `features/gpu-fullprecision/<task>/`, probes: `results/phase2-10ep/` and `results/phase3-10ep/` on the GPU server (not in git). The
classification bootstrap script is not in the repository. Segmentation: `features/segmentation/<task>/`,
`results/phase4-10ep/`, made with `diagnose_segmentation.py --features` and `compare_segmentation.py`.
