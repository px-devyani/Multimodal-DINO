# 10-epoch finetuned model vs DINOv3 RGB on the Sentinel tasks

- **Date:** 2026-12-24
- **Plan:** [finetuned-vs-dino-sentinel-tasks.md](../plans/finetuned-vs-dino-sentinel-tasks.md)
- **Status:** done: 6 classification and 6 segmentation tasks (Phases 2 to 7).

## Conclusion
**After 10 epochs the finetuned model is not better than DINOv3 RGB overall.** It is clearly better on two tasks, both
classification, and clearly worse on three. The rest are within noise, or valid and test disagree.

| Task | Kind | Finetuned − baseline (test) | Verdict |
|---|---|---|---|
| TreeSatAI | classification | **+7.1 [+5.6, +8.4]** | better, from the extra bands; raw band averages do about as well |
| m-so2sat | classification | **+3.2 [+0.5, +5.9]** | better, but not from the extra bands; kNN shows no gain |
| m-eurosat | classification | +0.5 [−0.7, +1.8] | no clear difference |
| m-brick-kiln | classification | −0.2 [−0.8, +0.5] | no clear difference |
| benv2 | classification | **−0.7 [−1.2, −0.2]** | slightly worse |
| m-bigearthnet | classification | **−1.7 [−2.6, −0.8]** | worse; same source as benv2 |
| CloudSEN12 | segmentation | −0.0 [−1.1, +1.0] | no gain; valid is lower, −1.5 [−2.6, −0.3] |
| PASTIS-R | segmentation | −0.1 [−0.7, +0.5] | no clear difference; all scores are low |
| m-SA-crop-type | segmentation | −0.4 [−1.2, +0.4] | no clear difference |
| Burn Scars | segmentation | −0.5 [−3.4, +2.5] | no clear difference; few places, wide interval |
| Fields of the World | segmentation | **−1.0 [−1.3, −0.7]** | worse, on valid too |
| m-cashew-plant | segmentation | +0.4 | not reliable, not counted |

Points of accuracy or micro-F1 (linear probe) and of mIoU (linear head on patch tokens).

- **Segmentation: no gain on any task,** on valid or test. The patch features did not get better.
- **The RGB path got a little worse for dense tasks.** With the extra bands at 0, the finetuned model is clearly below the
  baseline on Fields of the World (both splits), on Burn Scars test (−2.6), and on PASTIS-R and CloudSEN12 valid (−0.8 each). It is
  clearly above it on none.
- **The extra bands do carry something, but mostly make up for that loss.** They add +2.1 on Burn Scars test and +0.7 on
  PASTIS-R valid, which brings the model back to the baseline and not above it. TreeSatAI is the only task where they lift
  it above.
- **What would have to change:** the RGB path would have to stay as good as it was, and the extra bands would have to add to it.
  One training run was tested, so this says nothing about other settings.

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

### CloudSEN12
Clouds and their shadows, 4 classes, 512 px tiles, all 12 bands, L2A. 1,623 / 107 / 195 places in train / valid / test. The
zero padding of the tiles is ignored
([data notes](../research/geobench2-s2-segmentation.md)).

| Features | All pixels | Boundary | Interior |
|---|---|---|---|
| Baseline | 65.5 / 64.8 | 38.5 / 38.0 | 71.7 / 71.3 |
| Finetuned | 64.0 / 64.8 | 37.7 / 37.9 | 70.1 / 71.1 |
| Finetuned, RGB only | 64.7 / 64.8 | 38.1 / 38.0 | 70.9 / 71.3 |

| Difference (points, 95% interval over places) | Valid | Test |
|---|---|---|
| Finetuned − baseline | **−1.5 [−2.6, −0.3]** | −0.0 [−1.1, +1.0] |
| RGB only − baseline | **−0.8 [−1.6, −0.1]** | −0.0 [−0.5, +0.5] |
| Extra bands (finetuned − RGB only) | −0.7 [−1.7, +0.4] | −0.0 [−1.1, +1.0] |

| Class (IoU, valid / test) | Baseline | Finetuned | Finetuned, RGB only |
|---|---|---|---|
| Clear | 84.7 / 84.8 | 84.3 / 85.0 | 84.2 / 84.6 |
| Thick cloud | 75.9 / 77.8 | 76.8 / 78.7 | 75.4 / 77.6 |
| Thin cloud | 47.8 / 43.6 | 43.5 / 44.1 | 46.4 / 44.5 |
| Cloud shadow | 53.4 / 53.0 | 51.5 / 51.3 | 52.7 / 52.6 |

- **The two splits do not agree on a loss,** so it is a warning and not a finding. They do agree that there is no gain.
- **Small shifts between the classes:** with the extra bands thick cloud is about 1 point higher on both splits and cloud
  shadow about 2 points lower. No intervals were computed for the classes.
- **The task needs a model:** the 12 raw band averages of each patch give 33.1 / 33.7, RGB alone 24.9 / 25.4.
- **The head's settings do not decide it.** Every feature set picked learning rate 0.01 and weight decay 0.01, a corner of the
  grid. With rates up to 0.1 and decay down to 0.001 each picks the same setting again.
- **Bright clouds saturate the fixed RGB scale** in about 20% of the pixels. The extra bands are not clipped, so they could
  have helped here, but they did not.

### Burn Scars
Burned ground, 2 classes, 512 px tiles of 30 m. Six bands (HLS), of which B8A, B11 and B12 are extra bands. 398 / 127 / 92
places in train / valid / test.

| Features | All pixels | Boundary | Interior |
|---|---|---|---|
| Baseline | 73.5 / 75.4 | 40.1 / 41.0 | 75.3 / 77.3 |
| Finetuned | 72.7 / 74.9 | 40.1 / 41.1 | 74.3 / 76.7 |
| Finetuned, RGB only | 73.2 / 72.8 | 40.0 / 40.3 | 74.9 / 74.4 |

| Difference (points, 95% interval over places) | Valid | Test |
|---|---|---|
| Finetuned − baseline | −0.8 [−2.8, +1.1] | −0.5 [−3.4, +2.5] |
| RGB only − baseline | −0.3 [−1.5, +0.9] | **−2.6 [−4.9, −0.4]** |
| Extra bands (finetuned − RGB only) | −0.5 [−2.3, +1.4] | **+2.1 [+0.5, +3.8]** |

- **The standard grid of head settings is too narrow here.** With a learning rate of 0.03 all three score higher, and the
  order on test stays the same: baseline 75.5 / 78.2, finetuned 75.1 / 77.8, RGB only 74.7 / 75.0 (one seed).
- **The six raw band averages of each patch give 74.5 / 75.3,** close to the models. Burned ground is mostly a matter of
  colour, so this task says little about the features.

### Fields of the World
Fields, their boundaries and the rest, 256 px tiles from 14 countries. Four bands, of which only B8 is an extra band. The first
of two dates is used. 1,992 / 716 / 1,103 places.

| Features | All pixels | Boundary | Interior |
|---|---|---|---|
| Baseline | 51.6 / 52.1 | 30.9 / 31.3 | 56.5 / 57.4 |
| Finetuned | 50.5 / 51.1 | 30.1 / 30.7 | 55.3 / 56.2 |
| Finetuned, RGB only | 50.6 / 51.3 | 30.3 / 30.8 | 55.4 / 56.5 |

| Difference (points, 95% interval over places) | Valid | Test |
|---|---|---|
| Finetuned − baseline | **−1.1 [−1.5, −0.7]** | **−1.0 [−1.3, −0.7]** |
| RGB only − baseline | **−1.0 [−1.3, −0.6]** | **−0.8 [−1.0, −0.5]** |
| Extra bands (finetuned − RGB only) | −0.1 [−0.4, +0.1] | **−0.2 [−0.4, −0.0]** |

- **The clearest result of the segmentation tasks:** a small loss on both splits, there without the extra band too.
- **Field boundaries are not found by any model** (IoU 0.3 to 0.4): they are thinner than a 16 px patch. The score is in
  effect that of background and field.
- The raw band averages give 33.2 / 34.0. Wider head settings give the same order.

### PASTIS-R
Crops in France, 19 classes, 128 px patches, one date per patch. B1 and B9 are missing. 1,455 / 482 / 496 places.

| Features | All pixels | Boundary | Interior |
|---|---|---|---|
| Baseline | 13.8 / 14.4 | 11.0 / 11.3 | 18.0 / 19.0 |
| Finetuned | 13.7 / 14.3 | 11.0 / 11.4 | 17.8 / 18.5 |
| Finetuned, RGB only | 13.0 / 13.9 | 10.2 / 11.0 | 17.6 / 18.3 |

| Difference (points, 95% interval over places) | Valid | Test |
|---|---|---|
| Finetuned − baseline | −0.1 [−0.7, +0.6] | −0.1 [−0.7, +0.5] |
| RGB only − baseline | **−0.8 [−1.4, −0.2]** | −0.5 [−1.1, +0.1] |
| Extra bands (finetuned − RGB only) | **+0.7 [+0.2, +1.3]** | +0.4 [−0.2, +1.0] |

- **All scores are low, as expected with this setup:** crops are told apart by how they change over the season, and only one
  date is used. A patch also has only 8 × 8 tokens, 160 m each. These numbers do not compare with published ones, which use
  the whole series.
- The raw band averages give 7.0 / 7.2. Wider head settings do not change the picture.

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
- **36 classification and 30 segmentation differences were tested,** so about three intervals can exclude 0 by chance.
- **"RGB only" is not a model trained on RGB.** It was finetuned with 12 bands and sees 3.
- **Missing bands:** m-so2sat has no B1 and B9, m-brick-kiln no B6 and B9. They are 0 for the finetuned model.
- On m-bigearthnet and in one run each of m-so2sat, m-brick-kiln the linear probe picked the highest learning rate of the
  grid for some seeds (m-bigearthnet: 2 of 9 runs).
- **Not comparable with published scores** on the GEO-Bench-2 segmentation tasks: the padding of CloudSEN12 is ignored, the
  2022 offset of Fields of the World is removed, and one date is used where the dataset has several
  ([data notes](../research/geobench2-s2-segmentation.md)).

Features: `features/gpu-fullprecision/<task>/`, probes: `results/phase2-10ep/` and `results/phase3-10ep/` on the GPU server (not in git). The
classification bootstrap script is not in the repository. Segmentation: `features/segmentation/<task>/`,
`results/phase4-10ep/` to `results/phase6-10ep/` (the last holds Phases 6 and 7), made with `diagnose_segmentation.py --features` and `compare_segmentation.py`.
