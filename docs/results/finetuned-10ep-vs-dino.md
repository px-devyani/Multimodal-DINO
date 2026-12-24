# 10-epoch finetuned model vs DINOv3 RGB on the Sentinel tasks

- **Date:** 2026-12-24
- **Plan:** [finetuned-vs-dino-sentinel-tasks.md](../plans/finetuned-vs-dino-sentinel-tasks.md)
- **Status:** in progress. Done: five classification tasks (Phase 2). Open: TreeSatAI and segmentation.

## Result so far: classification
**The finetuned model is not better overall.** It is clearly better on one of five tasks, clearly worse on two, and the
same within noise on two.

- **m-so2sat:** linear probe +3.2 points. kNN shows no gain (−1.0, within noise).
- **m-bigearthnet and benv2:** the linear probe is lower, −1.7 and −0.7 micro-F1, −3.1 and −1.0 mAP. These two share a
  source and are not independent evidence.
- **m-eurosat, m-brick-kiln:** no clear difference.
- **The extra bands add almost nothing.** With them set to 0 the linear probe is the same on all five tasks (differences
  −0.3 to +1.1, every interval includes 0). The m-so2sat gain is there without them too (+3.5), so it comes from the
  finetuning of the RGB path, not from the bands. On m-so2sat the bands lower kNN by 4.0 points.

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
- **30 differences were tested,** so one or two intervals can exclude 0 by chance.
- **"RGB only" is not a model trained on RGB.** It was finetuned with 12 bands and sees 3.
- **Missing bands:** m-so2sat has no B1 and B9, m-brick-kiln no B6 and B9. They are 0 for the finetuned model.
- On m-bigearthnet and in one run each of m-so2sat, m-brick-kiln the linear probe picked the highest learning rate of the
  grid for some seeds (m-bigearthnet: 2 of 9 runs).

Features: `features/gpu-fullprecision/<task>/`, probes: `results/phase2-10ep/` on the GPU server (not in git). The
bootstrap script is not in the repository.
