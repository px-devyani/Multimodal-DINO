# ResNet-50 alone on the Sentinel-2 classification tasks

- **Date:** 2026-12-28
- **Plan:** [resnet50-stage-features.md](../plans/resnet50-stage-features.md)
- **Question:** how good is a frozen Sentinel-2 ResNet-50 alone, and are its middle stages better than its last layer?
- **Status:** complete for m-eurosat, m-brick-kiln, m-so2sat, m-bigearthnet and benv2, alone and merged with DINOv3.

## Result

1. **The last layer alone is not the best choice.** Stages 2 to 4 joined beat it on all five tasks, by 1.0 to 3.4 points of accuracy or
   micro-F1. Stage 3 alone beats it clearly on m-eurosat (+1.5) and m-so2sat (+4.5); on the other three it is within 1 point.
2. **Alone, the ResNet is behind DINOv3 on four of five tasks**, although it sees all bands and DINOv3 only RGB. With stages 2 to 4:
   m-so2sat −8.0, m-brick-kiln −5.1, m-bigearthnet −2.7 micro-F1 (−5.7 mAP), benv2 −1.5 (−2.8 mAP). On m-eurosat the two are level (+0.5).
3. **Part of the gap on m-so2sat and m-brick-kiln comes from missing bands, not from the ResNet.** Setting the same bands to 0 on
   m-eurosat costs 3 to 6 points (see below). These two tasks do not show what the ResNet can do.

## Model and input

ResNet-50, DINO on SSL4EO-S12 (Sentinel-2 L1C, 13 bands), frozen: `resnet50_sentinel2_all_dino-d6c330e9.pth`. Input: reflectance in 0..1,
224 px, bands a task lacks set to 0. Each stage's output is averaged over the image; stage 4 is the last layer. DINOv3 is ViT-L/16 SAT-493M
on RGB, Panopticon a ViT-B/14 on all bands.

## Test scores, linear probe (%)

Standardised features, seeds 0, 1, 2, mean ± sample std, learning rate chosen on valid. **Bold:** the ResNet set that is best on *valid*.
DINOv3 and Panopticon are the scores of [panopticon-dinov3-fusion.md](panopticon-dinov3-fusion.md).

| Task | Metric | Stage 1 | Stage 2 | Stage 3 | Stage 4 (last) | Stages 2–4 | DINOv3 RGB | Panopticon |
|---|---|---|---|---|---|---|---|---|
| m-eurosat | accuracy | 93.83 ± 0.06 | 95.60 ± 0.10 | **96.13 ± 0.21** | 94.63 ± 0.57 | 96.13 ± 0.35 | 95.67 ± 0.25 | 97.93 ± 0.15 |
| m-brick-kiln | accuracy | 90.66 ± 0.12 | 91.32 ± 0.42 | 91.32 ± 0.25 | 91.39 ± 0.53 | **92.62 ± 0.12** | 97.73 ± 0.06 | 96.30 ± 0.10 |
| m-so2sat | accuracy | **49.05 ± 0.33** | 47.70 ± 0.51 | 48.58 ± 0.73 | 44.05 ± 0.51 | 47.40 ± 0.52 | 55.41 ± 0.41 | 64.67 ± 0.71 |
| m-bigearthnet | micro-F1 | 58.66 ± 0.33 | 60.18 ± 0.16 | 60.96 ± 0.19 | 61.74 ± 0.37 | **62.85 ± 0.19** | 65.56 ± 0.14 | 66.09 ± 0.18 |
| m-bigearthnet | mAP | 57.82 ± 0.06 | 58.94 ± 0.93 | 62.83 ± 1.21 | 61.94 ± 1.17 | **64.85 ± 0.35** | 70.54 ± 0.51 | 69.64 ± 0.19 |
| benv2 | micro-F1 | 69.18 ± 0.13 | 70.55 ± 0.09 | 71.75 ± 0.13 | 71.40 ± 0.15 | **72.39 ± 0.12** | 73.91 ± 0.19 | 74.80 ± 0.17 |
| benv2 | mAP | 60.23 ± 0.27 | 62.08 ± 0.64 | 64.01 ± 0.22 | 62.94 ± 0.15 | **65.09 ± 0.60** | 67.90 ± 0.48 | 67.52 ± 0.15 |

On m-so2sat, stages 1, 2, 3 and 2–4 are within 0.6 points of each other on valid, so "stage 1 is best" is not a finding there.

## Test scores, kNN (%)

Standardised features, k chosen on valid, one run.

| Task | Metric | Stage 1 | Stage 2 | Stage 3 | Stage 4 (last) | Stages 2–4 | DINOv3 RGB | Panopticon |
|---|---|---|---|---|---|---|---|---|
| m-eurosat | accuracy | 89.60 | 92.60 | 94.50 | 93.00 | 94.70 | 89.80 | 96.20 |
| m-brick-kiln | accuracy | 89.09 | 89.29 | 90.09 | 88.69 | 88.49 | 94.69 | 96.10 |
| m-so2sat | accuracy | 33.37 | 38.54 | 37.32 | 36.00 | 38.03 | 50.10 | 62.27 |
| m-bigearthnet | mAP | 59.72 | 62.67 | 64.72 | 62.73 | 65.19 | 67.85 | 68.92 |
| benv2 | mAP | 58.28 | 59.45 | 62.57 | 60.10 | 60.66 | 64.44 | 64.48 |

## What missing bands cost

m-eurosat has all 13 bands, so the bands another task lacks can be set to 0 there and nothing else changes. Test accuracy, 3 seeds:

| Bands set to 0 on m-eurosat | Stage 3 | Stage 4 | Stages 2–4 |
|---|---|---|---|
| none | 96.13 ± 0.21 | 94.63 ± 0.57 | 96.13 ± 0.35 |
| B10 (as m-bigearthnet, benv2) | 96.27 ± 0.15 | 94.80 ± 0.00 | 95.80 ± 0.44 |
| B1, B9, B10 (as m-so2sat) | 92.00 ± 0.30 | 91.77 ± 0.25 | 92.63 ± 0.25 |
| B6, B9, B10 (as m-brick-kiln) | 91.10 ± 0.40 | 89.63 ± 0.15 | 90.57 ± 0.15 |

A missing B10 costs nothing. The other two patterns cost 2.9 to 5.6 points: partly the lost information, partly values the model never saw. The
test does not separate the two, and the cost on m-so2sat and m-brick-kiln themselves may differ.

## Merged with DINOv3

DINOv3 (RGB) and the ResNet (all bands) side by side: 2048 + 3584 = 5632 numbers per tile, each z-scored on the train split, one linear probe.

1. **Merging helps on m-eurosat, m-bigearthnet and benv2**, by 1.0 to 1.7 points over the better single model. The intervals exclude 0.
2. **It does nothing on m-brick-kiln**, where DINOv3 is already at 97.7.
3. **m-so2sat is not settled.** The linear probe gains 4.5 points; the ridge probe gains 1.5 on valid and loses 1.7 on test, both within
   the noise. The usual linear probe scores DINOv3 alone 2.3 points below the ridge probe there, so part of its gain may come from the probe.
4. **The ResNet is not a better partner than Panopticon.** DINOv3 + Panopticon is ahead on m-so2sat (+4.9) and slightly ahead in micro-F1 on
   the BigEarthNet tasks. On m-eurosat Panopticon alone beats DINOv3 + ResNet.
5. **The ResNet's gain is not only extra bands.** Added to Panopticon, which already sees every band, it still gives +1.1 micro-F1
   (+1.7 mAP) on m-bigearthnet and +0.6 (+1.1) on benv2, and nothing on the other three tasks. Whether that is convolution or simply a second model needs the
   ViT-S/16 with the same pretraining.

Linear probe, test, %, 3 seeds. "Gain" is DINOv3 + stages 2–4 minus the better of the two alone.

| Task | Metric | DINOv3 | ResNet 2–4 | DINOv3 + last layer | DINOv3 + ResNet 2–4 | Gain | DINOv3 + Panopticon | Panopticon | Panopticon + ResNet 2–4 |
|---|---|---|---|---|---|---|---|---|---|
| m-eurosat | accuracy | 95.67 ± 0.25 | 96.13 ± 0.35 | 96.70 ± 0.44 | 97.10 ± 0.56 | +0.97 | 97.40 ± 0.17 | 97.93 ± 0.15 | 97.83 ± 0.15 |
| m-brick-kiln | accuracy | 97.73 ± 0.06 | 92.62 ± 0.12 | 97.53 ± 0.06 | 97.47 ± 0.06 | -0.27 | 97.43 ± 0.23 | 96.30 ± 0.10 | 96.17 ± 0.15 |
| m-so2sat | accuracy | 55.41 ± 0.41 | 47.40 ± 0.52 | 59.77 ± 1.58 | 59.94 ± 0.47 | +4.53 | 64.81 ± 0.54 | 64.67 ± 0.71 | 63.86 ± 0.31 |
| m-bigearthnet | micro-F1 | 65.56 ± 0.14 | 62.85 ± 0.19 | 66.82 ± 0.11 | 67.21 ± 0.36 | +1.65 | 68.11 ± 0.17 | 66.09 ± 0.18 | 67.22 ± 0.32 |
| m-bigearthnet | mAP | 70.54 ± 0.51 | 64.85 ± 0.35 | 71.85 ± 0.19 | 72.20 ± 0.30 | +1.65 | 72.79 ± 0.20 | 69.64 ± 0.19 | 71.30 ± 0.21 |
| benv2 | micro-F1 | 73.91 ± 0.19 | 72.39 ± 0.12 | 75.06 ± 0.15 | 75.29 ± 0.04 | +1.38 | 75.77 ± 0.08 | 74.80 ± 0.17 | 75.42 ± 0.16 |
| benv2 | mAP | 67.90 ± 0.48 | 65.09 ± 0.60 | 69.02 ± 0.27 | 69.26 ± 0.14 | +1.36 | 68.95 ± 0.05 | 67.52 ± 0.15 | 68.57 ± 0.48 |

Ridge probe (`diagnose_features.py`): joined minus DINOv3 in points, with 95% paired bootstrap intervals over tiles, and who is right.
Accuracy, or mAP for the last two tasks.

| Task | valid | test | Only DINOv3 right (test) | Only ResNet right (test) |
|---|---|---|---|---|
| m-eurosat | **+1.6 [+0.6, +2.6]** | **+1.4 [+0.4, +2.4]** | 2.2% | 1.9% |
| m-brick-kiln | +0.1 [−0.3, +0.5] | +0.3 [−0.2, +0.8] | 4.9% | 0.9% |
| m-so2sat | +1.5 [−1.6, +4.4] | −1.7 [−5.0, +1.4] | 19.6% | 12.9% |
| m-bigearthnet | **+3.2 [+2.2, +4.1]** | **+2.7 [+1.7, +3.5]** | 14.8% | 14.7% |
| benv2 | **+1.5 [+0.8, +2.1]** | **+2.2 [+1.3, +4.1]** | 11.7% | 11.2% |

Merging helps where the ResNet is right about as often as DINOv3 on the cases they disagree on.

## Limits

- One ResNet-50 and one pretraining. This does not compare ResNets with ViTs: size, pretraining data and bands all differ.
- The weights saw L1C images; m-so2sat, m-bigearthnet and benv2 are L2A. m-eurosat, where the ResNet does best, is L1C. Not tested further.
- Stages 2–4 joined have 3584 numbers against 2048 for the last layer; part of their gain may be width.
- The std covers the probe's seed only, not the choice of test tiles (about ±1 to 1.5 points on 1,000 tiles).
- The chosen learning rate was the largest of the grid (1.0) for stage 1 on m-so2sat, m-bigearthnet and benv2, and for some single seeds of
  stages 1, 2 and 2–4. Rates up to 10 were tried with seed 0 for stage 1 (four tasks) and stage 2 (m-so2sat, m-bigearthnet): the choice stayed at 1
  or moved to 2, and no conclusion changes.

## Commands

```bash
.venv/bin/python benchmarking/scripts/extract_features.py --task m-eurosat --resnet50
.venv/bin/python benchmarking/scripts/evaluate.py --task m-eurosat --standardise \
    --features features/m-eurosat/resnet50_ssl4eo_dino-allbands-stage234
```
Merged: add `--features-b features/m-eurosat/dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff-fixedrgb`.

The missing-band test was a one-off script, not in the repository.
