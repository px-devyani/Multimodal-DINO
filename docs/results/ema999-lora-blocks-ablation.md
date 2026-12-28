# EMA 0.999 and the number of LoRA blocks (0, 3, 6, 24)

- **Date:** 2026-12-26
- **Plan:** [ema999-lora-blocks-ablation.md](../plans/ema999-lora-blocks-ablation.md)
- **Status:** done: 6 classification and 6 segmentation tasks. One training run per setting.

## Conclusion
- **Best overall: EMA 0.999 with LoRA on 3 blocks.** It averages 69.3 on classification (accuracy or mAP; DINOv3 67.8) and
  44.3 mIoU on segmentation (DINOv3 43.9). The lead is small: on segmentation it is practically tied with 0 blocks, and each
  setting was trained only once.
- **EMA 0.999 looks better than 0.994** (3 blocks, 12 bands). It is higher on both splits of CloudSEN12 and Fields of the World, with
  intervals that exclude 0, and higher on test on m-bigearthnet (+2.3 mAP) and benv2 (+1.7 mAP). No task is clearly worse.
- **The number of LoRA blocks makes no clear difference.** 3 blocks has the best average, but most gaps are below the
  1.5 points the plan counts as noise. 0 blocks, where only the extra-band patch embedding trains, comes close.
- **Compared with DINOv3 RGB, the 3-block run is clearly better on two tasks,** m-so2sat (+4.0 accuracy) and TreeSatAI (+4.7 mAP).
  On Fields of the World it is slightly worse (−0.4 mIoU). On CloudSEN12 it is better on test (+1.2) but not on valid (−0.4).
- **On TreeSatAI the gain comes from the extra bands:** with them at 0 it disappears (24.0 mAP against 23.9 for DINOv3).
  On m-so2sat about half of it remains without them.

## Models
Column names give the EMA value and the number of LoRA blocks. "DINOv3" is the unchanged SAT-493M ViT-L/16 on RGB. The
others are the EMA teachers at step 3880 on RGB + 9 extra bands: `lora3-rgbfrozen-nodrop-noanchor-cuda-10ep` (0.994) and
`lora<N>-rgbfrozen-nodrop-noanchor-ema999-cuda-10ep`.

**Bold in the score tables is the highest score in the row** (all of them if equal after rounding). It does not mean the
difference is significant. In the table of differences, bold means that the interval does not include 0.

## Classification, test (%)
Linear probe, mean of seeds 0, 1, 2. Settings chosen on valid.

| Task | Metric | DINOv3 | 0.994, 3 | 0.999, 0 | 0.999, 3 | 0.999, 6 | 0.999, 24 |
|---|---|---|---|---|---|---|---|
| m-eurosat | accuracy | 95.2 | **95.8** | 95.4 | 95.5 | 94.9 | **95.8** |
| m-eurosat | macro-F1 | 95.2 | **95.8** | 95.4 | 95.5 | 94.9 | **95.8** |
| m-brick-kiln | accuracy | **97.7** | 97.5 | 96.7 | 97.4 | 97.1 | 96.8 |
| m-brick-kiln | macro-F1 | **97.4** | 97.2 | 96.3 | 97.0 | 96.7 | 96.4 |
| m-so2sat | accuracy | 55.1 | 57.7 | 56.7 | **59.1** | 56.0 | 56.0 |
| m-so2sat | macro-F1 | 54.6 | 57.3 | 56.5 | **59.2** | 55.8 | 55.8 |
| treesatai | micro-F1 | 41.2 | **48.3** | 47.9 | 48.2 | 47.2 | 48.0 |
| treesatai | mAP | 23.9 | 28.3 | 27.9 | **28.5** | 27.6 | 28.2 |
| treesatai | macro-F1 | 19.7 | 23.5 | 22.5 | **24.4** | 22.2 | 23.7 |
| benv2 | micro-F1 | 73.2 | 72.5 | 73.3 | 73.2 | **73.5** | 73.4 |
| benv2 | mAP | 66.3 | 65.3 | 67.4 | 67.0 | **67.6** | 67.4 |
| benv2 | macro-F1 | 58.3 | 59.3 | 58.8 | 58.7 | 58.9 | **60.2** |
| m-bigearthnet | micro-F1 | 64.6 | 63.0 | 64.7 | 64.6 | 65.0 | **65.1** |
| m-bigearthnet | mAP | **68.8** | 65.8 | 68.1 | 68.1 | 68.6 | 68.7 |
| m-bigearthnet | macro-F1 | **60.3** | 57.1 | 60.1 | 59.4 | 59.5 | **60.3** |
| Average | accuracy or mAP | 67.8 | 68.4 | 68.7 | **69.3** | 68.6 | 68.8 |

The same with the extra bands at 0. With 0 blocks this is DINOv3 up to numerical differences, a check of the pipeline.

| Task | Metric | DINOv3 | 0.994, 3 | 0.999, 0 | 0.999, 3 | 0.999, 6 | 0.999, 24 |
|---|---|---|---|---|---|---|---|
| m-eurosat | accuracy | **95.2** | 94.7 | **95.2** | 94.6 | 94.3 | 95.0 |
| m-eurosat | macro-F1 | **95.2** | 94.7 | **95.2** | 94.6 | 94.3 | 95.0 |
| m-brick-kiln | accuracy | **97.7** | 97.4 | **97.7** | **97.7** | 97.4 | 97.2 |
| m-brick-kiln | macro-F1 | **97.4** | 97.0 | **97.4** | **97.4** | 97.0 | 96.9 |
| m-so2sat | accuracy | 55.1 | 58.5 | 54.9 | 57.4 | 56.8 | **58.8** |
| m-so2sat | macro-F1 | 54.6 | **58.6** | 54.4 | 57.2 | 56.7 | **58.6** |
| treesatai | micro-F1 | 41.2 | 40.5 | 41.2 | **41.9** | 41.7 | 41.7 |
| treesatai | mAP | 23.9 | 23.4 | 23.9 | 24.0 | 24.1 | **24.2** |
| treesatai | macro-F1 | 19.7 | 19.6 | 19.6 | 19.5 | **19.8** | 19.1 |
| benv2 | micro-F1 | 73.2 | 72.5 | 73.2 | 73.3 | 73.1 | **73.5** |
| benv2 | mAP | 66.3 | 65.2 | 66.3 | 66.3 | 66.1 | **66.7** |
| benv2 | macro-F1 | 58.3 | 57.3 | 58.3 | 58.5 | **58.8** | 58.6 |
| m-bigearthnet | micro-F1 | 64.6 | 63.1 | 64.6 | 64.9 | 64.4 | **65.1** |
| m-bigearthnet | mAP | **68.8** | 65.7 | **68.8** | **68.8** | 67.7 | 68.7 |
| m-bigearthnet | macro-F1 | 60.3 | 57.5 | 60.3 | 60.6 | 59.4 | **60.7** |

kNN (one run):

| Task | Metric | DINOv3 | 0.994, 3 | 0.999, 0 | 0.999, 3 | 0.999, 6 | 0.999, 24 |
|---|---|---|---|---|---|---|---|
| m-eurosat | accuracy | 87.4 | 88.9 | 88.1 | 89.0 | 88.8 | **90.0** |
| m-eurosat | macro-F1 | 87.1 | 88.9 | 88.1 | 89.0 | 88.8 | **90.0** |
| m-brick-kiln | accuracy | 93.6 | 94.9 | **95.0** | 93.7 | 93.1 | 93.0 |
| m-brick-kiln | macro-F1 | 93.1 | 94.4 | **94.5** | 93.1 | 92.5 | 92.5 |
| m-so2sat | accuracy | **46.0** | 45.0 | 40.8 | 44.0 | 43.8 | 42.0 |
| m-so2sat | macro-F1 | **45.3** | 44.0 | 40.4 | 43.1 | 42.9 | 40.7 |
| treesatai | micro-F1 | 31.1 | 41.1 | **41.6** | 39.4 | 38.7 | 38.6 |
| treesatai | mAP | 18.6 | **23.2** | **23.2** | 22.7 | 22.4 | 22.2 |
| treesatai | macro-F1 | 13.3 | **19.1** | 18.9 | 17.6 | 17.4 | 17.1 |
| benv2 | micro-F1 | 71.3 | 70.9 | 71.2 | 71.4 | 71.3 | **71.8** |
| benv2 | mAP | 63.7 | 62.4 | 62.8 | 61.7 | 64.4 | **65.5** |
| benv2 | macro-F1 | 53.7 | 52.7 | **57.0** | 54.6 | 53.8 | 56.6 |
| m-bigearthnet | micro-F1 | 64.3 | 63.7 | 64.3 | 63.8 | 64.6 | **65.0** |
| m-bigearthnet | mAP | 63.5 | 62.7 | 67.0 | 66.4 | **67.1** | 64.8 |
| m-bigearthnet | macro-F1 | 59.3 | 58.0 | 58.0 | 56.5 | 57.6 | **60.4** |

## Segmentation, mIoU (%)
Linear head on patch tokens, all pixels, mean of 3 seeds. Test:

| Task | DINOv3 | 0.994, 3 | 0.999, 0 | 0.999, 3 | 0.999, 6 | 0.999, 24 |
|---|---|---|---|---|---|---|
| cloudsen12 | 64.8 | 64.8 | 65.0 | **66.0** | **66.0** | 65.7 |
| fotw | **52.1** | 51.1 | 51.7 | 51.7 | 51.8 | 51.7 |
| m-SA-crop-type | 31.9 | 31.6 | 32.0 | 31.9 | **32.1** | 32.0 |
| burn_scars | 75.4 | 74.9 | **77.0** | 76.2 | 74.7 | 75.8 |
| m-cashew-plant | 24.9 | 25.3 | **25.6** | 25.3 | 25.3 | 25.0 |
| pastis | 14.4 | 14.3 | 14.3 | 14.7 | **14.8** | 14.7 |
| Average | 43.9 | 43.7 | **44.3** | **44.3** | 44.1 | 44.2 |

Valid:

| Task | DINOv3 | 0.994, 3 | 0.999, 0 | 0.999, 3 | 0.999, 6 | 0.999, 24 |
|---|---|---|---|---|---|---|
| cloudsen12 | 65.5 | 64.0 | 64.8 | 65.0 | 65.7 | **65.8** |
| fotw | **51.6** | 50.5 | 51.1 | 51.1 | 51.3 | 51.4 |
| m-SA-crop-type | 35.2 | 34.6 | 34.9 | 35.3 | 35.0 | **35.6** |
| burn_scars | 73.5 | 72.7 | **74.1** | 74.0 | 72.9 | 74.0 |
| m-cashew-plant | 34.2 | 34.1 | 34.2 | 34.2 | **34.3** | **34.3** |
| pastis | 13.8 | 13.7 | 14.0 | 13.8 | 13.8 | **14.1** |

Test with the extra bands at 0 (the 0.994 run was not part of this comparison):

| Task | DINOv3 | 0.999, 0 | 0.999, 3 | 0.999, 6 | 0.999, 24 |
|---|---|---|---|---|---|
| cloudsen12 | 64.8 | 64.8 | 65.0 | 64.7 | **65.2** |
| fotw | **52.1** | **52.1** | 51.9 | 51.7 | 51.8 |
| m-SA-crop-type | **31.9** | **31.9** | **31.9** | 31.7 | 31.8 |
| burn_scars | 75.4 | 75.4 | 75.6 | 75.5 | **76.2** |
| m-cashew-plant | 24.9 | 24.9 | 24.7 | **25.2** | 24.5 |
| pastis | 14.4 | 14.4 | **14.6** | 14.0 | 14.5 |

### Differences with 95% intervals
Points of mIoU, valid / test, bootstrap over places. Bold: the interval does not include 0. The last three columns compare the 0.999 runs.

| Task | 0.999, 3 − DINOv3 | 0.999, 3 − 0.994, 3 | 3 − 0 blocks | 6 − 3 blocks | 24 − 3 blocks |
|---|---|---|---|---|---|
| cloudsen12 | −0.4 [−1.1, +0.3] / **+1.2 [+0.4, +2.1]** | **+1.0 [+0.3, +1.8]** / **+1.2 [+0.6, +1.9]** | +0.2 [−0.5, +0.9] / **+1.0 [+0.5, +1.5]** | **+0.6 [+0.1, +1.2]** / −0.1 [−0.6, +0.4] | **+0.8 [+0.1, +1.5]** / −0.3 [−0.9, +0.3] |
| fotw | **−0.5 [−0.7, −0.3]** / **−0.4 [−0.5, −0.2]** | **+0.6 [+0.3, +1.0]** / **+0.6 [+0.4, +0.9]** | +0.0 [−0.2, +0.3] / +0.0 [−0.1, +0.1] | +0.1 [−0.1, +0.4] / +0.1 [−0.1, +0.2] | **+0.3 [+0.1, +0.6]** / −0.0 [−0.2, +0.1] |
| m-SA-crop-type | +0.1 [−0.4, +0.6] / −0.0 [−0.5, +0.3] | **+0.6 [+0.0, +1.4]** / +0.3 [−0.3, +1.0] | **+0.4 [+0.0, +0.7]** / −0.1 [−0.5, +0.3] | −0.3 [−0.7, +0.1] / +0.2 [−0.1, +0.5] | +0.3 [−0.1, +0.7] / +0.1 [−0.2, +0.5] |
| burn_scars | +0.5 [−0.4, +1.3] / +0.8 [−0.1, +1.8] | +1.3 [−0.3, +2.9] / +1.3 [−1.2, +3.9] | −0.1 [−0.8, +0.7] / −0.8 [−1.9, +0.3] | **−1.1 [−1.9, −0.2]** / **−1.5 [−2.6, −0.4]** | −0.1 [−1.1, +1.4] / −0.3 [−1.5, +0.7] |
| m-cashew-plant | −0.1 [−0.3, +0.2] / +0.4 (no interval) | +0.1 [−0.6, +0.8] / +0.0 (no interval) | +0.0 [−0.3, +0.3] / −0.4 (no interval) | +0.1 [−0.0, +0.3] / +0.0 (no interval) | +0.1 [−0.0, +0.3] / −0.2 (no interval) |
| pastis | +0.0 [−0.5, +0.5] / +0.2 [−0.3, +0.7] | +0.1 [−0.5, +0.8] / +0.3 [−0.3, +0.9] | −0.2 [−0.6, +0.2] / +0.4 [−0.1, +0.8] | +0.0 [−0.3, +0.4] / +0.2 [−0.2, +0.5] | +0.3 [−0.2, +0.7] / +0.0 [−0.4, +0.5] |

## Check: old scores after the rerun
DINOv3 and the 0.994 run were scored again from the cached features to get macro-F1 and per-class accuracy. 104 of 108 old
test scores are unchanged. Four differ, all of the 0.994 run:

| Score | Before | Now |
|---|---|---|
| m-so2sat, linear, accuracy, seed 0 | 58.52 | 58.01 |
| m-so2sat, linear, accuracy, seed 1 | 57.71 | 56.49 |
| benv2, kNN, mAP, RGB only | 63.88 | 63.89 |
| m-bigearthnet, kNN, mAP, RGB only | 64.87 | 64.85 |

**The cause is the GPU, not the new metrics code.** The code from before the metrics change gives the same new values on this
GPU (A100; the old scores are from an RTX PRO 6000). On m-so2sat seed 0, tiny numerical differences also changed the chosen learning
rate. The tables here use the new values, so all columns come from the same GPU: m-so2sat for the 0.994 run is 57.7, not 58.3.

## How to read the numbers
- **One training run per setting,** so differences between settings also contain training noise. The intervals cover the
  test places only.
- **No intervals for classification.** The predictions were not saved, and the earlier bootstrap script is not in the repository.
- **Many differences were compared,** so some intervals exclude 0 by chance.
- **m-cashew-plant is not reliable:** two test places, both also in the training tiles.
- Rare classes have few tiles, so their per-class scores are noisy.

## Per-class accuracy, classification (test, %)
Linear probe, 12 bands, mean of 3 seeds: the share of the tiles with the class that are predicted as it (recall).

### m-eurosat
| Class | DINOv3 | 0.994, 3 | 0.999, 0 | 0.999, 3 | 0.999, 6 | 0.999, 24 |
|---|---|---|---|---|---|---|
| Industrial Buildings | 97 | 94 | 96 | 94 | 94 | 96 |
| Residential Buildings | 100 | 100 | 100 | 100 | 100 | 100 |
| Annual Crop | 93 | 93 | 94 | 91 | 92 | 94 |
| Permanent Crop | 91 | 92 | 92 | 90 | 90 | 94 |
| River | 93 | 96 | 94 | 97 | 95 | 95 |
| Sea and Lake | 96 | 98 | 95 | 98 | 97 | 93 |
| Herbaceous Vegetation | 93 | 95 | 96 | 95 | 94 | 94 |
| Highway | 98 | 98 | 97 | 98 | 98 | 99 |
| Pasture | 92 | 95 | 93 | 94 | 92 | 95 |
| Forest | 98 | 98 | 98 | 98 | 98 | 97 |

### m-brick-kiln
| Class | DINOv3 | 0.994, 3 | 0.999, 0 | 0.999, 3 | 0.999, 6 | 0.999, 24 |
|---|---|---|---|---|---|---|
| not brick kiln | 99 | 98 | 98 | 99 | 98 | 98 |
| brick kiln | 96 | 96 | 94 | 95 | 96 | 95 |

### m-so2sat
| Class | DINOv3 | 0.994, 3 | 0.999, 0 | 0.999, 3 | 0.999, 6 | 0.999, 24 |
|---|---|---|---|---|---|---|
| Compact high rise | 43 | 49 | 49 | 52 | 52 | 56 |
| Compact mid rise | 54 | 51 | 53 | 50 | 51 | 55 |
| Compact low rise | 41 | 43 | 52 | 39 | 54 | 52 |
| Open high rise | 75 | 83 | 64 | 73 | 78 | 79 |
| Open mid rise | 34 | 52 | 52 | 40 | 43 | 49 |
| Open low rise | 36 | 45 | 33 | 45 | 47 | 31 |
| Lightweight low rise | 55 | 48 | 56 | 63 | 52 | 46 |
| Large low rise | 66 | 70 | 57 | 62 | 62 | 63 |
| Sparsely built | 70 | 67 | 65 | 71 | 67 | 66 |
| Heavy industry | 82 | 64 | 76 | 71 | 72 | 74 |
| Dense trees | 69 | 73 | 76 | 73 | 61 | 68 |
| Scattered trees | 46 | 41 | 37 | 54 | 41 | 45 |
| Bush, scrub | 25 | 22 | 19 | 31 | 16 | 14 |
| Low plants | 68 | 79 | 78 | 80 | 71 | 71 |
| Bare rock or paved | 29 | 28 | 49 | 40 | 34 | 31 |
| Bare soil or sand | 49 | 71 | 49 | 66 | 53 | 57 |
| Water | 94 | 95 | 97 | 95 | 97 | 95 |

### treesatai
| Class | DINOv3 | 0.994, 3 | 0.999, 0 | 0.999, 3 | 0.999, 6 | 0.999, 24 |
|---|---|---|---|---|---|---|
| Abies | 0 | 1 | 0 | 0 | 0 | 0 |
| Acer | 5 | 9 | 4 | 7 | 8 | 10 |
| Alnus | 4 | 4 | 3 | 8 | 4 | 4 |
| Betula | 3 | 5 | 5 | 5 | 3 | 3 |
| Cleared | 50 | 48 | 47 | 49 | 47 | 49 |
| Fagus | 43 | 53 | 52 | 50 | 50 | 50 |
| Fraxinus | 13 | 10 | 9 | 14 | 7 | 12 |
| Larix | 6 | 4 | 5 | 7 | 6 | 7 |
| Picea | 64 | 69 | 67 | 68 | 67 | 68 |
| Pinus | 47 | 55 | 60 | 60 | 55 | 57 |
| Populus | 0 | 0 | 0 | 0 | 0 | 0 |
| Prunus | 0 | 0 | 0 | 0 | 0 | 0 |
| Pseudotsuga | 6 | 12 | 10 | 15 | 10 | 12 |
| Quercus | 19 | 40 | 37 | 40 | 37 | 38 |
| Tilia | 0 | 0 | 0 | 0 | 0 | 0 |

### benv2
| Class | DINOv3 | 0.994, 3 | 0.999, 0 | 0.999, 3 | 0.999, 6 | 0.999, 24 |
|---|---|---|---|---|---|---|
| Urban fabric | 65 | 61 | 62 | 66 | 65 | 65 |
| Industrial or commercial units | 28 | 28 | 34 | 28 | 29 | 28 |
| Arable land | 79 | 76 | 78 | 78 | 79 | 79 |
| Permanent crops | 42 | 39 | 45 | 40 | 42 | 40 |
| Pastures | 62 | 63 | 62 | 61 | 62 | 62 |
| Complex cultivation patterns | 58 | 59 | 58 | 59 | 58 | 58 |
| Land principally occupied by agriculture, with significant areas of natural vegetation | 53 | 53 | 52 | 54 | 53 | 55 |
| Agro-forestry areas | 79 | 77 | 76 | 76 | 79 | 79 |
| Broad-leaved forest | 65 | 66 | 69 | 66 | 66 | 66 |
| Coniferous forest | 84 | 84 | 84 | 85 | 85 | 85 |
| Mixed forest | 78 | 76 | 77 | 79 | 79 | 78 |
| Natural grassland and sparsely vegetated areas | 19 | 20 | 19 | 16 | 21 | 20 |
| Moors, heathland and sclerophyllous vegetation | 42 | 47 | 40 | 38 | 43 | 39 |
| Transitional woodland, shrub | 59 | 58 | 59 | 60 | 60 | 59 |
| Beaches, dunes, sands | 0 | 0 | 0 | 0 | 0 | 0 |
| Inland wetlands | 30 | 37 | 36 | 37 | 33 | 31 |
| Coastal wetlands | 0 | 17 | 0 | 8 | 0 | 25 |
| Inland waters | 73 | 72 | 73 | 73 | 73 | 74 |
| Marine waters | 95 | 96 | 95 | 95 | 95 | 95 |

### m-bigearthnet
| Class | DINOv3 | 0.994, 3 | 0.999, 0 | 0.999, 3 | 0.999, 6 | 0.999, 24 |
|---|---|---|---|---|---|---|
| Agro-forestry areas | 63 | 65 | 65 | 65 | 65 | 64 |
| Airports | 30 | 18 | 30 | 29 | 34 | 35 |
| Annual crops associated with permanent crops | 39 | 33 | 36 | 36 | 41 | 41 |
| Bare rock | 90 | 91 | 95 | 94 | 92 | 87 |
| Beaches, dunes, sands | 62 | 54 | 66 | 51 | 51 | 52 |
| Broad-leaved forest | 64 | 61 | 65 | 66 | 65 | 65 |
| Burnt areas | 13 | 15 | 19 | 19 | 7 | 22 |
| Coastal lagoons | 67 | 61 | 62 | 63 | 62 | 62 |
| Complex cultivation patterns | 57 | 53 | 56 | 56 | 57 | 56 |
| Coniferous forest | 72 | 68 | 70 | 68 | 69 | 72 |
| Construction sites | 9 | 9 | 10 | 8 | 8 | 10 |
| Continuous urban fabric | 55 | 51 | 59 | 54 | 52 | 52 |
| Discontinuous urban fabric | 72 | 68 | 69 | 70 | 72 | 74 |
| Dump sites | 33 | 18 | 32 | 27 | 28 | 27 |
| Estuaries | 59 | 49 | 61 | 56 | 60 | 60 |
| Fruit trees and berry plantations | 45 | 39 | 51 | 47 | 48 | 46 |
| Green urban areas | 44 | 35 | 42 | 44 | 41 | 42 |
| Industrial or commercial units | 60 | 65 | 60 | 59 | 60 | 60 |
| Inland marshes | 40 | 32 | 40 | 36 | 34 | 31 |
| Intertidal flats | 58 | 49 | 63 | 58 | 52 | 59 |
| Land principally occupied by agriculture, with significant areas of natural vegetation | 50 | 51 | 51 | 52 | 53 | 49 |
| Mineral extraction sites | 34 | 24 | 32 | 32 | 33 | 35 |
| Mixed forest | 63 | 58 | 66 | 66 | 67 | 68 |
| Moors and heathland | 52 | 42 | 39 | 42 | 42 | 46 |
| Natural grassland | 35 | 35 | 36 | 36 | 33 | 31 |
| Non-irrigated arable land | 66 | 66 | 67 | 66 | 67 | 65 |
| Olive groves | 33 | 34 | 35 | 31 | 32 | 32 |
| Pastures | 62 | 60 | 60 | 59 | 59 | 60 |
| Peatbogs | 66 | 67 | 59 | 66 | 71 | 68 |
| Permanently irrigated land | 51 | 45 | 49 | 47 | 48 | 46 |
| Port areas | 39 | 41 | 48 | 40 | 38 | 40 |
| Rice fields | 75 | 65 | 71 | 73 | 75 | 75 |
| Road and rail networks and associated land | 46 | 52 | 60 | 51 | 50 | 54 |
| Salines | 63 | 64 | 68 | 64 | 62 | 63 |
| Salt marshes | 62 | 58 | 61 | 61 | 61 | 67 |
| Sclerophyllous vegetation | 67 | 67 | 67 | 71 | 75 | 66 |
| Sea and ocean | 95 | 91 | 93 | 92 | 93 | 96 |
| Sparsely vegetated areas | 61 | 56 | 49 | 56 | 61 | 63 |
| Sport and leisure facilities | 28 | 20 | 29 | 33 | 33 | 33 |
| Transitional woodland/shrub | 53 | 53 | 57 | 55 | 56 | 54 |
| Vineyards | 40 | 32 | 32 | 39 | 40 | 40 |
| Water bodies | 60 | 55 | 56 | 57 | 59 | 60 |
| Water courses | 58 | 50 | 55 | 58 | 56 | 56 |

## IoU per class, segmentation (test, %)

### cloudsen12
| Class | DINOv3 | 0.994, 3 | 0.999, 0 | 0.999, 3 | 0.999, 6 | 0.999, 24 |
|---|---|---|---|---|---|---|
| Clear | 84.8 | 85.0 | 84.8 | 85.4 | 85.7 | 85.6 |
| Thick cloud | 77.8 | 78.7 | 79.0 | 79.4 | 79.6 | 79.3 |
| Thin cloud | 43.6 | 44.1 | 43.4 | 45.8 | 44.3 | 43.9 |
| Cloud shadow | 53.0 | 51.3 | 52.9 | 53.5 | 54.2 | 53.9 |

### fotw
| Class | DINOv3 | 0.994, 3 | 0.999, 0 | 0.999, 3 | 0.999, 6 | 0.999, 24 |
|---|---|---|---|---|---|---|
| Background | 84.6 | 83.3 | 84.1 | 84.1 | 84.2 | 84.3 |
| Field | 71.5 | 69.6 | 70.7 | 70.8 | 70.9 | 70.8 |
| Field boundary | 0.3 | 0.4 | 0.3 | 0.3 | 0.4 | 0.0 |

### m-SA-crop-type
| Class | DINOv3 | 0.994, 3 | 0.999, 0 | 0.999, 3 | 0.999, 6 | 0.999, 24 |
|---|---|---|---|---|---|---|
| Lucerne/medics | 28.1 | 28.1 | 28.0 | 28.1 | 28.1 | 28.3 |
| Planted pastures | 32.7 | 31.0 | 32.3 | 31.9 | 32.2 | 32.2 |
| Fallow | 28.1 | 28.4 | 28.2 | 27.5 | 28.5 | 28.0 |
| Wine grapes | 62.6 | 59.5 | 62.2 | 62.7 | 62.8 | 63.7 |
| Weeds | 21.5 | 22.0 | 21.7 | 21.7 | 21.4 | 21.1 |
| Small grain grazing | 16.8 | 16.8 | 17.7 | 17.5 | 17.5 | 16.9 |
| Wheat | 50.4 | 50.0 | 50.2 | 50.8 | 50.8 | 50.5 |
| Canola | 8.8 | 10.4 | 10.3 | 9.4 | 9.1 | 9.0 |
| Rooibos | 38.4 | 38.0 | 37.6 | 37.5 | 38.1 | 38.5 |

### burn_scars
| Class | DINOv3 | 0.994, 3 | 0.999, 0 | 0.999, 3 | 0.999, 6 | 0.999, 24 |
|---|---|---|---|---|---|---|
| Not burned | 93.5 | 93.2 | 94.1 | 93.8 | 93.3 | 93.6 |
| Burn scar | 57.3 | 56.6 | 59.9 | 58.6 | 56.2 | 58.1 |

### m-cashew-plant
| Class | DINOv3 | 0.994, 3 | 0.999, 0 | 0.999, 3 | 0.999, 6 | 0.999, 24 |
|---|---|---|---|---|---|---|
| Well-managed plantation | 9.2 | 10.0 | 10.9 | 9.6 | 9.4 | 10.1 |
| Poorly managed plantation | 49.4 | 47.8 | 48.3 | 49.4 | 49.3 | 49.6 |
| Non-plantation | 15.7 | 17.2 | 16.3 | 16.8 | 17.2 | 16.8 |
| Residential | 28.2 | 29.2 | 31.1 | 28.9 | 29.1 | 26.9 |
| Background | 46.6 | 47.5 | 47.3 | 47.0 | 46.7 | 46.8 |
| Uncertain | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 |

### pastis
| Class | DINOv3 | 0.994, 3 | 0.999, 0 | 0.999, 3 | 0.999, 6 | 0.999, 24 |
|---|---|---|---|---|---|---|
| Background | 56.3 | 54.3 | 56.9 | 57.1 | 57.1 | 57.6 |
| Meadow | 36.3 | 35.3 | 35.8 | 35.9 | 35.7 | 35.9 |
| Soft winter wheat | 30.9 | 30.0 | 30.9 | 31.7 | 31.6 | 31.5 |
| Corn | 26.4 | 26.4 | 26.6 | 27.5 | 27.7 | 26.3 |
| Winter barley | 11.1 | 12.7 | 11.4 | 11.9 | 11.7 | 11.5 |
| Winter rapeseed | 20.6 | 21.9 | 20.0 | 20.1 | 20.3 | 20.8 |
| Spring barley | 3.4 | 0.8 | 2.2 | 0.7 | 1.6 | 3.2 |
| Sunflower | 7.8 | 8.3 | 7.3 | 6.2 | 8.3 | 6.7 |
| Grapevine | 24.7 | 23.0 | 21.5 | 23.1 | 23.9 | 22.8 |
| Beet | 19.5 | 21.2 | 23.1 | 23.9 | 23.8 | 22.8 |
| Winter triticale | 0.1 | 0.9 | 0.5 | 0.6 | 1.1 | 0.8 |
| Winter durum wheat | 14.3 | 13.8 | 16.1 | 16.2 | 16.6 | 17.6 |
| Fruits, vegetables, flowers | 7.3 | 6.7 | 5.7 | 5.2 | 5.5 | 5.4 |
| Potatoes | 0.0 | 0.0 | 0.0 | 0.9 | 0.0 | 0.3 |
| Leguminous fodder | 2.2 | 1.9 | 0.8 | 1.0 | 1.5 | 1.6 |
| Soybeans | 5.6 | 7.4 | 7.9 | 7.6 | 7.9 | 7.8 |
| Orchard | 7.6 | 8.0 | 5.4 | 9.0 | 7.7 | 6.9 |
| Mixed cereal | 0.0 | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 |
| Sorghum | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## Files
On the GPU server, not in git: `results/ema999-10ep/` (the 0.999 runs, and all segmentation comparisons) and
`results/ema999-10ep-baselines/` (DINOv3 and 0.994, scored again). Every pair and the boundary and interior scores are in
`results/ema999-10ep/segmentation/<task>.md`.
