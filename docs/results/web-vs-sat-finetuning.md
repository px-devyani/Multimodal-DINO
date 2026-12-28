# Finetuning from the web weights and from the satellite weights

- **Date:** 2026-12-28
- **Plan:** [web-vs-sat-finetuning.md](../plans/web-vs-sat-finetuning.md)
- **Status:** done: 6 classification and 6 segmentation tasks. One training run per start.

## Conclusion
- **The satellite weights remain the better start.** After the same finetuning, they are level with the web weights on
  classification (average 69.3 against 69.0, accuracy or mAP) and ahead on segmentation (44.3 against 42.3 mIoU).
- **On segmentation, finetuning does not close the gap.** The finetuned web model is behind the finetuned satellite model on Fields of the World,
  SA crop type, burn scars and PASTIS (1.4 to 4.9 points on test), with intervals that exclude 0 on both splits. CloudSEN12 shows no clear difference.
- **On classification, each start has its own tasks.** After finetuning, web is ahead on m-so2sat (+1.8) and slightly on m-eurosat (+0.7);
  satellite is ahead on m-bigearthnet (1.7 mAP), benv2 (1.0 mAP), m-brick-kiln (0.6) and TreeSatAI (0.5 mAP).
- **Finetuning helps both starts mainly on TreeSatAI** (+4.7 mAP satellite, +4.1 web), and there through the extra bands: with them at 0
  the gain disappears for both.
- **The satellite model's gain on m-so2sat (+4.0) does not appear with the web weights** (−0.1). The web model already starts 6 points higher there,
  and the finetuned satellite model still does not reach it.
- **With kNN, the plain web model has the best average** (63.9), because of m-eurosat and m-so2sat. Finetuning lowers its m-bigearthnet kNN mAP
  from 62.7 to 57.6.

## Models
| Name | Weights | Input |
|---|---|---|
| SAT | DINOv3 ViT-L/16, SAT-493M | RGB, satellite mean/std |
| SAT finetuned | `lora3-rgbfrozen-nodrop-noanchor-ema999-cuda-10ep`, teacher at step 3880 | RGB + 9 extra bands |
| Web | DINOv3 ViT-L/16, LVD-1689M | RGB, ImageNet mean/std |
| Web finetuned | `lora3-web-rgbfrozen-nodrop-noanchor-ema999-cuda-10ep`, teacher at step 3880 | RGB + 9 extra bands |

Both runs: MMEarth100k, 10 epochs, EMA 0.999, LoRA on 3 blocks, batch 64, seed 0. Their settings differ only in the weights, the RGB normalisation and the
output folder.

**Bold in the score tables is the highest score in the row** (all of them if equal after rounding). It does not mean the
difference is significant. In the segmentation differences, bold means that the interval does not include 0.

## Classification, test (%)
Linear probe, mean of seeds 0, 1, 2. Settings chosen on valid.

| Task | Metric | SAT | SAT finetuned | Web | Web finetuned |
|---|---|---|---|---|---|
| m-eurosat | accuracy | 95.2 | 95.5 | 95.8 | **96.1** |
| m-eurosat | macro-F1 | 95.2 | 95.5 | 95.8 | **96.1** |
| m-brick-kiln | accuracy | **97.7** | 97.4 | 96.4 | 96.8 |
| m-brick-kiln | macro-F1 | **97.4** | 97.0 | 95.9 | 96.4 |
| m-so2sat | accuracy | 55.1 | 59.1 | **61.1** | 60.9 |
| m-so2sat | macro-F1 | 54.6 | 59.2 | **60.1** | **60.1** |
| treesatai | micro-F1 | 41.2 | **48.2** | 39.1 | 46.8 |
| treesatai | mAP | 23.9 | **28.5** | 24.0 | 28.0 |
| treesatai | macro-F1 | 19.7 | **24.4** | 16.2 | 20.8 |
| benv2 | micro-F1 | **73.2** | **73.2** | 71.5 | 71.9 |
| benv2 | mAP | 66.3 | **67.0** | 65.9 | 66.0 |
| benv2 | macro-F1 | 58.3 | **58.7** | 58.5 | 57.9 |
| m-bigearthnet | micro-F1 | **64.6** | **64.6** | 63.5 | 63.6 |
| m-bigearthnet | mAP | **68.8** | 68.1 | 65.2 | 66.4 |
| m-bigearthnet | macro-F1 | **60.3** | 59.4 | 58.5 | 57.9 |
| Average | accuracy or mAP | 67.8 | **69.3** | 68.1 | 69.0 |

### Differences
Points of the main metric. In brackets: the smallest and largest difference between any two probe seeds. This is the noise of the probe only, not a
confidence interval.

| Task | Metric | SAT: finetuned − plain | Web: finetuned − plain | Plain: web − SAT | Finetuned: web − SAT |
|---|---|---|---|---|---|
| m-eurosat | accuracy | +0.2 (+0.0 to +0.5) | +0.3 (+0.0 to +0.6) | +0.6 (+0.2 to +1.0) | +0.7 (+0.5 to +0.8) |
| m-brick-kiln | accuracy | −0.3 (−0.5 to −0.2) | +0.4 (+0.0 to +0.8) | −1.3 (−1.7 to −1.0) | −0.6 (−0.8 to −0.4) |
| m-so2sat | accuracy | +4.0 (+2.2 to +5.9) | −0.1 (−0.7 to +0.4) | +6.0 (+5.0 to +7.2) | +1.8 (+0.6 to +3.1) |
| treesatai | mAP | +4.7 (+4.6 to +4.7) | +4.1 (+4.0 to +4.1) | +0.1 (+0.0 to +0.2) | −0.5 (−0.6 to −0.5) |
| benv2 | mAP | +0.7 (+0.6 to +0.8) | +0.1 (−0.1 to +0.3) | −0.4 (−0.5 to −0.2) | −1.0 (−1.2 to −0.8) |
| m-bigearthnet | mAP | −0.7 (−1.2 to −0.4) | +1.2 (+0.6 to +2.1) | −3.6 (−4.6 to −3.0) | −1.7 (−2.0 to −1.3) |

### Finetuned models with the extra bands at 0

| Task | Metric | SAT | SAT finetuned, RGB only | Web | Web finetuned, RGB only |
|---|---|---|---|---|---|
| m-eurosat | accuracy | 95.2 | 94.6 | **95.8** | 95.7 |
| m-eurosat | macro-F1 | 95.2 | 94.6 | **95.8** | 95.7 |
| m-brick-kiln | accuracy | **97.7** | **97.7** | 96.4 | 96.4 |
| m-brick-kiln | macro-F1 | **97.4** | **97.4** | 95.9 | 96.0 |
| m-so2sat | accuracy | 55.1 | 57.4 | 61.1 | **61.6** |
| m-so2sat | macro-F1 | 54.6 | 57.2 | 60.1 | **60.4** |
| treesatai | micro-F1 | 41.2 | **41.9** | 39.1 | 39.0 |
| treesatai | mAP | 23.9 | **24.0** | **24.0** | **24.0** |
| treesatai | macro-F1 | **19.7** | 19.5 | 16.2 | 16.1 |
| benv2 | micro-F1 | 73.2 | **73.3** | 71.5 | 71.7 |
| benv2 | mAP | **66.3** | **66.3** | 65.9 | 65.6 |
| benv2 | macro-F1 | 58.3 | **58.5** | **58.5** | 58.1 |
| m-bigearthnet | micro-F1 | 64.6 | **64.9** | 63.5 | 63.3 |
| m-bigearthnet | mAP | **68.8** | **68.8** | 65.2 | 64.9 |
| m-bigearthnet | macro-F1 | 60.3 | **60.6** | 58.5 | 58.1 |
| Average | accuracy or mAP | 67.8 | **68.1** | **68.1** | 68.0 |

### kNN (one run)

| Task | Metric | SAT | SAT finetuned | Web | Web finetuned |
|---|---|---|---|---|---|
| m-eurosat | accuracy | 87.4 | 89.0 | **95.0** | 93.7 |
| m-eurosat | macro-F1 | 87.1 | 89.0 | **95.0** | 93.7 |
| m-brick-kiln | accuracy | 93.6 | 93.7 | 93.0 | **94.9** |
| m-brick-kiln | macro-F1 | 93.1 | 93.1 | 92.3 | **94.3** |
| m-so2sat | accuracy | 46.0 | 44.0 | **52.8** | 51.6 |
| m-so2sat | macro-F1 | 45.3 | 43.1 | **52.4** | 51.1 |
| treesatai | micro-F1 | 31.1 | **39.4** | 31.7 | 39.2 |
| treesatai | mAP | 18.6 | **22.7** | 18.9 | 21.9 |
| treesatai | macro-F1 | 13.3 | **17.6** | 13.9 | 17.4 |
| benv2 | micro-F1 | 71.3 | **71.4** | 69.3 | 69.5 |
| benv2 | mAP | **63.7** | 61.7 | 61.2 | 61.5 |
| benv2 | macro-F1 | 53.7 | **54.6** | 50.5 | 51.5 |
| m-bigearthnet | micro-F1 | **64.3** | 63.8 | 61.1 | 60.0 |
| m-bigearthnet | mAP | 63.5 | **66.4** | 62.7 | 57.6 |
| m-bigearthnet | macro-F1 | **59.3** | 56.5 | 53.9 | 55.1 |
| Average | accuracy or mAP | 62.1 | 62.9 | **63.9** | 63.5 |

## Segmentation, mIoU (%)
Linear head on patch tokens, all pixels, mean of 3 seeds. Test:

| Task | SAT | SAT finetuned | Web | Web finetuned |
|---|---|---|---|---|
| cloudsen12 | 64.8 | **66.0** | 64.7 | 65.2 |
| fotw | **52.1** | 51.7 | 50.6 | 50.4 |
| m-SA-crop-type | **31.9** | **31.9** | 29.4 | 29.5 |
| burn_scars | 75.4 | **76.2** | 71.1 | 71.3 |
| m-cashew-plant | 24.9 | **25.3** | 24.5 | **25.3** |
| pastis | 14.4 | **14.7** | 12.1 | 12.0 |
| Average | 43.9 | **44.3** | 42.1 | 42.3 |

Valid:

| Task | SAT | SAT finetuned | Web | Web finetuned |
|---|---|---|---|---|
| cloudsen12 | **65.5** | 65.0 | 64.2 | 64.9 |
| fotw | **51.6** | 51.1 | 50.0 | 49.8 |
| m-SA-crop-type | **35.2** | **35.2** | 32.8 | 32.6 |
| burn_scars | 73.5 | **74.0** | 69.8 | 70.9 |
| m-cashew-plant | **34.2** | **34.2** | 32.3 | 32.6 |
| pastis | **13.8** | **13.8** | 12.1 | 12.1 |
| Average | **45.6** | **45.6** | 43.5 | 43.8 |

Test, finetuned models with the extra bands at 0:

| Task | SAT | SAT finetuned, RGB only | Web | Web finetuned, RGB only |
|---|---|---|---|---|
| cloudsen12 | 64.8 | **65.0** | 64.7 | 64.5 |
| fotw | **52.1** | 51.9 | 50.6 | 50.5 |
| m-SA-crop-type | **31.9** | **31.9** | 29.4 | 29.5 |
| burn_scars | 75.4 | **75.6** | 71.1 | 70.2 |
| m-cashew-plant | **24.9** | 24.7 | 24.5 | 24.8 |
| pastis | 14.4 | **14.5** | 12.1 | 11.9 |
| Average | **43.9** | **43.9** | 42.1 | 41.9 |

### Differences with 95% intervals
Points of mIoU, valid / test, bootstrap over places. Bold: the interval does not include 0.

| Task | SAT: finetuned − plain | Web: finetuned − plain | Plain: web − SAT | Finetuned: web − SAT |
|---|---|---|---|---|
| cloudsen12 | −0.4 [−1.1, +0.3] / **+1.2 [+0.4, +2.1]** | +0.7 [−0.2, +1.8] / +0.5 [−0.2, +1.2] | −1.3 [−2.4, +0.1] / −0.1 [−0.9, +0.7] | −0.1 [−1.3, +1.2] / −0.8 [−1.8, +0.1] |
| fotw | **−0.5 [−0.7, −0.3]** / **−0.4 [−0.5, −0.2]** | −0.2 [−0.5, +0.0] / **−0.3 [−0.4, −0.1]** | **−1.6 [−2.0, −1.2]** / **−1.5 [−1.8, −1.2]** | **−1.3 [−1.8, −0.9]** / **−1.4 [−1.7, −1.1]** |
| m-SA-crop-type | +0.1 [−0.4, +0.5] / −0.1 [−0.5, +0.3] | −0.3 [−0.8, +0.3] / +0.1 [−0.5, +0.7] | **−2.3 [−3.7, −1.0]** / **−2.6 [−3.8, −1.4]** | **−2.7 [−4.1, −1.3]** / **−2.4 [−3.6, −1.3]** |
| burn_scars | +0.5 [−0.4, +1.3] / +0.8 [−0.1, +1.8] | +1.1 [−0.0, +2.2] / +0.1 [−1.2, +1.4] | **−3.7 [−7.1, −0.3]** / −4.2 [−8.2, +0.1] | **−3.2 [−6.1, −0.2]** / **−4.9 [−9.5, −0.4]** |
| m-cashew-plant | −0.1 [−0.3, +0.2] / +0.4 (no interval) | +0.3 [−0.1, +0.6] / +0.8 (no interval) | **−2.0 [−2.6, −1.4]** / −0.4 (no interval) | **−1.6 [−2.5, −1.2]** / +0.0 (no interval) |
| pastis | +0.0 [−0.5, +0.5] / +0.2 [−0.3, +0.7] | +0.1 [−0.4, +0.5] / −0.1 [−0.5, +0.3] | **−1.7 [−2.3, −1.1]** / **−2.3 [−2.9, −1.7]** | **−1.7 [−2.3, −1.0]** / **−2.6 [−3.3, −1.9]** |

## Checks
- **The plain web model gives its earlier scores** ([sat-vs-web-backbone.md](sat-vs-web-backbone.md)): 13 of 14 agree within 0.1 points. The linear mAP on
  m-bigearthnet is 65.2 instead of 64.9, more than the 0.2 the plan allows. The features agree to about 5 digits, but for seed 2 the probe chose
  learning rate 0.5 instead of 1.0, two values that score almost the same on valid.
- **The satellite segmentation scores were computed again** in this comparison and agree with [the ablation](ema999-lora-blocks-ablation.md) within 0.04 points.
- All 108 new feature files are complete, and all 96 jobs succeeded.

## How to read the numbers
- **One training run per start,** so the differences also contain training noise. Small ones (below about 1.5 points) are not evidence.
- **No confidence intervals for classification.** The predictions were not saved.
- **Many differences were compared,** so some intervals exclude 0 by chance.
- **m-cashew-plant is not reliable:** two test places, both also in the training tiles.
- The finetuning settings were chosen with the satellite weights. Other settings might suit the web weights better.
- Rare classes have few tiles, so their per-class scores are noisy.

## Per-class accuracy, classification (test, %)
Linear probe, mean of 3 seeds: the share of the tiles with the class that are predicted as it (recall).

### m-eurosat
| Class | SAT | SAT finetuned | Web | Web finetuned |
|---|---|---|---|---|
| Industrial Buildings | 97 | 94 | 96 | 94 |
| Residential Buildings | 100 | 100 | 99 | 99 |
| Annual Crop | 93 | 91 | 92 | 93 |
| Permanent Crop | 91 | 90 | 93 | 93 |
| River | 93 | 97 | 96 | 98 |
| Sea and Lake | 96 | 98 | 93 | 97 |
| Herbaceous Vegetation | 93 | 95 | 95 | 96 |
| Highway | 98 | 98 | 98 | 96 |
| Pasture | 92 | 94 | 98 | 96 |
| Forest | 98 | 98 | 98 | 99 |

### m-brick-kiln
| Class | SAT | SAT finetuned | Web | Web finetuned |
|---|---|---|---|---|
| not brick kiln | 99 | 99 | 98 | 98 |
| brick kiln | 96 | 95 | 92 | 94 |

### m-so2sat
| Class | SAT | SAT finetuned | Web | Web finetuned |
|---|---|---|---|---|
| Compact high rise | 43 | 52 | 45 | 41 |
| Compact mid rise | 54 | 50 | 56 | 51 |
| Compact low rise | 41 | 39 | 31 | 37 |
| Open high rise | 75 | 73 | 72 | 71 |
| Open mid rise | 34 | 40 | 54 | 46 |
| Open low rise | 36 | 45 | 53 | 50 |
| Lightweight low rise | 55 | 63 | 71 | 68 |
| Large low rise | 66 | 62 | 73 | 67 |
| Sparsely built | 70 | 71 | 59 | 63 |
| Heavy industry | 82 | 71 | 85 | 83 |
| Dense trees | 69 | 73 | 63 | 74 |
| Scattered trees | 46 | 54 | 55 | 48 |
| Bush, scrub | 25 | 31 | 10 | 20 |
| Low plants | 68 | 80 | 86 | 88 |
| Bare rock or paved | 29 | 40 | 57 | 53 |
| Bare soil or sand | 49 | 66 | 78 | 84 |
| Water | 94 | 95 | 90 | 91 |

### treesatai
| Class | SAT | SAT finetuned | Web | Web finetuned |
|---|---|---|---|---|
| Abies | 0 | 0 | 0 | 2 |
| Acer | 5 | 7 | 1 | 3 |
| Alnus | 4 | 8 | 1 | 0 |
| Betula | 3 | 5 | 1 | 1 |
| Cleared | 50 | 49 | 44 | 44 |
| Fagus | 43 | 50 | 37 | 50 |
| Fraxinus | 13 | 14 | 1 | 5 |
| Larix | 6 | 7 | 1 | 2 |
| Picea | 64 | 68 | 59 | 66 |
| Pinus | 47 | 60 | 43 | 56 |
| Populus | 0 | 0 | 0 | 0 |
| Prunus | 0 | 0 | 0 | 0 |
| Pseudotsuga | 6 | 15 | 3 | 6 |
| Quercus | 19 | 40 | 11 | 32 |
| Tilia | 0 | 0 | 0 | 0 |

### benv2
| Class | SAT | SAT finetuned | Web | Web finetuned |
|---|---|---|---|---|
| Urban fabric | 65 | 66 | 68 | 69 |
| Industrial or commercial units | 28 | 28 | 38 | 32 |
| Arable land | 79 | 78 | 76 | 76 |
| Permanent crops | 42 | 40 | 34 | 34 |
| Pastures | 62 | 61 | 60 | 61 |
| Complex cultivation patterns | 58 | 59 | 58 | 58 |
| Land principally occupied by agriculture, with significant areas of natural vegetation | 53 | 54 | 53 | 52 |
| Agro-forestry areas | 79 | 76 | 77 | 77 |
| Broad-leaved forest | 65 | 66 | 59 | 62 |
| Coniferous forest | 84 | 85 | 82 | 83 |
| Mixed forest | 78 | 79 | 74 | 75 |
| Natural grassland and sparsely vegetated areas | 19 | 16 | 18 | 19 |
| Moors, heathland and sclerophyllous vegetation | 42 | 38 | 24 | 23 |
| Transitional woodland, shrub | 59 | 60 | 57 | 58 |
| Beaches, dunes, sands | 0 | 0 | 0 | 0 |
| Inland wetlands | 30 | 37 | 35 | 36 |
| Coastal wetlands | 0 | 8 | 25 | 17 |
| Inland waters | 73 | 73 | 77 | 77 |
| Marine waters | 95 | 95 | 95 | 96 |

### m-bigearthnet
| Class | SAT | SAT finetuned | Web | Web finetuned |
|---|---|---|---|---|
| Agro-forestry areas | 63 | 65 | 63 | 65 |
| Airports | 30 | 29 | 45 | 37 |
| Annual crops associated with permanent crops | 39 | 36 | 30 | 34 |
| Bare rock | 90 | 94 | 87 | 92 |
| Beaches, dunes, sands | 62 | 51 | 59 | 57 |
| Broad-leaved forest | 64 | 66 | 61 | 61 |
| Burnt areas | 13 | 19 | 6 | 9 |
| Coastal lagoons | 67 | 63 | 54 | 55 |
| Complex cultivation patterns | 57 | 56 | 55 | 56 |
| Coniferous forest | 72 | 68 | 71 | 70 |
| Construction sites | 9 | 8 | 18 | 14 |
| Continuous urban fabric | 55 | 54 | 46 | 48 |
| Discontinuous urban fabric | 72 | 70 | 72 | 71 |
| Dump sites | 33 | 27 | 19 | 21 |
| Estuaries | 59 | 56 | 53 | 47 |
| Fruit trees and berry plantations | 45 | 47 | 40 | 35 |
| Green urban areas | 44 | 44 | 37 | 37 |
| Industrial or commercial units | 60 | 59 | 59 | 61 |
| Inland marshes | 40 | 36 | 24 | 24 |
| Intertidal flats | 58 | 58 | 63 | 52 |
| Land principally occupied by agriculture, with significant areas of natural vegetation | 50 | 52 | 53 | 53 |
| Mineral extraction sites | 34 | 32 | 28 | 25 |
| Mixed forest | 63 | 66 | 59 | 60 |
| Moors and heathland | 52 | 42 | 30 | 35 |
| Natural grassland | 35 | 36 | 31 | 27 |
| Non-irrigated arable land | 66 | 66 | 66 | 64 |
| Olive groves | 33 | 31 | 33 | 28 |
| Pastures | 62 | 59 | 60 | 58 |
| Peatbogs | 66 | 66 | 52 | 55 |
| Permanently irrigated land | 51 | 47 | 55 | 54 |
| Port areas | 39 | 40 | 49 | 39 |
| Rice fields | 75 | 73 | 69 | 65 |
| Road and rail networks and associated land | 46 | 51 | 69 | 69 |
| Salines | 63 | 64 | 60 | 56 |
| Salt marshes | 62 | 61 | 61 | 59 |
| Sclerophyllous vegetation | 67 | 71 | 65 | 70 |
| Sea and ocean | 95 | 92 | 91 | 89 |
| Sparsely vegetated areas | 61 | 56 | 58 | 53 |
| Sport and leisure facilities | 28 | 33 | 38 | 40 |
| Transitional woodland/shrub | 53 | 55 | 54 | 55 |
| Vineyards | 40 | 39 | 32 | 30 |
| Water bodies | 60 | 57 | 65 | 59 |
| Water courses | 58 | 58 | 57 | 59 |

## IoU per class, segmentation (test, %)

### cloudsen12
| Class | SAT | SAT finetuned | Web | Web finetuned |
|---|---|---|---|---|
| Clear | 84.8 | 85.4 | 84.9 | 85.2 |
| Thick cloud | 77.8 | 79.4 | 77.7 | 79.0 |
| Thin cloud | 43.6 | 45.8 | 44.6 | 44.2 |
| Cloud shadow | 53.0 | 53.5 | 51.6 | 52.4 |

### fotw
| Class | SAT | SAT finetuned | Web | Web finetuned |
|---|---|---|---|---|
| Background | 84.6 | 84.1 | 83.0 | 82.6 |
| Field | 71.5 | 70.8 | 68.9 | 68.3 |
| Field boundary | 0.3 | 0.3 | 0.0 | 0.2 |

### m-SA-crop-type
| Class | SAT | SAT finetuned | Web | Web finetuned |
|---|---|---|---|---|
| Lucerne/medics | 28.1 | 28.1 | 23.4 | 22.8 |
| Planted pastures | 32.6 | 31.9 | 29.3 | 29.2 |
| Fallow | 28.1 | 27.5 | 25.7 | 24.5 |
| Wine grapes | 62.6 | 62.7 | 58.4 | 60.0 |
| Weeds | 21.5 | 21.7 | 17.4 | 19.4 |
| Small grain grazing | 16.8 | 17.4 | 15.5 | 15.1 |
| Wheat | 50.4 | 50.8 | 46.0 | 45.2 |
| Canola | 8.8 | 9.4 | 6.9 | 7.1 |
| Rooibos | 38.4 | 37.4 | 41.8 | 41.7 |

### burn_scars
| Class | SAT | SAT finetuned | Web | Web finetuned |
|---|---|---|---|---|
| Not burned | 93.5 | 93.8 | 92.4 | 92.5 |
| Burn scar | 57.3 | 58.6 | 49.9 | 50.0 |

### m-cashew-plant
| Class | SAT | SAT finetuned | Web | Web finetuned |
|---|---|---|---|---|
| Well-managed plantation | 9.2 | 9.6 | 5.3 | 7.6 |
| Poorly managed plantation | 49.4 | 49.4 | 47.3 | 47.3 |
| Non-plantation | 15.7 | 16.8 | 16.3 | 18.3 |
| Residential | 28.2 | 28.9 | 32.8 | 32.9 |
| Background | 46.6 | 47.0 | 45.3 | 45.7 |
| Uncertain | 0.1 | 0.0 | 0.0 | 0.0 |

### pastis
| Class | SAT | SAT finetuned | Web | Web finetuned |
|---|---|---|---|---|
| Background | 56.3 | 57.1 | 55.3 | 54.8 |
| Meadow | 36.3 | 35.9 | 33.6 | 33.3 |
| Soft winter wheat | 30.9 | 31.7 | 28.2 | 28.8 |
| Corn | 26.4 | 27.5 | 23.0 | 22.9 |
| Winter barley | 11.1 | 11.9 | 6.5 | 6.4 |
| Winter rapeseed | 20.6 | 20.1 | 13.5 | 12.8 |
| Spring barley | 3.4 | 0.7 | 0.0 | 0.0 |
| Sunflower | 7.8 | 6.2 | 7.5 | 6.3 |
| Grapevine | 24.7 | 23.1 | 24.8 | 24.1 |
| Beet | 19.5 | 23.9 | 9.3 | 11.7 |
| Winter triticale | 0.1 | 0.6 | 0.3 | 0.8 |
| Winter durum wheat | 14.3 | 16.2 | 10.8 | 10.6 |
| Fruits, vegetables, flowers | 7.3 | 5.2 | 8.0 | 8.3 |
| Potatoes | 0.0 | 0.9 | 0.0 | 0.0 |
| Leguminous fodder | 2.2 | 1.0 | 0.4 | 0.5 |
| Soybeans | 5.6 | 7.6 | 1.6 | 2.4 |
| Orchard | 7.6 | 9.0 | 7.5 | 5.0 |
| Mixed cereal | 0.0 | 0.1 | 0.0 | 0.0 |
| Sorghum | 0.0 | 0.0 | 0.0 | 0.2 |

## Files
Not in git: `results/web-vs-sat/` on the Mac and the GPU server. Every pair, and the boundary and interior scores, are in
`results/web-vs-sat/segmentation/<task>.md`. The satellite classification scores are in `results/ema999-10ep/` and `results/ema999-10ep-baselines/`.
Script: `benchmarking/scripts/web-vs-sat-eval.sh`.
