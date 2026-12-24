# What does DINOv3 miss on m-SA-crop-type?

- **Date:** 2026-12-23
- **For:** `docs/plans/dino-panopticon-all-datasets.md`, before Phase 2, and the later fusion plan
- **Builds on:** [dino-panopticon-feature-diagnosis.md](../results/dino-panopticon-feature-diagnosis.md)
- **Method:** analysis scripts, not in the repository. Patterns were looked for on valid and checked on test.

## Answer
**DINOv3 misses the reflectance outside RGB, shortwave infrared (SWIR) most of all.** Adding only the 12 band means of
each patch to DINOv3's tokens, expanded nonlinearly, gains as much as adding Panopticon.

## 1. What has to be added to DINOv3

Same linear head and settings for all rows, one seed. "Expanded": log band means of the patch, turned into 768 fixed random
cosine features. Gain in mIoU points over DINOv3 (35.2 / 31.9), 95% interval over places.

| Added to DINOv3 | valid | test |
|---|---|---|
| Panopticon, all bands | +2.2 [+1.3, +3.1] | +2.6 [+1.9, +3.3] |
| **12 band means, expanded** | **+2.5 [+2.0, +3.0]** | **+2.6 [+2.1, +3.1]** |
| 9 extra band means, expanded | +2.2 [+1.8, +2.7] | +2.2 [+1.8, +2.7] |
| RGB means, expanded | +0.2 [−0.1, +0.5] | +0.5 [+0.2, +0.8] |
| 12 band means, not expanded | +0.4 [+0.3, +0.5] | +0.3 [+0.2, +0.4] |
| 12 bands expanded, with texture in the patch | +1.6 [+1.2, +2.1] | +2.0 [+1.6, +2.4] |
| Panopticon and expanded bands, texture, surroundings | +2.8 [+1.9, +3.7] | +3.3 [+2.5, +4.1] |

- The expansion matters: a linear head cannot use ratios or thresholds of raw bands.
- Texture did not help. In that test it shares the 768 features with the band means, so this is weak evidence.
- The band means **alone** reach only 21.9 / 21.0. DINOv3 supplies most of the information.

## 2. Which bands

Gain over DINOv3, expanded, valid / test:

| Group | Only this group | All 9 extra bands without it |
|---|---|---|
| all 9 extra bands | +2.2 / +2.2 | |
| SWIR (B11, B12) | +0.8 / +0.7 | **+0.8 / +1.3** |
| Red edge (B5, B6, B7) | +0.4 / +0.7 | +1.8 / +1.5 |
| B1, B9 | +0.3 / +0.4 | +2.1 / +2.1 |
| Near infrared (B8, B8A) | +0.1 / +0.1 | +2.1 / +2.1 |

Near infrared adds little although DINOv3's tokens do not hold it well: red edge B6 and B7 carry almost the same signal.
No group alone gets close to all nine, so it is the combination that counts.

## 3. Which fields

A field is a connected area of one crop in one tile, at least 2.56 ha: 9,677 on valid, 10,333 on test. A field counts as
right if most of its pixels are.

| | valid | test |
|---|---|---|
| DINOv3 right | 43.9% | 44.0% |
| DINOv3 + Panopticon right | 46.1% | 46.8% |
| Of the fields DINOv3 gets wrong, joined is right on | 12.6% | 14.1% |
| Of the fields DINOv3 gets right, joined is wrong on | 11.2% | 11.6% |

Confusions of DINOv3 that joining removes more often than it adds, on both splits (removed : new):

| True crop → DINOv3 says | valid | test |
|---|---|---|
| Small grain grazing → wheat | 131 : 74 | 125 : 64 |
| Lucerne/medics → wheat | 73 : 51 | 83 : 34 |
| Fallow → weeds | 87 : 39 | 54 : 37 |

By crop, canola (11.7 → 17.0% / 9.0 → 16.6%), lucerne/medics (33.6 → 39.2 / 33.6 → 39.5) and fallow (27.8 → 33.7 /
28.4 → 31.8) gain most. Weeds do not gain.

**The spectrum explains part of it.** How well the mean spectrum of a field separates two crops (AUC on test, 0.5 is
chance, classifier fitted on valid):

| Pair | RGB | RGB + red edge, NIR | RGB + SWIR | All 12 |
|---|---|---|---|---|
| Lucerne/medics, wheat | 0.68 | 0.70 | **0.79** | 0.81 |
| Small grain grazing, wheat | 0.59 | 0.62 | **0.66** | 0.67 |
| Canola, wheat | 0.67 | 0.71 | 0.70 | 0.77 |
| Planted pastures, wine grapes | 0.56 | **0.72** | 0.62 | 0.73 |
| Fallow, weeds | 0.61 | 0.61 | 0.62 | 0.62 |
| Lucerne/medics, planted pastures | 0.57 | 0.59 | 0.58 | 0.60 |

**Most errors are not about bands.** Both models fail on about half of all fields, and pairs such as fallow and weeds stay
close to chance with all 12 bands. A likely reason, not tested: one date does not show how a crop grows.

What did not explain it: within a crop, the fields that joining fixes have no clear difference in brightness, texture,
greenness or moisture that holds on both splits. They are somewhat smaller.

## 4. Which crops gain from joining

**Clearly four of nine: canola, lucerne/medics, wine grapes and wheat.** IoU per crop, valid / test, mean of three seeds.
The gain is DINOv3 + Panopticon minus DINOv3 with its 95% interval over places; bold if the interval excludes 0. A crop
counts as "yes" only if that holds on both splits, because nine crops are nine comparisons.

| Crop | DINOv3 | Panopticon | Joined | Gain on valid | Gain on test | Helps? |
|---|---|---|---|---|---|---|
| Canola | 8.0 / 8.8 | 13.0 / 10.3 | 15.3 / 13.7 | **+7.4 [+3.7, +11.0]** | **+4.9 [+2.6, +7.6]** | yes |
| Lucerne/medics | 30.9 / 28.1 | 28.3 / 26.0 | 33.6 / 31.6 | **+2.8 [+0.4, +5.1]** | **+3.5 [+1.6, +5.3]** | yes |
| Wine grapes | 70.6 / 62.6 | 66.5 / 53.9 | 72.6 / 66.0 | **+2.0 [+0.8, +3.3]** | **+3.5 [+1.2, +6.0]** | yes |
| Wheat | 49.5 / 50.4 | 47.0 / 49.6 | 51.2 / 53.9 | **+1.7 [+0.2, +3.2]** | **+3.5 [+2.3, +4.6]** | yes |
| Small grain grazing | 17.4 / 16.8 | 13.8 / 14.3 | 18.9 / 18.8 | +1.5 [−0.2, +3.2] | **+1.9 [+0.4, +3.7]** | probably |
| Fallow | 24.2 / 28.1 | 26.1 / 25.0 | 27.5 / 29.2 | **+3.4 [+0.9, +5.9]** | +1.1 [−0.4, +2.6] | unclear |
| Rooibos | 50.7 / 38.4 | 46.7 / 39.4 | 50.4 / 41.6 | −0.3 [−3.9, +3.0] | **+3.2 [+0.4, +6.2]** | unclear |
| Planted pastures | 38.6 / 32.7 | 33.5 / 27.8 | 39.8 / 33.3 | +1.2 [−0.8, +3.5] | +0.7 [−1.1, +2.3] | not clearly |
| Weeds | 26.6 / 21.5 | 24.2 / 18.8 | 27.4 / 22.0 | +0.7 [−1.7, +3.1] | +0.5 [−0.9, +2.1] | not clearly |

- For the four "yes" crops, joined is also clearly better than Panopticon alone, on both splits.
- **Canola and lucerne/medics gain recall** (+9.9 / +7.7 and +4.8 / +5.6 points): more of the crop is found.
- **Wheat and wine grapes gain precision** (+3.3 / +4.3 and +2.3 / +3.1 points): fewer false alarms. For wheat this fits
  section 3, where joining removes lucerne/medics and small grain grazing that DINOv3 calls wheat.
- No crop clearly gets worse.
- For no crop does DINOv3 + Panopticon clearly beat DINOv3 + expanded band means (one seed) on both splits. Fallow comes
  closest: +2.8 [+0.4, +5.3] on valid, +0.5 [−1.3, +2.5] on test.
- Canola stays poor in absolute terms. It covers less than 4% of the labelled pixels, in 38 / 53 places.

## 5. Examples

![Eight fields that joining fixes and one that it breaks](sa-crop-what-dino-misses.png)

Picked by rule from valid: fields of at least 4 patches with the named confusion that the joined head gets right, one per
place, evenly spaced in name order; the last row is a counter-example. The outline marks the field. The right-hand plots show
its spectrum with the middle half of the two crops' fields. The bands of the crops overlap a lot, also because dates are mixed.

## Limits
- One dataset, one region, one seed for every head of sections 1 and 2, and for band means in section 4 (seeds differ by 0.1 point in the main results).
- Wavelength groups differ in their number of bands.
- That expanded band means match Panopticon here does not mean Panopticon learned nothing more; it means that this task,
  with a linear head and DINOv3 beside it, does not show it.

## What it suggests
- **A cheap baseline for every dataset with extra bands:** DINOv3 + expanded band means. If Panopticon does not beat it, its
  value there is only access to the bands.
- For fusion, feeding the extra bands in directly is a serious alternative to a second large model.
