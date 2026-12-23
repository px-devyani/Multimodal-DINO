# What do DINOv3 and Panopticon features each contain?

- **Date:** 2026-12-23
- **Plan:** [dino-panopticon-feature-diagnosis.md](../plans/dino-panopticon-feature-diagnosis.md)
- **Status:** Phases 1 and 2 of 6 done (overlap, per-class use, band controls; classification). Content probes,
  perturbations and segmentation are still to come.

## Phase 1: overlap and per-class use

### Result so far

1. **The two models share about half to three quarters of their (linear) content.** Panopticon explains 47–62% of
   DINOv3's feature variance, DINOv3 41–76% of Panopticon's.
2. **Joining helps clearly on the two BigEarthNet tasks and not beyond Panopticon on m-so2sat, m-eurosat and
   m-brick-kiln.** This agrees with the published linear probe.
3. **Panopticon owns 7 of 17 m-so2sat classes, DINOv3 none.** Most are defined by surface material: bare rock or
   paved (+40 points of F1), bare soil, low plants, water.
4. **On BigEarthNet the gain is not explained by classes.** Joining adds about 3 mAP points on m-bigearthnet, yet
   only 2 of 43 classes have an owner, about what chance gives. The models are right on different *tiles* of the
   same classes: 14% of decisions are right for DINOv3 only and 14% for Panopticon only.
5. **DINOv3's class strengths from the first look are not confirmed.** Compact high rise and scattered trees looked
   like DINOv3 classes on test; on valid the differences are −2.8 and +4.0 with intervals that include 0. The
   first look also compared recall, which rewards predicting a class too often; F1 does not.

### Scores

Ridge probe, %. Accuracy; mAP for the last two tasks. Each cell is valid / test. "Unique" is the part of a model's
features the other cannot predict linearly.

| Task | DINOv3 | Panopticon | Joined | Unique DINOv3 | Unique Panopticon |
|---|---|---|---|---|---|
| m-eurosat | 96.8 / 97.2 | 98.2 / 98.1 | 97.4 / 97.4 | 21.2 / 21.6 | 46.9 / 45.9 |
| m-brick-kiln | 97.8 / 97.4 | 97.4 / 96.9 | 98.1 / 97.3 | 68.6 / 68.3 | 66.4 / 66.4 |
| m-so2sat | 55.2 / 57.7 | 63.2 / 63.6 | 62.9 / 64.8 | 12.5 / 11.5 | 28.4 / 28.7 |
| m-bigearthnet | 69.2 / 70.0 | 68.7 / 69.3 | 72.0 / 72.7 | 26.2 / 24.7 | 21.4 / 21.8 |
| benv2 | 73.2 / 67.6 | 72.6 / 68.5 | 74.8 / 69.8 | 25.1 / 20.3 | 26.0 / 25.9 |

Guessing the larger class gives 66.4 on m-brick-kiln, so there the unique parts carry next to nothing about the
label. Guessing gives 10 on m-eurosat and 5.9 on m-so2sat.

### Differences, with 95% paired bootstrap intervals (points)

| Task | Split | Panopticon − DINOv3 | Joined − DINOv3 | Joined − Panopticon |
|---|---|---|---|---|
| m-eurosat | valid | **+1.4 [+0.3, +2.5]** | +0.6 [−0.6, +1.7] | **−0.8 [−1.6, −0.1]** |
| | test | +0.9 [−0.2, +2.0] | +0.2 [−0.8, +1.3] | −0.7 [−1.6, +0.1] |
| m-brick-kiln | valid | −0.4 [−1.4, +0.5] | +0.3 [−0.3, +0.9] | +0.7 [−0.1, +1.6] |
| | test | −0.5 [−1.5, +0.4] | −0.1 [−0.8, +0.5] | +0.4 [−0.5, +1.3] |
| m-so2sat | valid | **+8.0 [+5.0, +10.9]** | **+7.7 [+5.0, +10.3]** | −0.3 [−2.1, +1.3] |
| | test | **+5.9 [+2.7, +8.7]** | **+7.1 [+4.5, +9.7]** | +1.2 [−0.7, +3.1] |
| m-bigearthnet | valid | −0.5 [−1.7, +0.7] | **+2.8 [+1.9, +3.5]** | **+3.3 [+2.4, +4.2]** |
| | test | −0.7 [−2.0, +0.5] | **+2.8 [+1.9, +3.5]** | **+3.4 [+2.5, +4.4]** |
| benv2 | valid | −0.6 [−1.8, +0.3] | **+1.6 [+1.1, +2.1]** | **+2.3 [+1.5, +3.0]** |
| | test | +0.9 [−1.2, +2.7] | **+2.3 [+0.9, +3.8]** | **+1.4 [+0.3, +3.2]** |

Bold: the interval excludes 0.

### Overlap of features and of errors

R² is the share of one model's feature variance that a linear map of the other explains (valid / test). The right
half splits the valid decisions by which model gets them right. For the two multi-label tasks a decision is a
(tile, class) pair that is positive or that at least one model predicts.

| Task | DINOv3 from Panopticon | Panopticon from DINOv3 | Both | Only DINOv3 | Only Panopticon | Neither |
|---|---|---|---|---|---|---|
| m-eurosat | 0.53 / 0.52 | 0.56 / 0.56 | 95.9 | 0.9 | 2.3 | 0.9 |
| m-brick-kiln | 0.54 / 0.55 | 0.65 / 0.66 | 96.5 | 1.3 | 0.9 | 1.3 |
| m-so2sat | 0.47 / 0.47 | 0.42 / 0.41 | 47.7 | 7.5 | 15.5 | 29.3 |
| m-bigearthnet | 0.59 / 0.59 | 0.71 / 0.71 | 41.6 | 14.1 | 14.2 | 30.0 |
| benv2 | 0.62 / 0.61 | 0.76 / 0.76 | 51.8 | 11.2 | 11.1 | 25.9 |

On m-so2sat at least one model is right on 70.7% of the valid tiles, the joined probe on 62.9%. The 70.7% is an
upper bound a real fusion cannot be expected to reach, because part of "only one is right" is luck.

### Classes with an owner

A class is owned if the interval excludes 0 on valid and the sign is the same on test. F1, or average precision for
the last two tasks. Difference = Panopticon − DINOv3.

| Task (classes tested) | Class | Owner | Difference on valid | Difference on test |
|---|---|---|---|---|
| m-so2sat (17) | Bare rock or paved | Panopticon | +39.7 [+26.5, +53.1] | +34.7 [+20.1, +48.7] |
| | Open low rise | Panopticon | +13.0 [+2.1, +23.3] | +3.3 [−7.6, +13.6] |
| | Bare soil or sand | Panopticon | +12.9 [+0.8, +27.2] | +1.9 [−9.2, +13.6] |
| | Lightweight low rise | Panopticon | +12.1 [+2.2, +22.5] | +12.7 [+4.0, +21.9] |
| | Heavy industry | Panopticon | +11.7 [+3.3, +20.4] | +7.7 [−0.3, +15.5] |
| | Low plants | Panopticon | +9.4 [+2.1, +17.5] | +14.5 [+7.9, +21.5] |
| | Water | Panopticon | +6.4 [+1.9, +12.1] | +7.9 [+2.5, +13.8] |
| m-eurosat (10) | Herbaceous vegetation | Panopticon | +4.1 [+0.5, +8.1] | +2.5 [+0.6, +4.9] |
| | Sea and lake | Panopticon | +3.4 [+0.4, +6.7] | +0.1 [−2.8, +2.8] |
| | Annual crop | Panopticon | +2.9 [+0.8, +5.4] | +2.0 [−1.1, +5.3] |
| m-brick-kiln (2) | none | | | |
| m-bigearthnet (43) | Natural grassland | DINOv3 | −6.9 [−12.9, −1.2] | −3.5 [−10.9, +4.1] |
| | Sea and ocean | DINOv3 | −3.1 [−6.2, −0.6] | −1.1 [−3.5, +1.1] |
| benv2 (19) | Broad-leaved forest | Panopticon | +2.4 [+1.1, +3.9] | +3.3 [+1.8, +4.7] |
| | Mixed forest | Panopticon | +1.4 [+0.0, +2.7] | +2.4 [+1.0, +3.6] |

Strongest evidence, with intervals that exclude 0 on both splits: bare rock or paved, lightweight low rise, low
plants, water; m-eurosat herbaceous vegetation; the two benv2 forest classes.

In "bare rock or paved" the joined probe is below Panopticon alone on both splits (F1 78 vs 85 on valid, 77 vs 84
on test). Adding DINOv3 may dilute it there; no interval was computed for that comparison.

### How to read this

- **91 classes were tested.** If no class differed at all, about 5 valid intervals would still exclude 0 and about
  half of those would keep their sign on test. The 7 of 17 on m-so2sat are well above that, the 2 of 43 on
  m-bigearthnet are not.
- **This does not say the extra bands are the reason.** Panopticon also differs in training data, size and patch
  size. Phase 2 tests the bands.
- **"Material" and "structure" are readings of class names.** Phase 3 measures the content itself.
- **Linear only.** What a linear map cannot predict is not necessarily absent from the other model.
- **A low score of a unique part does not mean the model is useless.** Label information that both models share is
  removed from both unique parts.
- **Some ridge strengths are at the weak end of the grid** (1e-5 times the number of rows: Panopticon on m-so2sat and
  m-brick-kiln, joined on m-eurosat and m-brick-kiln), which is close to no regularisation. Widening the grid from
  1e-3 to 1e-5 moved the model and joined scores by at most 0.6 points.
- **Ridge is not the published probe.** Its scores differ from
  [panopticon-dinov3-fusion.md](panopticon-dinov3-fusion.md) by up to 2.3 points on test, but it ranks the two models and
  the joined probe the same wherever the published gap is above 1 point.

### Method

Features: CLS + mean patch token of each model, cached and standardised per dimension with train statistics. Ridge
strength: picked on a random 20% of train, then refitted on all of train. Unique parts: residuals of a ridge map from
the other model, cross-fitted in 5 folds on train. Bootstrap: 1,000 resamples of tiles, the same for both models; it
covers the choice of evaluation tiles, not of training tiles.

### Reproduce

```bash
python benchmarking/scripts/diagnose_features.py --task m-so2sat \
    --features-a features/m-so2sat/dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff-fixedrgb \
    --features-b features/m-so2sat/panopticon_vitb14-allbands
```

13 to 87 seconds per task with three running at once. All classes of every task: `results/diagnosis/` (not in git).

## Phase 2: is it the extra bands or the second model?

### Result

**Both, and the share depends on the task.** H3 ("Panopticon's gain comes from the non-RGB bands") holds only in part.

1. **The extra bands do help Panopticon itself** on m-so2sat (+3.5 / +4.2 points, valid / test), m-eurosat (+1.2 / +1.1)
   and benv2 (+1.3 / +1.4). On m-bigearthnet only test is clear (+0.8 / +1.3); on m-brick-kiln there is no effect.
2. **Inside the fusion the bands clearly matter on m-so2sat only** (+5.0 / +6.5). On the two BigEarthNet tasks most of
   the ridge gain is already there when Panopticon sees nothing but RGB (+2.2 of +2.8 on m-bigearthnet, valid); what
   the bands add (+0.6 and +0.3) cannot be told from 0.
3. **Panopticon on RGB beats DINOv3 on m-so2sat**: 63.1 against 55.4 with the linear probe. Part of its lead there is
   the model, not the spectrum. The size is uncertain: with ridge it is +4.5 on valid and +1.7 on test, where the
   interval includes 0.
4. **DINOv3 is the better RGB model on the BigEarthNet tasks** (Panopticon RGB − DINOv3: −1.3 / −2.0 and −2.0 / −0.5).
5. **DINOv3 + Panopticon on non-RGB bands only** (RGB to one model, the rest to the other) equals the all-band fusion on
   m-bigearthnet and nearly on benv2, but is about 3 to 4 points worse on m-so2sat.
6. **The bands help where the class is a material or a vegetation type:** bare rock and bare soil on m-so2sat; 8 of 19
   classes on benv2, among them all three forest classes, permanent crops and inland wetlands.

### Linear probe, test (%)

Published probe (`evaluate.py --standardise`), seeds 0, 1, 2, mean ± std. Accuracy; mAP for the last two tasks.

| Task | DINOv3 | Pan. RGB | Pan. non-RGB | Pan. all | DINOv3 + RGB | DINOv3 + non-RGB | DINOv3 + all |
|---|---|---|---|---|---|---|---|
| m-eurosat | 95.67 ± 0.25 | 96.23 ± 0.21 | 95.90 ± 0.46 | **97.93 ± 0.15** | 97.20 ± 0.10 | 97.13 ± 0.21 | 97.40 ± 0.17 |
| m-brick-kiln | 97.73 ± 0.06 | 96.60 ± 0.10 | 95.67 ± 0.15 | 96.30 ± 0.10 | **97.87 ± 0.06** | 97.70 ± 0.17 | 97.43 ± 0.23 |
| m-so2sat | 55.37 ± 0.44 | 63.05 ± 0.57 | 57.03 ± 0.43 | 64.67 ± 0.71 | 62.64 ± 0.21 | 61.73 ± 0.96 | **64.77 ± 0.56** |
| m-bigearthnet | 70.54 ± 0.51 | 68.03 ± 0.20 | 67.55 ± 0.12 | 69.64 ± 0.19 | 71.88 ± 0.09 | **73.20 ± 0.13** | 72.79 ± 0.20 |
| benv2 | 67.90 ± 0.48 | 67.28 ± 0.22 | 64.98 ± 0.98 | 67.52 ± 0.15 | 68.91 ± 0.42 | 68.08 ± 0.87 | **68.95 ± 0.05** |

Micro-F1 of the multi-label tasks:

| Task | DINOv3 | Pan. RGB | Pan. non-RGB | Pan. all | DINOv3 + RGB | DINOv3 + non-RGB | DINOv3 + all |
|---|---|---|---|---|---|---|---|
| m-bigearthnet | 65.56 ± 0.14 | 63.74 ± 0.21 | 64.38 ± 0.35 | 66.09 ± 0.18 | 66.54 ± 0.28 | 68.07 ± 0.22 | **68.11 ± 0.17** |
| benv2 | 73.92 ± 0.19 | 73.45 ± 0.06 | 73.86 ± 0.07 | 74.80 ± 0.17 | 75.04 ± 0.12 | 75.60 ± 0.12 | **75.77 ± 0.08** |

By micro-F1 the bands look more useful in the m-bigearthnet fusion than by mAP: +1.6 points against +0.9.

### The four comparisons, ridge probe

Each comparison subtracts the score of setup A from the score of setup B. "+" joins the features of two models.

| Comparison | Setup A | Setup B | What changes from A to B | Question |
|---|---|---|---|---|
| Extra bands, Panopticon alone | Panopticon on RGB | Panopticon on all bands | Only the bands; DINOv3 is not used | Do the extra bands help Panopticon itself? |
| Second model, same bands | DINOv3 | DINOv3 + Panopticon on RGB | Only the second model; nothing sees an extra band | Does a second model help without new bands? |
| Extra bands in the fusion | DINOv3 + Panopticon on RGB | DINOv3 + Panopticon on all bands | Only the bands Panopticon sees | Do the extra bands still help once both models are there? |
| RGB for Panopticon in the fusion | DINOv3 + Panopticon on non-RGB | DINOv3 + Panopticon on all bands | Only whether Panopticon also sees RGB | Can Panopticon leave RGB to DINOv3? |

**How to read a cell:** B − A in points of accuracy (mAP for the last two tasks); plus means B is better. In brackets, the
95% interval over 1,000 random redraws of the evaluation tiles. Bold: the interval excludes 0. Findings are picked on
valid and confirmed on test, so trust an effect most when both are bold with the same sign.

*Example:* m-so2sat, extra bands in the fusion, test: 64.8 (B) − 58.3 (A) = +6.5.

| Comparison (B − A) | Split | m-eurosat | m-brick-kiln | m-so2sat | m-bigearthnet | benv2 |
|---|---|---|---|---|---|---|
| Extra bands, Panopticon alone: all − RGB | valid | **+1.2 [+0.3, +2.2]** | +0.1 [−0.7, +0.9] | **+3.5 [+0.6, +6.4]** | +0.8 [−0.2, +1.7] | **+1.3 [+0.4, +2.1]** |
| | test | **+1.1 [+0.2, +2.1]** | +0.4 [−0.5, +1.5] | **+4.2 [+1.4, +6.8]** | **+1.3 [+0.3, +2.3]** | **+1.4 [+0.3, +2.9]** |
| Second model, same bands: (DINOv3 + RGB) − DINOv3 | valid | **+1.7 [+0.8, +2.6]** | +0.4 [−0.3, +1.1] | **+2.7 [+0.4, +5.1]** | **+2.2 [+1.4, +2.9]** | **+1.3 [+0.8, +1.7]** |
| | test | +0.6 [−0.1, +1.4] | **+0.9 [+0.2, +1.7]** | +0.6 [−2.0, +3.2] | **+2.1 [+1.3, +2.8]** | **+1.6 [+0.3, +3.0]** |
| Extra bands in the fusion: (DINOv3 + all) − (DINOv3 + RGB) | valid | **−1.1 [−1.9, −0.3]** | −0.1 [−0.7, +0.5] | **+5.0 [+2.6, +7.2]** | +0.6 [−0.1, +1.3] | +0.3 [−0.1, +0.8] |
| | test | −0.4 [−1.3, +0.6] | **−1.0 [−1.7, −0.3]** | **+6.5 [+4.1, +9.0]** | +0.6 [−0.1, +1.3] | +0.7 [−0.8, +2.1] |
| RGB for Panopticon in the fusion: (DINOv3 + all) − (DINOv3 + non-RGB) | valid | −0.7 [−1.6, +0.1] | **−0.5 [−1.0, −0.1]** | **+4.0 [+1.7, +6.4]** | +0.5 [−0.1, +1.3] | **+0.5 [+0.2, +0.8]** |
| | test | +0.2 [−0.7, +1.2] | −0.7 [−1.4, +0.0] | **+3.4 [+0.7, +6.2]** | −0.0 [−0.6, +0.6] | **+0.6 [+0.0, +1.4]** |

**From DINOv3 alone to the full fusion in two steps.** The full fusion changes two things at once, the model and the bands.
Adding them one after the other separates their shares (valid / test, points; bold as above):

| Step | m-eurosat | m-brick-kiln | m-so2sat | m-bigearthnet | benv2 |
|---|---|---|---|---|---|
| 1. Add Panopticon on RGB: a second model, no new bands | **+1.7** / +0.6 | +0.4 / **+0.9** | **+2.7** / +0.6 | **+2.2** / **+2.1** | **+1.3** / **+1.6** |
| 2. Give Panopticon the other bands too: new bands, same models | **−1.1** / −0.4 | −0.1 / **−1.0** | **+5.0** / **+6.5** | +0.6 / +0.6 | +0.3 / +0.7 |
| **Total:** (DINOv3 + all) − DINOv3 | +0.6 / +0.2 | +0.3 / −0.1 | **+7.7** / **+7.1** | **+2.8** / **+2.8** | **+1.6** / **+2.3** |

Same model question without fusion, Panopticon RGB − DINOv3: m-eurosat +0.2 / −0.2, m-brick-kiln −0.5 / −0.9,
m-so2sat **+4.5** / +1.7, m-bigearthnet **−1.3** / **−2.0**, benv2 **−2.0** / −0.5.

### Classes the extra bands help (Panopticon all − Panopticon RGB)

Same rule as in Phase 1. F1, or average precision for the multi-label tasks; valid / test difference in points.

| Task (classes tested) | Better with all bands | Better with RGB only |
|---|---|---|
| m-so2sat (17) | Bare rock or paved +18.2 / +11.3; bare soil or sand +12.9 / +22.0 | – |
| m-eurosat (10) | Annual crop +2.9 / +0.5; pasture +2.0 / +1.1 | – |
| m-brick-kiln (2) | – | – |
| m-bigearthnet (43) | Mineral extraction sites +10.6 / +3.5; salt marshes +8.9 / +8.1 | Beaches, dunes, sands −4.8 / −1.5; estuaries −5.3 / −6.0 |
| benv2 (19) | Inland wetlands +3.9 / +4.1; broad-leaved forest +3.4 / +3.7; permanent crops +3.3 / +2.1; mixed forest +1.8 / +1.0; inland waters +1.5 / +1.5; coniferous forest +1.1 / +0.9; pastures +1.0 / +1.0; arable land +0.6 / +0.9 | – |

The 4 of 43 on m-bigearthnet are near what chance gives; the 8 of 19 on benv2 are not. On m-so2sat, Panopticon RGB
already leads DINOv3 on bare rock or paved (+21.4 / +23.4), so that class gains from the model and from the bands.

### How to read this

- **Same bands is not the same input.** DINOv3 gets RGB on a fixed scale, clipped at reflectance 0.286; Panopticon gets
  unclipped bands, z-scored per task. Some of "the model" may be this preprocessing, for example on bright surfaces
  such as bare rock. This was not tested.
- **The two probes agree on direction, not always on size.** On m-so2sat the bands add 2.1 points to the fusion with the
  linear probe and 6.5 with ridge (test). Ridge scores the DINOv3 + RGB fusion lower than the linear probe does.
- **A subset may be unusual input for Panopticon**, so its RGB-only score is a lower bound on what the model gets from RGB.
- **20 intervals per split were computed in the main table.** One is expected to exclude 0 by chance. Trust the effects
  that are clear on both splits.
- **The ± covers probe seeds only**, not the choice of test tiles.

### Method

All feature sets, also DINOv3 and all-band Panopticon, were extracted again on one machine (RTX PRO 6000) with
full-precision convolutions, into `features/gpu-fullprecision/`. The new all-band test features match the Phase 1 ones to
2e-4. Subsets use the same per-band statistics as the all-band input. Numbers: `results/phase2/` (not in git).

```bash
python benchmarking/scripts/extract_features.py --task m-so2sat --panopticon --panopticon-bands rgb \
    --out features/gpu-fullprecision
F=features/gpu-fullprecision/m-so2sat; D=$F/dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff-fixedrgb
python benchmarking/scripts/diagnose_features.py --task m-so2sat --names dino+rgb dino+all \
    --features-a $D $F/panopticon_vitb14-rgb --features-b $D $F/panopticon_vitb14-allbands
```
