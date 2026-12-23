# What do DINOv3 and Panopticon features each contain?

- **Date:** 2026-12-23
- **Plan:** [dino-panopticon-feature-diagnosis.md](../plans/dino-panopticon-feature-diagnosis.md)
- **Status:** Phase 1 of 6 done (overlap and per-class use, classification). Band controls, content probes,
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
