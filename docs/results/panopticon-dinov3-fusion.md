# DINOv3 (RGB) + Panopticon (all Sentinel-2 bands): fused linear probe

- **Date:** 2026-12-21
- **Plan:** [panopticon-dinov3-fusion-probe.md](../plans/panopticon-dinov3-fusion-probe.md)
- **Research:** [dino-rgb-plus-geofm-feature-fusion.md](../research/dino-rgb-plus-geofm-feature-fusion.md)
- **Status:** complete for the five Sentinel-2 classification tasks. Linear probe only.

## Result

Joining Panopticon's all-band features to DINOv3's RGB features **helps on the two multi-label BigEarthNet
tasks and makes no real difference on the three single-label tasks**, where the joined probe lands at or just
below the better of the two models.

- **m-bigearthnet:** +2.0 micro-F1 and +2.3 mAP over the better single model.
- **benv2 (BigEarthNet V2):** +1.0 micro-F1 and +1.1 mAP.
- **m-so2sat:** the joined probe equals Panopticon alone (+0.1), which is 9 points above DINOv3.
- **m-eurosat:** 0.5 below Panopticon alone. **m-brick-kiln:** 0.3 below DINOv3 alone. Both are within the
  noise of a 1,000-tile test set.

Panopticon alone beats DINOv3 alone on four of the five tasks by micro-F1 or accuracy: clearly on m-so2sat
(+9.3) and m-eurosat (+2.3), slightly on the two BigEarthNet tasks (+0.5, +0.9). DINOv3 is ahead on
m-brick-kiln (+1.4) and on mAP for both BigEarthNet tasks.

## Models

| | Weights | Input | Feature width |
|---|---|---|---|
| DINOv3 | `dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth` (ViT-L/16, SAT-493M), frozen | RGB only, fixed scale (`--fixed-rgb`), 224 px | 2048 (CLS + mean patch) |
| Panopticon | `panopticon_vitb14` from torch.hub, repository commit `24a229a` (ViT-B/14), frozen | Every Sentinel-2 band the task has, each z-scored with its mean and std over the task's train split, 224 px | 1536 (CLS + mean patch, last block) |
| Joined | both of the above | | 3584 |

Bands given to Panopticon: 12 for m-eurosat, m-bigearthnet and benv2; 10 for m-brick-kiln (no B6, B9) and
m-so2sat (no B1, B9). B10 is never used. m-so2sat's Sentinel-1 channels are not used.

## Test scores (%)

Linear probe, seeds 0, 1 and 2, mean ± sample std. The learning rate is chosen on the validation split.
Every feature dimension is z-scored with its mean and std over the train split, each model by itself
(`--standardise`). Single-label tasks are scored by accuracy; the multi-label tasks by micro-F1 at a 0.5
threshold (the value the learning rate is chosen on) and by mAP. "Gain" is the joined probe minus the better
single model, in points.

| Task | Metric | DINOv3 RGB | Panopticon all bands | Joined | Gain |
|---|---|---|---|---|---|
| m-eurosat | accuracy | 95.67 ± 0.25 | **97.93 ± 0.15** | 97.40 ± 0.17 | −0.53 |
| m-brick-kiln | accuracy | **97.73 ± 0.06** | 96.30 ± 0.10 | 97.43 ± 0.23 | −0.30 |
| m-so2sat | accuracy | 55.41 ± 0.41 | 64.67 ± 0.71 | **64.81 ± 0.54** | +0.13 |
| m-bigearthnet | micro-F1 | 65.56 ± 0.14 | 66.09 ± 0.18 | **68.11 ± 0.17** | +2.02 |
| m-bigearthnet | mAP | 70.54 ± 0.51 | 69.64 ± 0.19 | **72.79 ± 0.20** | +2.25 |
| benv2 | micro-F1 | 73.91 ± 0.19 | 74.80 ± 0.17 | **75.77 ± 0.08** | +0.97 |
| benv2 | mAP | 67.90 ± 0.48 | 67.52 ± 0.15 | **68.95 ± 0.05** | +1.05 |

### Effect of standardising the features

The earlier DINOv3 numbers ([s2-baseline-vs-finetuned.md](s2-baseline-vs-finetuned.md)) were made without
standardising. Standardising raises DINOv3 on every task, most on the multi-label ones, so the table above
compares all three setups standardised.

| Task | Metric | DINOv3 raw | DINOv3 standardised | Panopticon raw | Panopticon standardised |
|---|---|---|---|---|---|
| m-eurosat | accuracy | 95.23 ± 0.21 | 95.67 ± 0.25 | 97.60 ± 0.00 | 97.93 ± 0.15 |
| m-brick-kiln | accuracy | 97.67 ± 0.12 | 97.73 ± 0.06 | 96.07 ± 0.12 | 96.30 ± 0.10 |
| m-so2sat | accuracy | 55.10 ± 0.81 | 55.41 ± 0.41 | 65.18 ± 0.41 | 64.67 ± 0.71 |
| m-bigearthnet | micro-F1 | 64.65 ± 0.18 | 65.56 ± 0.14 | 66.13 ± 0.16 | 66.09 ± 0.18 |
| m-bigearthnet | mAP | 68.85 ± 0.22 | 70.54 ± 0.51 | 68.66 ± 0.06 | 69.64 ± 0.19 |
| benv2 | micro-F1 | 73.16 ± 0.06 | 73.91 ± 0.19 | 74.50 ± 0.08 | 74.80 ± 0.17 |
| benv2 | mAP | 66.31 ± 0.04 | 67.90 ± 0.48 | 67.69 ± 0.04 | 67.52 ± 0.15 |

## How to read the numbers

- **The seeds only change the probe**, not the features or the test set. The ± is therefore small and does
  not show the sampling noise of the test set. With about 1,000 test tiles, one accuracy number has a
  standard error of roughly 0.5 points near 97% and 1.5 points near 60%. The −0.5 and −0.3 on m-eurosat and
  m-brick-kiln are inside that; the gains on the BigEarthNet tasks (1,000 and 4,000 test tiles, many labels
  per tile) are not.
- **This does not show that the extra bands cause the gain.** The joined probe differs from DINOv3 alone in
  two ways at once: a second model, and the non-RGB bands. Panopticon on RGB only, and on non-RGB bands only,
  were left out of this run; the first would be the control.
- **The two models differ in more than their input.** Panopticon is a ViT-B/14 trained on many sensors,
  DINOv3 a ViT-L/16 trained on RGB satellite images at much finer resolution.
- **m-eurosat is L1C; the other tasks are L2A or mixed.** Per-task statistics absorb the difference for
  Panopticon's input.
- **No chosen learning rate is at an end of the grid** (1e-5 to 1.0) in the standardised runs: they lie
  between 0.001 and 0.1.

## Run time

Apple M5, MPS, batch 32, 224 px. Panopticon extraction ran at 17 to 20 tiles per second: m-eurosat 4 min,
m-brick-kiln 14 min, m-bigearthnet 21 min, benv2 27 min. m-so2sat took 84 min of wall time only because the
Mac slept during it. The probes take a few seconds per seed.

## Commands

```bash
# Panopticon features (the first run downloads its code and 378 MB of weights)
.venv/bin/python benchmarking/scripts/extract_features.py --task m-bigearthnet --panopticon

# The three probes of the main table (add --multilabel for m-bigearthnet and benv2; seeds 0, 1, 2)
D=features/m-bigearthnet/dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff-fixedrgb
P=features/m-bigearthnet/panopticon_vitb14-allbands
.venv/bin/python benchmarking/scripts/evaluate.py --task m-bigearthnet --multilabel --skip-knn --standardise --features $D
.venv/bin/python benchmarking/scripts/evaluate.py --task m-bigearthnet --multilabel --skip-knn --standardise --features $P
.venv/bin/python benchmarking/scripts/evaluate.py --task m-bigearthnet --multilabel --skip-knn --standardise --features $D --features-b $P
```

All numbers are in `results/summary.csv`: the `features` column ends in `-std` for standardised runs and
holds `<dinov3 folder>+<panopticon folder>-std` for the joined probe.
