# Pixel-scale sweep on the frozen backbone: does DINOv3-SAT want Sentinel-2 tiles enlarged?

- **Date:** 2026-12-20 (runs on 2026-12-18)
- **Plan:** [pixel-scale-sweep-frozen-backbone.md](../plans/pixel-scale-sweep-frozen-backbone.md)
- **Question:** DINOv3-SAT was pretrained on 0.6 m imagery. Is it held back on 10 m Sentinel-2 because objects
  are too small in pixels, so that showing the same tile larger would help?
- **Status:** stopped early on request. All settings up to 224 px on five tasks; 448 px on m-eurosat (both
  arms) and m-bigearthnet (whole tile only). See "What was not run".

## Result

**Enlarging a tile from its native size to 224 px helps a little. Enlarging it further does not. The gain
comes mostly from the larger number of tokens, not from the larger pixels.**

- **Native size to 224 px, whole tile:** the linear probe gains 3.4 points on m-eurosat. On m-bigearthnet and
  benv2 it gains 2.7 and 2.3 points of mAP, but only 1.0 and 1.4 points of micro-F1, the main metric, which is
  under the 1.5-point noise floor. On m-brick-kiln (+1.2) and m-so2sat (+0.6) the change is within noise.
- **224 px to 448 px, whole tile (two tasks):** flat. m-eurosat −0.7 points, m-bigearthnet +0.6 micro-F1 and
  +0.1 mAP.
- **Windows (tokens per pass fixed at 7 × 7):** no gain from pixel scale on m-eurosat (93.2 to 93.7 across a
  4× range), on benv2 or on m-so2sat. A gain in mAP on m-bigearthnet (+2.2). A loss of 2.4 points on
  m-brick-kiln.
- **m-so2sat needs no enlargement at all:** at native size, a 2 × 2 patch grid, it scores 54.50 ± 0.62; at
  224 px, a 14 × 14 grid, 55.10 ± 0.81.

By the plan's decision rule this is between two rows: "A rises, B is flat or falls" up to 224 px, clearly so
only on m-eurosat, and "flat above 224 px". It is not the row "A and B both rise", which was the one that
would have called for an input fix.

What it means for the resolution question: **the 224 px input the baseline already uses captures what
enlargement can give the frozen model.** The mismatch between 0.6 m pretraining and 10 m data is not what
holds the frozen baseline down at 224 px. What does cost 1 to 3 points is a coarse token grid: a native-size
tile is only 4 to 64 tokens. The LoRA finetuning trains in that regime (128 px tiles, 8 × 8 tokens); whether
training with more tokens per tile would help is not tested here.

![Linear-probe score against enlargement, per task and arm](pixel-scale-sweep.png)

Each panel spans 5.2 points, so slopes can be compared between panels. Bars are ± one sample std over three
seeds. The whole-tile point at 224 px is the existing baseline.

## Setup

Frozen DINOv3-SAT ViT-L/16 (`dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth`), RGB only (`--fixed-rgb`, satellite
mean/std). A tile is resized in one step with the bilinear resize of `benchmarking/data_s2.py`. Enlarging adds
no information, so a gain from it is the model's preference, not extra content.

| Arm | What the model sees | Changes with enlargement | Stays fixed |
|---|---|---|---|
| A, whole tile | the tile resized to S px, one pass | pixel scale and token count together | information |
| B, windows | the tile resized to S px, cut into 112 px windows, one pass per window, features averaged | pixel scale, number of windows | information, tokens per pass (7 × 7) |

Enlargement is S divided by the native side: 64 px for m-eurosat and m-brick-kiln, 32 px for m-so2sat, 120 px
for m-bigearthnet and benv2. All are 10 m per pixel.

Probes as in the baseline: kNN once, linear probe with seeds 0, 1 and 2 (mean ± sample std), hyperparameters
chosen on the validation split, default learning-rate grid, `--multilabel` for m-bigearthnet and benv2.

## Test scores (%)

### Arm A: whole tile

| Task | Input | Enlargement | Tokens | kNN | Linear |
|---|---|---|---|---|---|
| m-eurosat | 64 px | 1× | 16 | 84.30 | 91.80 ± 0.36 |
| m-eurosat | 224 px | 3.5× | 196 | 87.40 | 95.23 ± 0.21 |
| m-eurosat | 448 px | 7× | 784 | 86.70 | 94.53 ± 0.15 |
| m-brick-kiln | 64 px | 1× | 16 | 91.59 | 96.43 ± 0.55 |
| m-brick-kiln | 224 px | 3.5× | 196 | 93.59 | 97.67 ± 0.12 |
| m-so2sat | 32 px | 1× | 4 | 45.74 | 54.50 ± 0.62 |
| m-so2sat | 224 px | 7× | 196 | 46.15 | 55.10 ± 0.81 |

| Task | Input | Enlargement | Tokens | kNN micro-F1 | kNN mAP | Linear micro-F1 | Linear mAP |
|---|---|---|---|---|---|---|---|
| m-bigearthnet | 128 px | 1.07× | 64 | 61.84 | 60.26 | 63.61 ± 0.18 | 66.15 ± 0.23 |
| m-bigearthnet | 224 px | 1.87× | 196 | 64.32 | 63.48 | 64.65 ± 0.18 | 68.85 ± 0.22 |
| m-bigearthnet | 448 px | 3.73× | 784 | 64.35 | 64.24 | 65.28 ± 0.12 | 68.97 ± 0.08 |
| benv2 | 128 px | 1.07× | 64 | 70.04 | 61.41 | 71.80 ± 0.10 | 64.06 ± 0.07 |
| benv2 | 224 px | 1.87× | 196 | 71.31 | 63.66 | 73.16 ± 0.06 | 66.31 ± 0.03 |

### Arm B: 112 px windows, features averaged

| Task | Input | Enlargement | Windows | kNN | Linear |
|---|---|---|---|---|---|
| m-eurosat | 112 px | 1.75× | 1 | 88.30 | 93.23 ± 0.06 |
| m-eurosat | 224 px | 3.5× | 4 | 88.40 | 93.70 ± 0.00 |
| m-eurosat | 448 px | 7× | 16 | 86.20 | 93.40 ± 0.26 |
| m-brick-kiln | 112 px | 1.75× | 1 | 91.29 | 96.90 ± 0.35 |
| m-brick-kiln | 224 px | 3.5× | 4 | 88.29 | 94.46 ± 0.15 |
| m-so2sat | 112 px | 3.5× | 1 | 48.28 | 55.85 ± 1.14 |
| m-so2sat | 224 px | 7× | 4 | 45.54 | 56.90 ± 1.17 |

| Task | Input | Enlargement | Windows | kNN micro-F1 | kNN mAP | Linear micro-F1 | Linear mAP |
|---|---|---|---|---|---|---|---|
| m-bigearthnet | 112 px | 0.93× | 1 | 60.75 | 58.40 | 62.20 ± 0.30 | 63.71 ± 0.41 |
| m-bigearthnet | 224 px | 1.87× | 4 | 62.71 | 63.88 | 62.77 ± 0.11 | 65.91 ± 0.07 |
| benv2 | 112 px | 0.93× | 1 | 69.61 | 61.08 | 71.34 ± 0.08 | 63.56 ± 0.23 |
| benv2 | 224 px | 1.87× | 4 | 70.19 | 62.59 | 72.02 ± 0.07 | 63.66 ± 0.12 |

Other readings:

- **Whole tile against windows at 224 px:** the whole tile is ahead on the linear probe on four tasks, by 1.1
  to 3.2 points of the main metric (m-so2sat is the exception, within noise). Tokens that attend to each other
  across the tile are worth more than the same pixels seen in four separate passes.
- **m-brick-kiln loses with windows** (−2.4 linear, −3.0 kNN from one window to four). A kiln is a small
  object. The likely reason is that it falls in one window and the average over four windows dilutes it; this
  is an effect of the averaging, not of pixel scale.
- **For the 120 px tasks the one-window point is a slight shrink** (0.93×), so arm B there compares "slightly
  shrunk" with 1.87×, not two enlargements.

## Checks

- **Nothing was re-run or overwritten.** The 224 px whole-tile rows are the baseline's cached features. Their
  scores match the Satellite column of [sat-vs-web-backbone.md](sat-vs-web-backbone.md) to the digit on all
  five tasks.
- **The new m-bigearthnet 128 px row matches** the "Baseline 128" row of
  [input-size-sweep.md](../research/input-size-sweep.md) to the digit (that run used a separate `--out`; this
  one uses the new `-size128` folder name).
- **Learning rate at the top of the grid (1.0):** all three seeds of m-bigearthnet 128 px whole and 224 px
  windows; two of three for m-bigearthnet 112 px windows; one seed each for m-bigearthnet 224 px whole,
  m-brick-kiln 64 px whole and m-brick-kiln 224 px windows. For m-bigearthnet 128 px the earlier sweep found a
  wider grid changed the scores by under 0.15 points. The window runs were not checked with a wider grid.
- No run failed.

## What was not run

The sweep was stopped on request after about 4 hours; the full plan needed about 23.

| Planned | Status |
|---|---|
| m-bigearthnet 448 px, windows | not run |
| m-so2sat 448 px, both arms | not run |
| m-brick-kiln 448 px, both arms | not run |
| benv2 448 px, both arms | dropped: same tile size and label type as m-bigearthnet |
| m-eurosat 896 px, both arms | dropped: m-eurosat is already flat from 224 to 448 px |

So "flat above 224 px" rests on two tasks for the whole tile and on one task (m-eurosat) for windows.

## Limits

- One model, RGB only, the frozen backbone. Nothing here says how a finetuned model behaves.
- Test sets are about 1,000 tiles (benv2: 4,000); no paired intervals. A single-task difference under about
  1.5 points is noise. On the two multi-label tasks the gain from native size to 224 px is above that in mAP
  and below it in micro-F1.
- The two arms differ in more than token count: windows do not attend to each other, each sees a quarter of
  the tile or less, and the tile feature is an average. Only the trend within an arm is used.
- At 7× the bilinear enlargement is very smooth, unlike sharp 0.6 m imagery. A flat or falling score at high
  enlargement can come from that and not from scale. Another resize method was not tried.
- Resolution is not separated from sensor. That needs the degraded high-resolution test (blur and downsample
  a 0.1 to 1 m task), which is not planned.
- A flat result says enlargement at inference does not help the frozen model. It does not say that training at
  a larger size, or with a smaller patch, would not.

## Reproduce

```bash
BD=~/dataset/geobench/classification_v1.0
W=weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
B=dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff-fixedrgb
# Whole tile at 448 px (batch size lowered for memory); the folder name ends in -size448.
python benchmarking/scripts/extract_features.py --task m-eurosat --benchmark-dir $BD --fixed-rgb \
    --weights $W --size 448 --batch-size 8
# Windows: the tile at 448 px, cut into 112 px windows; the folder name ends in -size448-win112.
python benchmarking/scripts/extract_features.py --task m-eurosat --benchmark-dir $BD --fixed-rgb \
    --weights $W --size 448 --window 112 --batch-size 16
python benchmarking/scripts/evaluate.py --task m-eurosat --features features/m-eurosat/$B-size448 --seed 0
python benchmarking/scripts/evaluate.py --task m-eurosat --features features/m-eurosat/$B-size448 --seed 1 --skip-knn
python benchmarking/scripts/evaluate.py --task m-eurosat --features features/m-eurosat/$B-size448 --seed 2 --skip-knn
python benchmarking/scripts/compare_results.py --baseline $B --finetuned $B-size448 --tasks m-eurosat
```

Sizes used: the native side rounded up to a multiple of 16 (64, 32, 128), 112, 224 and 448. At 224 px the
folder name has no size suffix (`$B` whole, `$B-win112` windows). For m-bigearthnet and benv2 add
`--multilabel` to the `evaluate.py` calls; benv2 takes no `--benchmark-dir`. `compare_results.py` labels its
columns "Baseline" and "Finetuned"; here they are the 224 px whole tile and the variant.

Speed on MPS: 11 images per second at 224 px, 3 at 448 px, 0.6 at 896 px.

Logs: `results/logs/<task>-pixelscale.log`. Features and `results/summary.csv` are not in git. The chart was
drawn from `results/summary.csv` with a one-off matplotlib script that is not in the repository.
