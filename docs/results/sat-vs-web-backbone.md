# Satellite vs web DINOv3 backbone on Sentinel-2 classification

- **Date:** 2026-12-17
- **Plan:** [backbone-resolution-mismatch-sat-vs-web.md](../plans/backbone-resolution-mismatch-sat-vs-web.md)
- **Question:** DINOv3-SAT was pretrained on 0.6 m imagery and we use it on 10 m Sentinel-2. Does that
  pretraining still give an advantage at 10 m over a model that never saw satellite imagery?
- **Status:** complete. GEO-Bench: m-eurosat, m-brick-kiln, m-so2sat, m-bigearthnet. GEO-Bench-2: BigEarthNet V2 (`benv2`).

## Result

**Mixed, so this test does not decide it.** The web model is ahead on two tasks and the satellite model on
three. By the plan's decision rule this is the "not decided" row. What it does rule out is "the satellite
model is clearly ahead on most tasks".

- **Web is clearly ahead on m-so2sat:** about +6 points on both probes.
- **Web is far ahead on m-eurosat kNN** (+7.6); the m-eurosat linear probe is level (+0.6).
- **Satellite is ahead on m-brick-kiln, m-bigearthnet and benv2:** by 1.2 to 1.7 points on the linear probe's
  main metric (accuracy or micro-F1), and by 3.9 points on m-bigearthnet mAP.
- **The mean linear-probe difference is +0.5 points for web** (main metric, five tasks), but m-so2sat alone
  carries it. It should not be read as "level".

What this means for the resolution question: a model trained only on web images is within 1 to 2 points of the
satellite model on the land-cover tasks and well ahead on two scene-classification tasks. So the 0.6 m
satellite pretraining gives at most a small advantage at 10 m. Whether resolution is the reason cannot be said
from this test (see Limits).

## Models

| | Weights | Pretraining data | RGB normalisation |
|---|---|---|---|
| Satellite | `dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth` | SAT-493M: 493M Maxar RGB images, 0.6 m | satellite mean/std |
| Web | `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` | LVD-1689M: 1.7B web images | ImageNet mean/std |

Both are ViT-L/16, frozen, distilled from a ViT-7B teacher of their own data. Both see the same input: the
three RGB bands on the fixed reflectance scale of the finetuning preprocessing (`--fixed-rgb`), enlarged to
224 px. Each is normalised with the mean/std it was trained with.

## Test scores (%)

Hyperparameters are chosen on the validation split. kNN is run once; the linear probe is run with seeds 0, 1
and 2 and shown as mean ± sample std. Delta is web minus satellite, in points.

| Task | Method | Metric | Satellite | Web | Delta (points) |
|---|---|---|---|---|---|
| m-eurosat | knn | accuracy | 87.40 | 95.00 | +7.60 |
| m-eurosat | linear | accuracy | 95.23 ± 0.21 | 95.83 ± 0.21 | +0.60 |
| m-brick-kiln | knn | accuracy | 93.59 | 92.99 | -0.60 |
| m-brick-kiln | linear | accuracy | 97.67 ± 0.12 | 96.37 ± 0.25 | -1.30 |
| m-so2sat | knn | accuracy | 46.15 | 52.84 | +6.69 |
| m-so2sat | linear | accuracy | 55.10 ± 0.81 | 61.05 ± 0.35 | +5.95 |
| m-bigearthnet | knn | micro_f1 | 64.32 | 61.14 | -3.18 |
| m-bigearthnet | knn | map | 63.48 | 62.64 | -0.84 |
| m-bigearthnet | linear | micro_f1 | 64.65 ± 0.18 | 63.48 ± 0.24 | -1.16 |
| m-bigearthnet | linear | map | 68.85 ± 0.22 | 64.92 ± 0.63 | -3.93 |
| benv2 | knn | micro_f1 | 71.31 | 69.33 | -1.98 |
| benv2 | knn | map | 63.66 | 61.13 | -2.53 |
| benv2 | linear | micro_f1 | 73.16 ± 0.06 | 71.50 ± 0.29 | -1.66 |
| benv2 | linear | map | 66.31 ± 0.03 | 65.92 ± 0.11 | -0.39 |

The satellite column is the baseline of [s2-baseline-vs-finetuned.md](s2-baseline-vs-finetuned.md), not
re-run; all 14 numbers match that note.

## Checks

- **Normalisation does not drive the linear-probe result.** The web model with satellite normalisation on
  m-bigearthnet, against the web model with ImageNet normalisation: linear −0.36 micro-F1 and +0.08 mAP;
  kNN −1.58 micro-F1 and −2.07 mAP. The linear change is smaller than the satellite–web gap. kNN is more
  sensitive to the normalisation, so the right normalisation matters for the kNN rows.
- **The web model's linear probe is not limited by the learning-rate grid.** It picked 1.0, the top of the
  default grid, in 2 of 3 m-bigearthnet seeds. With a grid up to 20 it picked the same values and gave the
  same scores (`results/satvsweb-lrcheck`).
- **The weights file is the right one.** `load_backbone` accepts only the two known ViT-L file names, and the
  first run (m-eurosat kNN 95.0) is far above chance.

## Limits

- **Resolution is not separated from the other differences in the pretraining data.** The two datasets differ
  in sensor and viewpoint (Maxar nadir imagery vs everyday photos), in size (493M vs 1.7B images) and in
  variety, as well as in ground resolution. A web win does not prove a resolution problem, and a satellite
  win does not prove there is none.
- **No clear pattern by tile size.** The two tasks where web wins are stored at 32 px (m-so2sat) and 64 px
  (m-eurosat), but m-brick-kiln is also 64 px and the satellite model wins there. The BigEarthNet tasks are
  120 px. Task type (scene class vs land-cover mix) is an equally possible explanation.
- One model size, five tasks. Test sets of about 1,000 tiles (benv2: 4,000), so a single-task difference
  under about 1.5 points is within noise; no paired intervals.
- RGB only. This says nothing about the finetuned 12-band model.

## Next step

The test that isolates resolution is the pixel-scale sweep: enlarge a fixed ground footprint 1× to 8× at a
fixed patch grid, satellite model only. If its scores rise steadily with enlargement, the model wants objects
to span more pixels than 10 m data gives it. Not planned yet.

## Reproduce

Web weights: Meta's download form (https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/),
"ViT-L/16 distilled" under LVD-1689M; keep the file name.

```bash
BD=~/dataset/geobench/classification_v1.0
W=weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
TAG=dinov3_vitl16-dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd-fixedrgb-imagenetnorm
python benchmarking/scripts/extract_features.py --task m-eurosat --benchmark-dir $BD --fixed-rgb \
    --norm imagenet --weights $W
python benchmarking/scripts/evaluate.py --task m-eurosat --features features/m-eurosat/$TAG --seed 0
python benchmarking/scripts/evaluate.py --task m-eurosat --features features/m-eurosat/$TAG --seed 1 --skip-knn
python benchmarking/scripts/evaluate.py --task m-eurosat --features features/m-eurosat/$TAG --seed 2 --skip-knn
python benchmarking/scripts/compare_results.py \
    --baseline dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff-fixedrgb --finetuned $TAG \
    --tasks m-eurosat m-brick-kiln m-so2sat m-bigearthnet benv2
```

For m-bigearthnet and benv2, add `--multilabel` to the three `evaluate.py` calls; benv2 takes no
`--benchmark-dir`. `compare_results.py` labels its columns "Baseline" and "Finetuned"; here they are the
satellite and the web model. The normalisation check is the same with `--norm sat` (feature folder without
`-imagenetnorm`). The learning-rate check adds `--lrs 0.1 0.2 0.5 1 2 5 10 20 --out results/satvsweb-lrcheck`.

Logs: `results/logs/<task>-satvsweb.log`. Features and results are not in git.
