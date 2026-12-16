# Original DINOv3-SAT vs finetuned weights: Sentinel-2 classification

- **Date:** 2026-12-16
- **Plan:** [s2-classification-baseline-vs-finetuned.md](../plans/s2-classification-baseline-vs-finetuned.md)
- **Status:** single-label tasks done (Phase 2). Multi-label tasks (m-bigearthnet, BigEarthNet V2, TreeSatAI)
  are added in later phases.

## Result so far

On the three single-label tasks the finetuned weights are **not better** than the original weights. The linear
probe is unchanged within noise on all three. kNN moves up by 1.0–1.5 points on m-eurosat and m-brick-kiln,
which is within the noise of a 1,000-sample test set, and drops by 4.3 points on m-so2sat.

## Models

| | Weights | Input |
|---|---|---|
| Baseline | `dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth` (ViT-L, SAT-493M), unchanged | RGB only, fixed scale (the RGB the finetuned model sees) |
| Finetuned | the same backbone + `weights/finetuned/lora3-rgbfrozen-nodrop-anchor`, EMA teacher at step 2000 (LoRA in 3 blocks, RGB patch embedding frozen, no band dropout, anchor weight 1.0) | 12 Sentinel-2 bands |

## Test accuracy (%)

Hyperparameters are chosen on the validation split. kNN is run once; the linear probe is run with seeds 0, 1
and 2 and shown as mean ± sample std. Delta is finetuned minus baseline, in points.

| Task | Method | Baseline | Finetuned | Delta (points) |
|---|---|---|---|---|
| m-eurosat | knn | 87.40 | 88.40 | +1.00 |
| m-eurosat | linear | 95.23 ± 0.21 (3 seeds) | 95.07 ± 0.35 (3 seeds) | -0.17 |
| m-brick-kiln | knn | 93.59 | 95.10 | +1.51 |
| m-brick-kiln | linear | 97.67 ± 0.12 (3 seeds) | 96.97 ± 0.12 (3 seeds) | -0.70 |
| m-so2sat | knn | 46.15 | 41.89 | -4.26 |
| m-so2sat | linear | 55.10 ± 0.81 (3 seeds) | 54.73 ± 0.41 (3 seeds) | -0.37 |

- m-so2sat is also GEO-Bench-2's So2Sat: GEO-Bench-2 reuses the dataset without modification, so this row
  stands for both benchmarks. It was run from the GEO-Bench copy, not from the GEO-Bench-2 download.

Validation accuracy shows the same pattern on m-so2sat (kNN 45.0 → 41.6, linear about 57.2 → 54.3), so the
kNN drop there is unlikely to be a test-set accident.

## How to read the numbers

- **Test sets are small:** about 1,000 samples per task. One model's accuracy has a standard error of about
  1.0 point at 90% and 1.6 points at 50%. The kNN gains of +1.0 and +1.5 are inside that; the m-so2sat kNN
  drop of 4.3 is roughly twice the standard error of a difference and agrees with validation.
- **The seed std covers the probe only** (initialisation and batch order), not the test-set size. The
  m-brick-kiln linear drop of 0.7 is larger than the seed std but is 7 test images.
- **Missing bands:** m-brick-kiln has no B6 and B9, m-so2sat has no B1 and B9. They are fed as zero (the band
  mean). This run was trained without band dropout, so it never saw a missing band.
- **Processing level:** m-eurosat is L1C; the model was trained on L2A and all tasks are z-scored with the L2A
  statistics.
- **Tile size:** m-so2sat tiles are 32 px, m-eurosat and m-brick-kiln 64 px, all resized to 224; training
  tiles were 128 px.

## Checks

- The baseline on m-eurosat reproduces the earlier manual check: kNN 87.4, linear 95.3 (seed 0) on test.
- The finetuned features are not the baseline features: mean cosine similarity between the two models' CLS
  tokens on the test split is 0.56 (m-eurosat), 0.44 (m-brick-kiln) and 0.67 (m-so2sat). The adapter is
  loaded, and it moves the features a long way from the original ones.
- Both models get the same RGB channels by construction (`RGBOnly` takes the first three channels of the same
  `GeoBenchS2` sample). This was not measured separately.

## Reproduce

```bash
BD=~/dataset/geobench/classification_v1.0
python benchmarking/scripts/extract_features.py --task m-eurosat --benchmark-dir $BD --fixed-rgb \
    --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
python benchmarking/scripts/extract_features.py --task m-eurosat --benchmark-dir $BD \
    --adapter weights/finetuned/lora3-rgbfrozen-nodrop-anchor
python benchmarking/scripts/evaluate.py --task m-eurosat --features features/m-eurosat/<tag> --seed 0
python benchmarking/scripts/evaluate.py --task m-eurosat --features features/m-eurosat/<tag> --seed 1 --skip-knn
python benchmarking/scripts/evaluate.py --task m-eurosat --features features/m-eurosat/<tag> --seed 2 --skip-knn
python benchmarking/scripts/compare_results.py \
    --baseline dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff-fixedrgb \
    --finetuned lora3-rgbfrozen-nodrop-anchor-teacher-step2000 \
    --tasks m-eurosat m-brick-kiln m-so2sat
```

Logs: `results/logs/<task>-s2compare.log`. Features and results are not in git (`features/`, `results/`).
