# Original DINOv3-SAT vs finetuned weights: Sentinel-2 classification

- **Date:** 2026-12-16
- **Plan:** [s2-classification-baseline-vs-finetuned.md](../plans/s2-classification-baseline-vs-finetuned.md)
- **Status:** complete. GEO-Bench: m-eurosat, m-brick-kiln, m-so2sat, m-bigearthnet. GEO-Bench-2: So2Sat (the
  same data as m-so2sat) and BigEarthNet V2 (`benv2`). TreeSatAI was left out, see below.

## Result

On the Sentinel-2 classification tasks of GEO-Bench and GEO-Bench-2 the finetuned weights are **not better**
than the original weights. Of 14 numbers, 4 are higher (all of them kNN) and 10 are lower, including every linear-probe number.

- **Single-label tasks:** the linear probe is unchanged within noise on all three. kNN moves up by 1.0–1.5
  points on m-eurosat and m-brick-kiln, which is within the noise of a 1,000-sample test set, and drops by 4.3
  points on m-so2sat.
- **m-bigearthnet (multi-label):** the finetuned weights are lower on three of the four numbers: linear probe
  micro-F1 −1.2 and mAP −2.4, kNN micro-F1 −1.7. Only kNN mAP is higher, +2.6. This is the task closest to
  the training data (L2A, all 12 bands present), so missing bands do not explain it.
- **BigEarthNet V2 (multi-label, GEO-Bench-2):** no real difference: linear probe micro-F1 −0.3 and mAP
  −0.0; kNN within half a point either way.
- **The multi-label linear-probe rows were re-run on 2026-12-17 with a wider learning-rate grid** (see "How
  to read the numbers"). Both models gained, the baseline 6 to 8 points on m-bigearthnet, and the gaps
  shrank: m-bigearthnet from −2.0 / −3.2 to −1.2 / −2.4, benv2 from −1.0 / −1.1 to −0.3 / −0.0.

## Models

| | Weights | Input |
|---|---|---|
| Baseline | `dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth` (ViT-L, SAT-493M), unchanged | RGB only, fixed scale (the RGB the finetuned model sees) |
| Finetuned | the same backbone + `weights/finetuned/lora3-rgbfrozen-nodrop-anchor`, EMA teacher at step 2000 (LoRA in 3 blocks, RGB patch embedding frozen, no band dropout, anchor weight 1.0) | 12 Sentinel-2 bands |

## Test scores (%)

Hyperparameters are chosen on the validation split. kNN is run once; the linear probe is run with seeds 0, 1
and 2 and shown as mean ± sample std. Delta is finetuned minus baseline, in points. Single-label tasks are
scored by accuracy. m-bigearthnet is scored by micro-F1 at a 0.5 threshold (the value k and the learning rate
are chosen on) and by mAP over its 43 classes; `benv2` (BigEarthNet V2) the same way over its 19 classes.

| Task | Method | Metric | Baseline | Finetuned | Delta (points) |
|---|---|---|---|---|---|
| m-eurosat | knn | accuracy | 87.40 | 88.40 | +1.00 |
| m-eurosat | linear | accuracy | 95.23 ± 0.21 (3 seeds) | 95.07 ± 0.35 (3 seeds) | -0.17 |
| m-brick-kiln | knn | accuracy | 93.59 | 95.10 | +1.51 |
| m-brick-kiln | linear | accuracy | 97.67 ± 0.12 (3 seeds) | 96.97 ± 0.12 (3 seeds) | -0.70 |
| m-so2sat | knn | accuracy | 46.15 | 41.89 | -4.26 |
| m-so2sat | linear | accuracy | 55.10 ± 0.81 (3 seeds) | 54.73 ± 0.41 (3 seeds) | -0.37 |
| m-bigearthnet | knn | micro_f1 | 64.32 | 62.63 | -1.69 |
| m-bigearthnet | knn | map | 63.48 | 66.11 | +2.63 |
| m-bigearthnet | linear | micro_f1 | 64.56 ± 0.26 (3 seeds) | 63.36 ± 0.09 (3 seeds) | -1.20 |
| m-bigearthnet | linear | map | 68.72 ± 0.32 (3 seeds) | 66.31 ± 0.07 (3 seeds) | -2.40 |
| benv2 | knn | micro_f1 | 71.31 | 70.85 | -0.46 |
| benv2 | knn | map | 63.66 | 63.95 | +0.29 |
| benv2 | linear | micro_f1 | 73.29 ± 0.15 (3 seeds) | 73.02 ± 0.09 (3 seeds) | -0.26 |
| benv2 | linear | map | 66.28 ± 0.05 (3 seeds) | 66.25 ± 0.31 (3 seeds) | -0.03 |

- m-so2sat is also GEO-Bench-2's So2Sat: GEO-Bench-2 reuses the dataset without modification, so this row
  stands for both benchmarks. It was run from the GEO-Bench copy, not from the GEO-Bench-2 download.

- **TreeSatAI (GEO-Bench-2) is left out.** Its Sentinel-2 patch is 6 × 6 real pixels (60 m), stored enlarged
  to 304 × 304; the model would see 36 flat squares. Details: `docs/research/geobench2-s2-classification.md`.
- **m-bigearthnet and BigEarthNet V2 are both subsets of BigEarthNet** (43 and 19 classes). They are not
  independent evidence.

Validation accuracy shows the same pattern on m-so2sat (kNN 45.0 → 41.6, linear about 57.2 → 54.3), so the
kNN drop there is unlikely to be a test-set accident.

## How to read the numbers

- **The multi-label linear probe uses a wider learning-rate grid than the single-label one.** The
  multi-label loss is averaged over classes as well as over tiles, so its gradient is smaller by about the
  number of classes (43 and 19) and the best learning rate is that much higher. With the default grid, which
  ends at 1.0, every multi-label run picked 1.0 and was under-trained; those were the numbers first reported
  here. The grid now goes up to 200 (`--lrs`, see Reproduce) and the chosen value is inside it in all runs:
  20 or 50 on m-bigearthnet, 5 or 10 on benv2. Iterations are unchanged at 2400; doubling or quadrupling
  them moved the m-bigearthnet baseline by 0.3 points or less (one seed).
- **The single-label linear probes did not have this problem.** Their chosen learning rate is 0.1 to 0.5 in
  17 of 18 runs; one m-brick-kiln run picked 1.0 while the other two seeds of the same model picked 0.1
  and 0.2 with the same accuracy. They were not re-run.
- **The paper's 73.0 for m-bigearthnet is not comparable** to these rows: it comes from a different probe
  protocol and its metric is not stated in the paper.

- **Test sets are small:** about 1,000 samples per GEO-Bench task (benv2 has 4,000). One model's accuracy has a standard error of about
  1.0 point at 90% and 1.6 points at 50%. The kNN gains of +1.0 and +1.5 are inside that; the m-so2sat kNN
  drop of 4.3 is roughly twice the standard error of a difference and agrees with validation.
- **The seed std covers the probe only** (initialisation and batch order), not the test-set size. The
  m-brick-kiln linear drop of 0.7 is larger than the seed std but is 7 test images.
- **Missing bands:** m-brick-kiln has no B6 and B9, m-so2sat has no B1 and B9. They are fed as zero (the band
  mean). This run was trained without band dropout, so it never saw a missing band. m-eurosat,
  m-bigearthnet and benv2 have all 12 bands.
- **Processing level:** m-eurosat is L1C; the model was trained on L2A and all tasks are z-scored with the L2A
  statistics. m-bigearthnet is L2A; benv2 looks like L2A from its band brightness (not stated on its card).
- **Tile size:** m-so2sat tiles are 32 px, m-eurosat and m-brick-kiln 64 px, m-bigearthnet and benv2 120 px, all resized
  to 224; training tiles were 128 px.

## Checks

- The baseline on m-eurosat reproduces the earlier manual check: kNN 87.4, linear 95.3 (seed 0) on test.
- The finetuned features are not the baseline features: mean cosine similarity between the two models' CLS
  tokens on the test split is 0.56 (m-eurosat), 0.44 (m-brick-kiln), 0.67 (m-so2sat), 0.61 (m-bigearthnet) and 0.58 (benv2). The adapter is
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
    --tasks m-eurosat m-brick-kiln m-so2sat m-bigearthnet benv2
```

For m-bigearthnet and benv2, add `--multilabel` and the wider learning-rate grid to the three `evaluate.py`
calls: `--lrs 1e-5 2e-5 5e-5 1e-4 2e-4 5e-4 1e-3 2e-3 5e-3 1e-2 2e-2 5e-2 0.1 0.2 0.5 1 2 5 10 20 50 100 200`. benv2 is read from
`~/dataset/geobench2/benv2/geobench_benv2.tortilla` (9.10 GB, from `aialliance/benv2` on Hugging Face; change
the folder with `--gb2-dir`) and takes no `--benchmark-dir`.

Logs: `results/logs/<task>-s2compare.log`. Features and results are not in git (`features/`, `results/`).
