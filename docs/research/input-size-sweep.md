# Input-size sweep: is the scale mismatch between training and evaluation the problem?

- **Date:** 2026-12-17
- **For:** [multispectral-gain-diagnosis-ablations.md](../plans/multispectral-gain-diagnosis-ablations.md),
  hypothesis H4 (experiment D3 of Phase 3)
- **Code:** none new. `extract_features.py --size 128`, `evaluate.py --multilabel`, `compare_results.py`.

## Result

**H4 is not supported on m-bigearthnet.** At 128 px the 120 px tiles are enlarged 1.07× and give an 8 × 8
patch grid, which is what the model was trained on (128 px MMEarth tiles shown as they are). If the scale
mismatch were the problem, the finetuned model should close the gap there. It does not: the gap is the same
for the linear probe and larger for kNN.

| Method | Metric | Baseline 224 | Finetuned 224 | Delta 224 | Baseline 128 | Finetuned 128 | Delta 128 |
|---|---|---|---|---|---|---|---|
| kNN | micro-F1 | 64.32 | 62.63 | −1.69 | 61.84 | 59.19 | −2.65 |
| kNN | mAP | 63.48 | 66.11 | +2.63 | 60.26 | 56.24 | −4.02 |
| linear | micro-F1 | 58.53 ± 0.06 | 56.58 ± 0.11 | −1.95 | 55.48 ± 0.20 | 53.45 ± 0.18 | −2.03 |
| linear | mAP | 60.81 ± 0.04 | 57.62 ± 0.05 | −3.19 | 58.06 ± 0.05 | 54.53 ± 0.05 | −3.53 |

Test scores in %, linear probe as mean ± sample std over seeds 0, 1, 2. The 224 px columns are from
[s2-baseline-vs-finetuned.md](../results/s2-baseline-vs-finetuned.md).

Other readings:

- **Both models are worse at 128 px than at 224 px**, by 2.5 to 3 points for the baseline. Enlarging the
  tiles helps, so evaluating at 224 px is not what holds the scores down.
- **The only number where finetuning was ahead, kNN mAP at 224 px (+2.6), turns into −4.0 at 128 px.**
- The earlier cross-task pattern agrees: the tasks with the largest enlargement (m-so2sat 7×, m-eurosat
  3.5×) show the smallest linear-probe drops.

## Limits

- One task and one checkpoint. 1,000 test tiles; no paired interval.
- The linear probe again picked LR 1.0, the top of the grid, in all six runs, so it is probably
  under-trained here as at 224 px. The kNN rows do not have this problem and point the same way.
- Size and pixel scale change together in this sweep. Since neither helps, the crop test that would
  separate them was not run.
- This does not test whether **training** at a larger size or with scale augmentation would help; it only
  shows that matching the evaluation to the training scale does not.

## Reproduce

```bash
BD=~/dataset/geobench/classification_v1.0
python benchmarking/scripts/extract_features.py --task m-bigearthnet --benchmark-dir $BD --fixed-rgb \
    --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth --size 128 --out features/size128
python benchmarking/scripts/extract_features.py --task m-bigearthnet --benchmark-dir $BD \
    --adapter weights/finetuned/lora3-rgbfrozen-nodrop-anchor --size 128 --out features/size128
python benchmarking/scripts/evaluate.py --task m-bigearthnet --features features/size128/m-bigearthnet/<tag> \
    --out results/size128 --multilabel --seed 0      # seeds 1 and 2 with --skip-knn
python benchmarking/scripts/compare_results.py --summary results/size128/summary.csv \
    --baseline dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff-fixedrgb \
    --finetuned lora3-rgbfrozen-nodrop-anchor-teacher-step2000 --tasks m-bigearthnet
```

A separate `--out` is required: the feature folder name does not include the input size, so the default
folder would return the cached 224 px features. Log: `results/logs/m-bigearthnet-size128.log`.
