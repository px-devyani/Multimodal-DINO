# Plan: 10-epoch finetuned checkpoint vs DINOv3 RGB on the Sentinel tasks
- **Date:** 2026-12-24
- **Research:** [geobench-s2-bands.md](../research/geobench-s2-bands.md),
  [geobench2-s2-classification.md](../research/geobench2-s2-classification.md); GEO-Bench-2 paper, Table 2
  (arXiv 2511.15658)
- **Related:** `dino-panopticon-all-datasets.md` (branch `panopticon-fusion`) (needs the same dataset readers)
- **Status:** Done

## Goal
One table that says, for every usable Sentinel-2 classification and segmentation task of GEO-Bench and
GEO-Bench-2, whether the finetuned model is better than the original DINOv3 on RGB, and by how much.

| | Weights | Input |
|---|---|---|
| Baseline | `dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth`, unchanged | RGB, fixed scale |
| Finetuned | `lora3-rgbfrozen-nodrop-noanchor-cuda-10ep`, EMA teacher, step 3880 | the same RGB + 9 extra bands |
| Finetuned, RGB only | the same | the same RGB, extra bands 0 |

The third row separates what finetuning changed from what the extra bands add.

It also answers the question that started this: did the patch features get worse (`erank_patch` 818 -> 776)?

## Tasks

| Task | Benchmark | Kind | Train / valid / test | Data | Phase |
|---|---|---|---|---|---|
| m-eurosat | v1 | classification, 10 classes | 2,000 / 1,000 / 1,000 | on the server | 2 |
| m-brick-kiln | v1 | classification, 2 classes | as in the task files | on the server | 2 |
| m-so2sat | v1 (v2's So2Sat is the same data) | classification, 17 classes | 19,992 / 986 / 986 | on the server | 2 |
| m-bigearthnet | v1 | multi-label, 43 classes | 22,000 in all | on the server | 2 |
| benv2 | v2 | multi-label, 19 classes | 20,000 / 4,000 / 4,000 | on the server | 2 |
| TreeSatAI | v2 | multi-label, 15 classes | 4,000 / 1,000 / 2,000 (the paper says 20,000 / 4,000 / 4,000) | 1.8 GB | 3 |
| m-SA-crop-type | v1 | segmentation, 9 classes | 5,000 in all | on the server | 4 |
| m-cashew-plant | v1 | segmentation | 1,800 in all | on the server | 4, unreliable |
| CloudSEN12 | v2 | segmentation, 4 classes | 4,000 / 535 / 975 | 9.9 GB | 5 |
| Burn Scars | v2 | segmentation, 2 classes | 524 / 160 / 120 | 5.5 GB | 6 |
| Fields of the World | v2 | segmentation, 2 or 3 classes (sources differ) | 4,000 / 1,000 / 2,000 | 4.0 GB | 6 |
| PASTIS-R | v2 | segmentation, 19 classes | 1,455 / 482 / 496 | 53.4 GB | 7 |

Facts about GEO-Bench-2 files not yet on the server come from the paper and earlier notes. Each file is checked first.

## Out of scope
- **KuroSiwo:** radar only. Neither model can read it.
- **BioMassters** (regression) and **Substations** (instance segmentation): not classification or semantic segmentation.
- **m-forestnet, ForestNet, Dynamic EarthNet:** the benchmark images are Landsat or Planet, not Sentinel.
- Sentinel-1 bands and more than one date per tile: the finetuned model takes neither.
- New training, other checkpoints, and matching published segmentation scores (a linear head is used on purpose).

## Approach
- **Classification needs little new code:** an option for the RGB-only row. `extract_features.py --adapter` and `--fixed-rgb`, then `evaluate.py`
  (kNN once, linear probe with seeds 0, 1, 2) and `compare_results.py`, as for A0, A9 and P8. Settings are chosen
  on valid, scores are on test. Both models' features are made on this GPU with full-precision convolutions.
- **Segmentation reuses the diagnosis method:** frozen patch tokens, one linear head, settings picked on 20% of the
  train places, seeds 0, 1, 2, mIoU on test, 95% interval from a paired bootstrap over places.
- **The finetuned model's segmentation input** is the baseline's RGB plus the 9 extra bands z-scored with MMEarth's
  statistics, exactly as in training. A band a dataset lacks is 0. Both models see the same tile size and patch grid.
- **A small separate script** compares the feature sets. `diagnose_segmentation.py --diagnose` needs four Panopticon
  sets, which this question does not.
- **Dataset descriptions and readers are shared** with the Panopticon plan, so they are written once.
- **Results by task, no single average as the headline:** m-bigearthnet and benv2 share a source, and tasks with
  missing bands or a different sensor test something else than those with all bands.

Not chosen: finetuning a segmentation decoder. It would score higher but hide what the frozen features hold.

## Files to change

| File | Change | Why |
|---|---|---|
| `benchmarking/scripts/extract_features.py` | `--adapter-bands rgb`: extra bands set to 0 | the RGB-only row |
| `benchmarking/data_s2.py` | band layout of TreeSatAI | |
| `benchmarking/segmentation.py` | input mode `finetuned` (12 channels) | the adapted model needs all bands |
| `benchmarking/scripts/diagnose_segmentation.py` | `--features adapter --adapter <run>` | extract its patch tokens |
| `benchmarking/scripts/compare_segmentation.py` | new | baseline vs finetuned, mIoU and interval |
| `benchmarking/dataset_specs.py` | descriptions of the new datasets | bands, scale, labels, places |
| `benchmarking/data_gb2.py` | read TreeSatAI, and image and mask of the segmentation files | today only benv2 |
| `benchmarking/tests/test_segmentation.py`, `test_dataset_specs.py`, `test_data_gb2.py`, `test_data_s2.py`, `test_features.py`, `test_compare_segmentation.py` | extended or new | tests |
| `docs/results/finetuned-10ep-vs-dino.md` | new | the result |
| `README.md` | the new script and option | |

`finetuning/lora.py`, `model.py` and `objective.py` are not touched.

## Phases
Every code phase runs the full test suite and ends with a report and a stop.

### Phase 1: One code base
The Mac had the segmentation work (`9508a44`, `41cb684`, and uncommitted `dataset_specs.py` changes). The server had
the monitor commit `b88267f`.
- [x] Changes: commit the Mac's work, merge the server's commit, push to GitHub, bring the server to the same commit.
- [x] Verify: full suite on the Mac and on the server.

### Phase 2: Classification, five tasks
- [x] Tests first: `--adapter-bands rgb` gives the features of the same tiles with the extra bands at 0; its feature
  folder has its own name; without the option nothing changes.
- [x] Changes: `extract_features.py`.
- [x] Verify: full suite. Extract the three rows on the five tasks, then kNN and linear probe. The baseline reproduces
  the published scores (for example m-so2sat 46.15 kNN, 55.1 linear) within the seed spread. Table written to
  `docs/results/finetuned-10ep-vs-dino.md`.

### Phase 3: TreeSatAI
- [x] Files: download 1.8 GB, check the split sizes (our earlier note and the paper differ), bands and labels.
- [x] Tests first: band order (B2, B3, B4, B8, B5, B6, B7, B8A, B11, B12, B1, B9); labels in the loader's class order.
- [x] Changes: `data_gb2.py`, `data_s2.py`.
- [x] Verify: full suite; the three rows.

### Phase 4: Segmentation support, GEO-Bench v1
- [x] Tests first: the finetuned input equals `GeoBenchS2`'s channel order and scaling; a missing band is 0; its first
  three channels equal the baseline's input; with an untrained adapter the tokens equal the baseline's; the comparison
  is 0 for identical feature sets and positive for a better one.
- [x] Changes: `segmentation.py`, `diagnose_segmentation.py`, `compare_segmentation.py`.
- [x] Verify: full suite; m-SA-crop-type and m-cashew-plant, three rows each.

### Phase 5: CloudSEN12
- [x] Files: download, check bands, processing level, scale, labels and overlap between splits; record in
  `docs/research/`.
- [x] Tests first: reading image and mask from a small tortilla file made in the test; label mapping.
- [x] Changes: segmentation reader in `data_gb2.py`; one description.
- [x] Verify: full suite; the three rows.

### Phase 6: Burn Scars and Fields of the World
- [x] Files: download, check and record as in phase 5.
- [x] Tests first: missing bands are 0; the no-data label is ignored; the first of Fields of the World's two dates is used.
- [x] Changes: two descriptions.
- [x] Verify: full suite; the three rows.

### Phase 7: PASTIS-R
- [x] Files: download, check and record.
- [x] Tests first: the date rule (fewest bright pixels in the growing season) picks the expected date.
- [x] Changes: reader for several dates; one description.
- [x] Verify: full suite; the three rows.

### Phase 8: Summary
- [x] Changes: final table and conclusions in the results document; README.
- [x] Verify: numbers match the per-task files.

## Compute and disk
- Classification: about 90,000 tiles per model. At the 373 tiles/s measured on this GPU that is about 4 minutes per
  model for the forward passes; reading tiles and training the probes come on top and were not timed here.
- Segmentation: m-SA-crop-type took 0.5 to 1.3 minutes per feature set and 11 minutes to diagnose seven sets. A 512 px
  tile has four times the patches.
- Downloads: 74.6 GB, of which PASTIS-R is 53.4 GB.

## Risks
- **The RGB-only row is not a model trained on RGB.** It was finetuned with 12 bands and sees 3, which may understate
  what finetuning on RGB alone would give.
- **TreeSatAI has 6 x 6 real pixels per tile,** a spectral signature and not an image. It says little about spatial features.
- **Input unlike training.** The model was finetuned on L2A Sentinel-2. L1C data, HLS (30 m, 6 bands) and Fields of the
  World (RGB + NIR only) differ, and most extra bands are 0 there. A loss on those says little about L2A tasks.
- **m-SA-crop-type's scale is inferred,** not documented. A wrong scale hurts the z-scored bands of the finetuned model
  more than the clipped RGB.
- **m-cashew-plant is leaky:** train and test show the same ground, and B8A is a copy of B8. It is run and marked, and kept out of the conclusions.
- **Small test sets:** Burn Scars has 120 tiles. Accuracy on about 1,000 tiles has a standard error up to 1.6 points.
- **One training run:** differences of 1 to 2 points could come from the training seed.
- **Many comparisons:** some intervals exclude 0 by chance, so look for a pattern over tasks.

## Decisions (2026-12-24)
1. Code is joined through GitHub (`panopticon-fusion`), then both machines are brought to the same commit.
2. m-cashew-plant is run and marked as unreliable, outside the conclusions.
3. TreeSatAI is included.
4. The finetuned model on RGB only is a third row everywhere.
5. PASTIS-R is included, last.

## Progress log
- **Phase 1 (2026-12-24): done.** Merged without conflicts in `17eba88`. Full suite on the Mac and on the server: 366
  passed, 2 skipped on each. The server has no access to GitHub, so it gets the pushed commits from the Mac over SSH.
- **Phase 2 (2026-12-24): done.** Full suite on the server: 367 passed, 2 skipped (one new test). Baseline within 0.11
  points of the published scores. Finetuned vs baseline, linear probe: m-so2sat +3.2, m-bigearthnet −1.7, benv2 −0.7, the
  other two within noise. The extra bands add almost nothing. Details: [finetuned-10ep-vs-dino.md](../results/finetuned-10ep-vs-dino.md).
  - `ZeroExtraBands` went into `data_s2.py`, next to `RGBOnly`; the plan had only named `extract_features.py` for it.
  - Extraction took 12 minutes for ten jobs side by side, limited by reading tiles in one process per job.
- **Phase 3 (2026-12-24): done.** Finetuned vs baseline: +7.1 linear, +10.0 kNN (micro-F1), from the
  extra bands; the raw band averages do about as well. Split sizes are 4,000 / 1,000 / 2,000, as in our earlier note.
  Full suite: 373 passed, 2 skipped on the server; 372 passed, 3 skipped on the Mac, which does not have the TreeSatAI
  file.
  - One file outside the plan, changed with approval: `test_panopticon.py` listed the multi-label tasks by name and now
    uses `MULTILABEL_TASKS`.
  - Added to the plan: a reference without a model, and a wider learning-rate grid. Both scripts are not in the repository.
- **Phase 4 (2026-12-24): done.** m-SA-crop-type: finetuned − baseline −0.6 [−1.4, +0.2] mIoU points on valid, −0.4 [−1.2, +0.4]
  on test; the extra bands add nothing. m-cashew-plant: no difference either, not reliable. The baseline reproduces the
  published 35.1 / 31.9 (35.2 / 31.9). Full suite: 382 passed, 2 skipped on the server; 381 passed, 3 skipped on the Mac.
  - `fit_and_predict` and the table helpers moved from `diagnose_segmentation.py` to `segmentation.py`, so that the new
    script does not import the Panopticon script.
  - `compare_segmentation.py` gives no interval with fewer than 10 places (m-cashew-plant has 2 in test).
  - Added to the plan: wider head settings and raw band averages on m-SA-crop-type. The script is not in the repository.
  - Not done: moving the segmentation code to `main`. `dataset_specs.py` and the extraction in
    `diagnose_segmentation.py` still import from `panopticon.py`.
- **Phase 5 (2026-12-24): done.** CloudSEN12: finetuned − baseline −1.5 [−2.6, −0.3] mIoU points on valid, 0.0 [−1.1, +1.0] on
  test; the extra bands do not help. Files checked, see [geobench2-s2-segmentation.md](../research/geobench2-s2-segmentation.md):
  sizes as in the paper, L2A, no place shared between splits. Full suite: 386 passed, 2 skipped on the server; 384 passed,
  4 skipped on the Mac, which does not have the GEO-Bench-2 files.
  - The zero padding (3 rows and 3 columns, labelled "clear") gets no label; the GEO-Bench-2 loader keeps it.
  - `diagnose_segmentation.py` got `--gb2-dir`. The part of the reader that opens a tortilla file is now shared by the
    classification and segmentation datasets.
  - Added to the plan, as in phase 4: wider head settings and raw band averages. The script is not in the repository.
- **Phases 6 to 8 (2026-12-24): done,** in one go, on the user's word to evaluate all remaining tasks. Finetuned − baseline on
  test: Burn Scars −0.5 [−3.4, +2.5], Fields of the World −1.0 [−1.3, −0.7], PASTIS-R −0.1 [−0.7, +0.5]. Conclusion over all
  tasks: [finetuned-10ep-vs-dino.md](../results/finetuned-10ep-vs-dino.md). Full suite: 395 passed, 2 skipped on the server; 390
  passed, 7 skipped on the Mac, which does not have the files.
  - PASTIS-R's date rule was made precise before any score: May to August 2019, and missing pixels count as cloudy.
    Otherwise 572 patches would have got a date with missing pixels.
  - Fields of the World: the +1,000 offset of 2022 is removed. Its first run was stopped and repeated, because the tiles of
    India and Rwanda were joined into far too large places.
  - Burn Scars: overlapping tiles of a split count as one place.
  - Readers for Burn Scars and Fields of the World were needed too, not only descriptions.
