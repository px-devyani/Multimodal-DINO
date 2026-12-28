# Plan: DINOv3 and Panopticon on the remaining GEO-Bench and GEO-Bench-2 datasets

- **Date:** 2026-12-23
- **Research:** [geobench-s2-bands.md](../research/geobench-s2-bands.md),
  [geobench2-s2-classification.md](../research/geobench2-s2-classification.md)
- **Builds on:** [dino-panopticon-feature-diagnosis.md](../results/dino-panopticon-feature-diagnosis.md)
- **Status:** In progress (approved 2026-12-23; Phases 1 and 2 done; 3, 5, 6, 7 partly; Phase 1b open)

## Goal
For every remaining classification and segmentation dataset that both models can read, measure:

1. DINOv3 alone, Panopticon alone, and the two joined.
2. How much of the joined gain comes from a second model on the same RGB, and how much from the extra bands.
3. Whether Panopticon adds anything beyond access to the bands: is it better than DINOv3 with plain band averages?
   (Added 2026-12-23, see [sa-crop-what-dino-misses.md](../research/sa-crop-what-dino-misses.md).)

The outcome is one table over all datasets that shows when joining helps, by sensor, resolution and task. So far this
rests on five Sentinel-2 classification tasks and one Sentinel-2 crop dataset.

## Out of scope
- Designing a fusion method. Plain joining stays the only fusion.
- Object detection, instance segmentation and pixel regression (EverWatch, m-nzcattle of GEO-Bench-2, Substations,
  PASTIS panoptic, BioMassters): each needs another kind of head.
- Comparing with published segmentation scores: a linear head is used on purpose.
- Several dates of one place as model input. One date per sample is used.

## What Panopticon accepts
Checked in its code: optical channels by wavelength in nm, Sentinel-1 radar by a code from −1 to −12 (polarisation and
orbit). Elevation and canopy height have neither, so they are left out for both models.

## Datasets
Facts from the task files (GEO-Bench) and from the paper and loader code (GEO-Bench-2). **Not yet checked on the
GEO-Bench-2 files.**

### A. Extra bands: both questions can be answered

| Dataset | Kind | Channels | Tile | Train / valid / test | Download |
|---|---|---|---|---|---|
| m-forestnet | classification, 12 classes | Landsat 8: RGB, NIR, 2 SWIR | 332 px | 6,464 / 989 / 993 | 1.9 GB |
| TreeSatAI | multi-label, 13 classes | aerial RGB + NIR 0.2 m, Sentinel-2, Sentinel-1 | 304 px aerial | 20,000 / 4,000 / 4,000 | 1.8 GB |
| benv2 + radar | multi-label, 19 classes | Sentinel-2 (done) + Sentinel-1 | as before | 20,000 / 4,000 / 4,000 | on the server |
| CloudSEN12 | segmentation, 4 classes | Sentinel-2, 12 bands or more, Sentinel-1 | 512 px | 4,000 / 535 / 975 | 9.9 GB |
| Burn Scars | segmentation, 2 classes | HLS: RGB, NIR, 2 SWIR | 512 px | 524 / 160 / 120 | 5.5 GB |
| PASTIS-R | segmentation, 19 classes | Sentinel-2 (10 bands), Sentinel-1 | 128 px | 1,455 / 482 / 496 | 53.4 GB |
| m-chesapeake | segmentation, 7 classes | aerial RGB + NIR, 1 m | 256 px | 3,000 / 1,000 / 1,000 | 1.3 GB |
| Fields of the World | segmentation, 3 classes in the loader | Sentinel-2 RGB + NIR only | 256 px | 4,000 / 1,000 / 2,000 | 4.0 GB |
| FLAIR 2 | segmentation, 13 classes | aerial RGB + NIR, 0.2 m (+ elevation) | 512 px | 4,049 / 1,022 / 3,022 | 5.4 GB |
| SpaceNet 7 | segmentation, buildings | Planet RGB + NIR, 3 m | 512 px | 3,888 / 652 / 1,152 | 3.1 GB |
| m-NeonTree | segmentation, 2 classes | aerial RGB, hyperspectral (+ height) | 400 px | 270 / 94 / 93 | 0.6 GB |

### B. RGB only: shows what a second model adds without extra bands

| Dataset | Kind | Tile | Train / valid / test | Download |
|---|---|---|---|---|
| m-pv4ger | classification, solar panel or not | 320 px | 11,814 / 999 / 999 | 1.0 GB |
| m-pv4ger-seg | segmentation, 2 classes | 320 px | 3,000 / 403 / 403 | 0.3 GB |
| m-nz-cattle | segmentation, 2 classes | 500 px | 524 / 66 / 65 | 0.3 GB |

These are a control, not a waste: if joining helps here, a second model is enough and bands are not the reason.

### C. Large, or no RGB at all: only on request (decision 1)

| Dataset | Why it waits |
|---|---|
| SpaceNet 2 | 43.4 GB. Useful: 8 WorldView bands at high resolution |
| Dynamic EarthNet | 44.4 GB. Planet RGB + NIR and Sentinel-2, 700 train tiles |
| KuroSiwo | Radar only. DINOv3 has no RGB to look at |
| CaFFe | One grey radar channel. The same |

### Left out
- **m-cashew-plant:** test places are covered by train tiles.
- **So2Sat and ForestNet of GEO-Bench-2:** the same data as m-so2sat and m-forestnet.

## Approach
- **Same method as the diagnosis plan,** so results can stand in one table: frozen features; ridge probe for
  classification; linear head on patch tokens for segmentation; pick on `valid`, confirm on `test`; paired bootstrap
  with 95% intervals. No setting is chosen on `valid` or `test`.
- **Seven feature sets per dataset of group A** (as on m-SA-crop-type): DINOv3; Panopticon on all, RGB, non-RGB; DINOv3
  joined with each. Group B has three: DINOv3, Panopticon RGB, joined.
- **Band-average baseline, group A:** DINOv3 joined with the mean of every channel per patch, without a second model. The
  means are put on a log scale (radar in decibels stays as it is), z-scored on train and expanded to 768 fixed random cosine
  features, as on m-SA-crop-type. For classification the expanded patches are averaged over the tile. The expansion is
  the same for every dataset and is not tuned. The same on RGB only is the control: it shows whether the bands help, or
  just the expansion. The deciding number is (DINOv3 + Panopticon) − (DINOv3 + band averages).
- **Radar is an extra step, not part of "all".** Where Sentinel-1 exists, one more set is added: DINOv3 + Panopticon on
  optical and radar. Otherwise "extra bands" would mean something else than in the earlier results.
- **One description per dataset** instead of one loader class per dataset: channels with wavelength, factor to
  reflectance, no-data label, class names, how to find the place of a tile. Adding a dataset is then mostly data.
- **DINOv3's input:** the fixed scale where values are known reflectance (Sentinel-2, HLS); else the 2–98% range of the
  train split, which the repository already uses for m-forestnet and m-pv4ger. The results table says which.
- **Same patch grid for both models,** scaled with the tile: 16 patches per 256 px. A 512 px tile gives 32 × 32
  (DINOv3 at 512 px, Panopticon at 448).
- **Files are checked before they are used,** each time: splits, bands, value scale, labels, tiles of one place, overlap
  between splits. m-cashew-plant showed why. A dataset that fails is reported and dropped, not repaired.
- **PASTIS:** one date per tile, the one with the fewest bright (cloudy) pixels among the dates of the growing season.
  The rule is fixed before any score is seen.
- **TreeSatAI:** the aerial image goes to DINOv3. Panopticon gets the aerial image, or Sentinel-2, as two separate
  comparisons, since the two differ 50-fold in pixel size and cannot be one input.

Not chosen: running every dataset at once. Each source has its own traps, and one report per phase stays reviewable.

## Files to change

| File | Change | Why |
|---|---|---|
| `benchmarking/dataset_specs.py` | New | One description per dataset |
| `benchmarking/segmentation.py` | Use the descriptions; grid from the tile size | Other sensors and sizes |
| `benchmarking/panopticon.py` | Channel codes for other sensors and Sentinel-1 | Today only Sentinel-2 names |
| `benchmarking/data_gb2.py` | Read image, mask and split of the new files | Today only benv2 |
| `benchmarking/scripts/diagnose_segmentation.py` | `--task` for all, RGB-only case, radar set | Same script for all |
| `benchmarking/scripts/extract_features.py` | Panopticon on m-forestnet, m-pv4ger, TreeSatAI, benv2 with radar | Classification |
| `benchmarking/scripts/summarise_datasets.py` | New | The table over all datasets |
| `benchmarking/tests/test_dataset_specs.py`, `test_segmentation.py`, `test_panopticon.py`, `test_data_gb2.py`, `test_summarise_datasets.py` | New or extended | Tests |
| `docs/research/remaining-datasets.md` | New | What the files hold |
| `docs/results/dino-panopticon-all-datasets.md` | New | Results |
| `README.md` | Notes on the new tasks | |

## Phases
Each phase ends with a report and a stop. Every phase runs the full test suite.

### Phase 1: Dataset descriptions, no new result
- [x] Tests first: a description must name every channel's wavelength or radar code; grid is 16 × 16 at 256 px and
  32 × 32 at 512 px for both models; existing m-SA-crop-type inputs are bit-identical to today's.
- [x] Changes: `dataset_specs.py`; `segmentation.py` and `panopticon.py` use it. Classification code stays as it is.
- [x] Verify: full suite. m-SA-crop-type rerun on the server gives the published table (37.4 / 34.5 joined).

### Phase 1b: Band-average baseline
- [ ] Tests first: a patch's features depend on that patch's band means only; scaling is fitted on train only; the
  same input gives the same features in every run; the RGB control does not change when another band does; a tile's
  features are the average over its patches.
- [ ] Changes: the expansion in `segmentation.py`; `diagnose_segmentation.py` gets the sets DINOv3 + band averages and
  DINOv3 + RGB averages, and their comparisons; `extract_features.py` writes the same as a feature folder, so
  `diagnose_features.py` can read it unchanged.
- [ ] Verify: full suite. m-SA-crop-type gives about 37.7 / 34.4 with three seeds, as in the analysis. Run it on the five
  finished classification tasks too, which are on the server.

### Phase 2: GEO-Bench classification: m-forestnet, m-pv4ger
- [x] Files: check and record. No download: both were already on the Mac.
- [x] Tests first: band order and wavelengths of Landsat 8; RGB-only task asks for no non-RGB set.
- [x] Changes: `extract_features.py --panopticon` for these two.
- [x] Verify: DINOv3 features are reproduced; both compared. m-forestnet not with `diagnose_features.py`, see the log.
- [x] The line of `test_features.py` (2026-12-28: it now uses m-nz-cattle; 403 passed, 7 skipped).
- [ ] Open: holdout and intervals by place in `diagnose_features.py`.
- [ ] Open: band-average baseline on m-forestnet, after Phase 1b.

### Phase 3: Classification with other sensors: TreeSatAI, radar on benv2
- [ ] Files: check and record. Download: 1.8 GB; benv2 is on the server, radar included.
- [ ] Tests first: Sentinel-1 channels get the right codes (VV −1, VH −2 if the orbit is unknown); the ratio channel is
  dropped; labels in the loader's class order.
- [ ] Changes: `data_gb2.py`, `extract_features.py`.
- [ ] Verify: `diagnose_features.py` on both.

### Phase 4: GEO-Bench segmentation: m-chesapeake, m-pv4ger-seg, m-nz-cattle, m-NeonTree
- [ ] Files: check and record. Downloads: 2.5 GB.
- [ ] Tests first: tile sizes that are no multiple of 16; the no-data label of each task; the RGB-only comparison list.
- [ ] Changes: four descriptions; `diagnose_segmentation.py` handles RGB-only tasks.
- [ ] Verify: extract and diagnose all four, seeds 0, 1, 2.

### Phase 5: CloudSEN12 and Burn Scars
- [ ] Files: check and record. Downloads: 15.4 GB.
- [ ] Tests first: reading image and mask from a small tortilla file made in the test; the no-data value −1 of Burn Scars
  is ignored.
- [ ] Changes: `data_gb2.py` reads segmentation samples; two descriptions.
- [ ] Verify: extract and diagnose both; radar set on CloudSEN12.

### Phase 6: RGB + NIR datasets: Fields of the World, FLAIR 2, SpaceNet 7
- [ ] Files: check and record. Downloads: 12.5 GB. Fields of the World has two dates per tile: the first is used.
- [ ] Tests first: channel order of each (they differ in the loaders); class lists.
- [ ] Changes: three descriptions.
- [ ] Verify: extract and diagnose all three.

### Phase 7: PASTIS-R
- [ ] Files: check and record. Download: 53.4 GB.
- [ ] Tests first: the date rule picks the expected date in a made-up series; file in several parts.
- [ ] Changes: `data_gb2.py`, one description.
- [ ] Verify: extract and diagnose; radar set.

### Phase 8: Summary over all datasets
- [ ] Tests first: the summary reads both result formats; intervals are copied, not recomputed.
- [ ] Changes: `summarise_datasets.py`: per dataset joined − DINOv3, second-model part, extra-band part, better single
  model, and joined − (DINOv3 + band averages). Results document, README.
- [ ] Verify: numbers match the per-dataset files.

## Compute and disk
Measured on the server for m-SA-crop-type (5,000 tiles, 16 × 16 patches): extraction 0.5 to 1.3 minutes per feature set,
diagnosis 11 minutes. A 512 px tile has four times the patches, so I calculate up to four times as long: at most about 50
minutes per dataset. Sets can run unattended. Downloads for Phases 2 to 7: 89 GB; the server's disk has room. Tokens: about
8 GB for 5,000 tiles at 16 × 16, up to 32 GB at 32 × 32. Tokens can be deleted after a phase, since they are quick to make.

## Risks
- **Value scales differ per sensor.** A wrong scale mostly hurts DINOv3, which is not standardised per dataset. Covered by
  the file check and by looking at a few prepared images.
- **Very high resolution is far from Panopticon's training data.** Its authors left out 1 m aerial imagery (NAIP). A weak
  result there says little about its bands.
- **Small test sets:** m-nz-cattle 65, m-NeonTree 93, Burn Scars 120. Only large differences will show.
- **Many comparisons.** With about 14 more datasets some intervals exclude 0 by chance. The summary reports how many
  were tested and looks for patterns over datasets, not single wins.
- **Band averages are a simple baseline, not the best one.** If Panopticon beats them, a better use of the bands could
  still close the gap; if it does not, that holds for a linear head beside DINOv3.
- **Small objects:** one patch covers 16 px. Cattle and buildings may be smaller, so scores will be low for both models.
- **The change in `segmentation.py` could alter the published result.** Phase 1 reruns it before anything new.

## Decisions (2026-12-23)
1. **Group C** (SpaceNet 2, Dynamic EarthNet, KuroSiwo, CaFFe) is left out for now. SpaceNet 2 would be the first to add.
2. **Downloads:** the 89 GB of Phases 2 to 7 may be fetched to the server, each at the start of its phase.
3. **Commit first:** the segmentation work of the diagnosis plan is committed before Phase 1.
4. **Band-average baseline** added after the analysis of m-SA-crop-type (Phase 1b, then part of every phase with extra bands).

## Progress log
- **Phase 1 (2026-12-23): done.**
  - Tests: 346 passed, 2 skipped, 0 failed (baseline 330 passed, 2 skipped; 16 new).
  - Rerun of m-SA-crop-type on the server: tokens, labels and band statistics are identical to the published ones; joined
    is again 37.4 / 34.5. The largest change in any of the 1,176 result numbers is 0.12 points, from training on the GPU.
  - `panopticon.py` did not need a change: the descriptions hold the channel codes. `diagnose_segmentation.py` did, to use
    them. A stored label that a description does not name is now an error.
  - Two existing tests call `place_of` through the description now; their assertions are the same.
- **Between Phases 1 and 2 (2026-12-23):** what DINOv3 misses on m-SA-crop-type, at the user's request:
  [sa-crop-what-dino-misses.md](../research/sa-crop-what-dino-misses.md).
- **Phase 2 (2026-12-26): done, on the Mac.** `gpu-box` could not be reached. Phase 1b was skipped for now: the user asked for
  Phase 2.
  - Results: [dino-panopticon-all-datasets.md](../results/dino-panopticon-all-datasets.md). Joining gives nothing clear on
    m-forestnet; on m-pv4ger Panopticon alone is as good as joined.
  - Tests: 401 passed, 7 skipped, **1 failed** (before: 397 passed, 7 skipped; 5 new). The failing line in `test_features.py`
    says `--panopticon` must refuse m-forestnet, the opposite of this phase. The file is not in this plan: waits for an OK.
  - Deviation: `diagnose_features.py` treats tiles as independent, which is wrong for m-forestnet (4 dates per place).
    An analysis script that keeps places together was used for both tasks. Changing the script is not in this plan yet.
  - `test_panopticon.py`: the test for an unknown task now uses m-nz-cattle instead of m-forestnet, same assertion.
- **Parts of Phases 3, 5, 6 and 7 (2026-12-26): done on the server,** at the user's request, together instead of one by one:
  TreeSatAI, CloudSEN12, Burn Scars, Fields of the World, PASTIS-R. The files and their loaders were already there.
  - Results: [dino-panopticon-all-datasets.md](../results/dino-panopticon-all-datasets.md). Joining beats DINOv3 on all five, and
    Panopticon on three. DINOv3's edge advantage holds for fields, not for burn scars.
  - Macro-F1 instead of accuracy, as the user asked, and the edge and region tests of m-SA-crop-type.
  - Tests: 402 passed, 7 skipped, 1 failed: the same line of `test_features.py` as in Phase 2.
  - Code: `diagnose_segmentation.py` draws up to 20 class colours; one new test.
  - Deviations: no radar and no band averages. TreeSatAI used Sentinel-2 for both models, not the aerial image for DINOv3.
    It has 4,000 / 1,000 / 2,000 tiles and 15 classes in the file, not the numbers in the table above.
  - Still open in these phases: radar on benv2, CloudSEN12 and PASTIS-R; FLAIR 2 and SpaceNet 7.
