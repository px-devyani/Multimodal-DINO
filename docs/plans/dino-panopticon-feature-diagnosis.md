# Plan: What do DINOv3 and Panopticon features each contain?

- **Date:** 2026-12-23
- **Research:** [dino-rgb-plus-geofm-feature-fusion.md](../research/dino-rgb-plus-geofm-feature-fusion.md),
  [spectral-content-probe.md](../research/spectral-content-probe.md)
- **Builds on:** [panopticon-dinov3-fusion.md](../results/panopticon-dinov3-fusion.md)
- **Status:** In progress (approved 2026-12-23; Phases 1, 2, 5 and 6 done; 3 and 4 postponed)

## Goal
For DINOv3 (RGB) and Panopticon, answer with numbers, for classification and for segmentation:

1. **Content:** which known image properties can be read from each model's features (spectral, spatial)?
2. **Overlap:** what does one model have that the other does not?
3. **Use:** which classes and tiles does that difference help?
4. **Cause:** is Panopticon's advantage due to the extra bands, or to it being a second model?

The outcome is a results document that ends in a table of findings a later fusion plan can be based on.

## Out of scope
- Designing or training a fusion method (gating, attention, late fusion). That is the next plan.
- Fine-tuning either model. Both stay frozen.
- DPT decoder and the paper's segmentation scores. A linear head is used on purpose, see Approach.
- Tasks that are not Sentinel-2; Sentinel-1 channels.

## What a first look already showed
One ridge probe per task on the cached features, script not in the repository. **It was scored on the test
split**, so these are hypotheses to check, not findings.

- The overlap is large but partial: each model linearly explains 41–76% of the other's feature variance.
- m-so2sat splits by class (58 test tiles each). DINOv3 is ahead on compact high rise (62 vs 33) and scattered
  trees (59 vs 41); Panopticon on bare rock or paved (78 vs 41) and dense trees (86 vs 71).
- In those four classes the joined probe lies between the two models. At least one model is right on 73.3% of
  the tiles, the joined probe on 65.2%.

Hypotheses: **H1** DINOv3 carries more spatial structure. **H2** Panopticon carries more spectral/material
information. **H3** Panopticon's gain comes from the non-RGB bands. H2 is not obvious: DINOv3 on RGB already
predicts 92% of the variance of tile-level extra-band statistics (spectral-content probe).

## Approach
- **Diagnose on `valid`, confirm on `test`.** The findings will steer a fusion design, so choosing them on test
  would leak it. The ridge strength is picked on a fixed 20% holdout of `train`, then refitted on all of it.
- **Ridge probe for the diagnosis.** It has no seed or learning rate, takes seconds, and one factorisation
  serves many targets. Headline scores of new feature sets still use the existing linear probe
  (`evaluate.py --standardise`), so they compare with the published table.
- **Uncertainty by paired bootstrap over tiles** (1,000 resamples, same tiles for both models). A class counts
  as owned by a model only if the 95% interval of the difference excludes 0 on `valid` and the sign holds on
  `test`. With 17 to 43 classes some will pass by chance; the document says how many were tested.
- **Bands are separated from the second model by two Panopticon variants:** RGB only and non-RGB only.

| Comparison | Isolates |
|---|---|
| Panopticon all − Panopticon RGB | the extra bands, same model |
| (DINOv3 + Panopticon RGB) − DINOv3 | a second model, same bands |
| (DINOv3 + Panopticon all) − (DINOv3 + Panopticon RGB) | the extra bands, inside the fusion |
| (DINOv3 + Panopticon non-RGB) − (DINOv3 + Panopticon all) | whether Panopticon needs RGB too |

- **Segmentation uses a linear head on patch tokens.** A strong decoder could make up for what the features
  lack, which would hide the answer.
- **Same patch grid for both models in segmentation:** DINOv3 at 256 px (patch 16) and Panopticon at 224 px
  (patch 14) both give 16×16 patches over the same ground area. The ground scale per pixel then differs by 14%.

Not chosen: CKA alone (one similarity number, does not say what differs); attention maps (do not show what is
encoded); sparse autoencoders (more work, and need far more tokens than we cache).

## Files to change
| File | Change | Why |
|---|---|---|
| `benchmarking/complementarity.py` | New | Ridge probe with predictions, error overlap, bootstrap, shared/unique split |
| `benchmarking/content_targets.py` | New | Spatial targets per tile; spectral ones come from `spectral_probe.py` |
| `benchmarking/perturb.py` | New | Blur, quadrant shuffle, band swap |
| `benchmarking/segmentation.py` | New | Segmentation datasets, patch-token extraction, linear head, IoU |
| `benchmarking/scripts/diagnose_features.py` | New | Runs the classification diagnosis, writes JSON and Markdown |
| `benchmarking/scripts/diagnose_segmentation.py` | New | The same for segmentation |
| `benchmarking/panopticon.py` | `bands` argument for `task_bands`, `raw_bands`, `GeoBenchS2Bands` | RGB-only and non-RGB-only variants |
| `benchmarking/scripts/extract_features.py` | `--panopticon-bands all\|rgb\|nonrgb` | The same; `all` keeps today's folder name |
| `benchmarking/tests/test_complementarity.py`, `test_content_targets.py`, `test_perturb.py`, `test_segmentation.py` | New | Tests |
| `benchmarking/tests/test_panopticon.py` | Additions | Band subsets |
| `docs/results/dino-panopticon-feature-diagnosis.md` | New | Findings |
| `README.md` | Usage notes | New commands |

`probes.py`, `spectral_probe.py`, `features.py` and `evaluate.py` are used as they are.

## Phases

### Phase 1: Overlap and per-class use, on cached features
- [x] Tests first (`test_complementarity.py`, synthetic data):
  - the ridge probe recovers a known linear rule, and never reads the evaluation split when picking its strength;
  - the unique part of B is about 0 if B is a linear function of A, and is kept if B is independent of A;
  - error overlap (both / only A / only B / neither) on a hand-made case adds up to 100%;
  - the bootstrap interval is paired, repeatable with a seed, and contains 0 for two identical models.
- [x] Changes: `complementarity.py`; `diagnose_features.py` for the five tasks. Output per task: scores of each
  model, joined, and each unique part; R² in both directions; per-class difference with interval; error overlap.
- [x] Verify: full suite. Run on all five tasks. The ridge scores must rank the models as the published linear
  probe does wherever that gap is above 1 point; if not, stop and report.
- [x] Results document started: overlap and per-class tables.

### Phase 2: Panopticon band controls
- [x] Tests first (`test_panopticon.py`): `rgb` and `nonrgb` select the right bands, wavelengths and statistics
  for every task; together they are exactly `all`; the default output and folder name are unchanged; statistics
  are sliced from the cached all-band file, not recomputed.
- [x] Changes: `panopticon.py`, `extract_features.py`.
- [x] Verify: full suite. Extract both variants for the five tasks, then run `evaluate.py` for each variant
  alone and joined with DINOv3 (seeds 0, 1, 2), and the Phase 1 diagnosis.
- [x] Results document: the four comparisons of the Approach table. This decides H3.

### Phase 3: Content probes
- [ ] Tests first (`test_content_targets.py`): a flat image has zero gradient energy; stripes give a higher
  value than a flat image; high-frequency share rises with finer stripes; targets of bands a task lacks are
  left out, not reported as zeros.
- [ ] Changes: `content_targets.py` with gradient energy, local contrast and high-frequency share of the
  brightness; spectral targets from `spectral_probe.tile_targets`. `diagnose_features.py` reports R² per target
  for DINOv3, the three Panopticon variants, and each unique part, on raw targets and on targets with RGB
  statistics regressed out (`residualise`).
- [ ] Verify: full suite. Run on the five tasks. DINOv3's tile-level mean R² on m-bigearthnet should be near the
  earlier 0.92 (that run used 2,000 training tiles, this one uses all).
- [ ] Results document: spectral and spatial tables. This decides H1 and H2 for content.

### Phase 4: Perturbation tests
- [ ] Tests first (`test_perturb.py`): blur keeps the mean and lowers gradient energy; the shuffle keeps every
  pixel value; the band swap leaves RGB untouched and takes extra bands from another tile; all are repeatable.
- [ ] Changes: `perturb.py`; `diagnose_features.py --perturb`. Heads are trained on clean features and scored on
  perturbed `valid` and `test` tiles.
  - blur, both models: does the prediction rely on fine detail?
  - 2×2 quadrant shuffle, both models: does it rely on layout? The quadrants are 112 px, the smallest block that
    lines up with both patch sizes (14 and 16), so no patch is cut for either model.
  - extra bands swapped with another tile, Panopticon all: does it rely on the spectrum?
- [ ] Verify: full suite. Run on m-so2sat and m-bigearthnet, where the models differ most.
- [ ] Results document: drop in score per perturbation. **Classification summary, then stop for review:** the
  segmentation phases go ahead only if you still want them.

### Phase 5: Segmentation data and patch tokens
*Changed on 2026-12-23 after checking the files, approved:* only m-SA-crop-type is used. In m-cashew-plant both test places
are fully covered by training tiles, so a score there measures memory. Label 0 ("No Data", half the pixels) is ignored,
stored values are read as reflectance × 255, and uncertainty is computed over places, because a place appears on up to
5 dates. Details: [geobench-s2-bands.md](../research/geobench-s2-bands.md).

- [x] **Needs your OK first:** download `m-cashew-plant.zip` (1.3 GB) and `m-SA-crop-type.zip` (1.4 GB) from the
  Hugging Face dataset `recursix/geo-bench-1.0`, with the existing `download_task.py`.
- [x] Before coding: check splits, tile size, band order and value scale, label values and no-data label on the
  real files, and record them in `docs/research/geobench-s2-bands.md`. Two classification tasks store wrong band
  names, so names are not trusted. If the files do not fit this plan, stop and update it.
- [x] Tests first (`test_segmentation.py`): image and mask stay aligned; the no-data label is ignored; both
  models give a 16×16 grid; token order is row by row; IoU matches a hand-computed case.
- [x] Changes: `segmentation.py` with its own band layouts, so `S2_LAYOUTS` and the classification code stay
  untouched. Tokens cached as float16 by the first part of `diagnose_segmentation.py`.
- [x] Verify: full suite. Extract m-SA-crop-type for DINOv3 and the three Panopticon variants.

### Phase 6: Segmentation diagnosis
- [x] Tests first: the boundary band of a two-region mask has the expected pixels; boundary and interior
  together cover all valid pixels; the bootstrap resamples whole places, not tiles or pixels.
- [x] Changes: linear head on patch tokens, upsampled to the mask; `diagnose_segmentation.py` reports, for each
  model and joined: mIoU, IoU per class, boundary and interior IoU, score by object size, error overlap per
  pixel, and per-patch spectral R². Maps: PCA of the tokens and "only DINOv3 right / only Panopticon right" for
  a few `valid` tiles, picked by a fixed rule and not by hand.
- [x] Verify: full suite. Run m-SA-crop-type, seeds 0, 1, 2.
- [x] Results document: segmentation tables, and the final table *finding → evidence → what it suggests for
  fusion*. README notes.

## Compute and disk
Apple M5, MPS. Extraction figures are calculated from the measured 17–20 tiles/s of Panopticon on all bands.

| Phase | Work | Machine time |
|---|---|---|
| 1 | Cached features | minutes |
| 2 | 2 variants × 93,000 tiles | up to about 3 h (fewer bands may be faster) |
| 3 | Reads the tiles again for the targets, no model | not measured |
| 4 | 5 passes × about 4,000 tiles | about 20 min, if DINOv3 runs at a similar speed |
| 5, 6 | Two segmentation tasks | estimated after the download, once split sizes are checked |

Long extractions run in the background with keep-awake on: the Mac slept during the last one. Tasks run one
after the other, since they share one GPU. Token cache: about 0.9 MB per tile for one DINOv3 and one Panopticon
variant together; 663 GB are free.

## Risks
- **Linear tools only.** Ridge and R² miss non-linear content. "Not linearly readable" is not "absent"; the
  document words it that way.
- **"Unique" is not "useful".** A unique part that predicts labels may still add nothing over the other model.
  The gain of joined over single is the measure of use; the unique-part score only describes.
- **The models differ in size, patch size and training data,** not only in bands. The Panopticon variants
  control the bands; nothing here controls the rest.
- **Subsets may be unusual input.** Panopticon was trained on varying channel sets, but a weak RGB-only result
  could still partly reflect that.
- **Perturbed images are unnatural.** A drop shows reliance in that setting. Compare drops between models, not
  their absolute size.
- **Small evaluation sets.** m-so2sat has 58 test tiles per class. Segmentation rests on one dataset: crops in one region.
  Only differences whose interval excludes 0 are reported as findings.
- **Regression in the classification path.** Phase 2 edits code behind published numbers; the unchanged-default
  test covers it.

## Open questions
1. **Commit first?** The Panopticon code this plan edits is not committed yet. Recommended: commit the finished
   fusion work before Phase 1, so this diff can be reviewed by itself.
2. **Segmentation downloads:** OK to fetch the two files of Phase 5 (2.8 GB in total) when we get there?

## Progress log
- **Phase 1 (2026-12-23): done.** Results: [dino-panopticon-feature-diagnosis.md](../results/dino-panopticon-feature-diagnosis.md).
  - Tests: 287 passed, 2 skipped, 0 failed (baseline 273 passed, 2 skipped; 14 new).
  - Ranking check passed on all five tasks.
  - Per-class score is F1 (average precision for multi-label), not recall as in the first look: recall rewards
    predicting a class too often. Error overlap on multi-label tasks counts only (tile, class) pairs that are
    positive or predicted. The plan left both open.
  - The unique part of the train split is cross-fitted; in-sample residuals would be too small.
  - The ridge grid was widened to 1e-5..100 after the first run picked values at its ends.
  - The first look's DINOv3 classes (compact high rise, scattered trees) were not confirmed.
  - Open question 1 (commit first) is not answered; nothing is committed. Phase 2 edits uncommitted files.
- **Phase 2 (2026-12-23): done.** H3 holds in part: the bands help Panopticon alone on three tasks, but inside the
  fusion clearly on m-so2sat only.
  - Tests: 309 passed, 2 skipped, 0 failed (baseline 295 passed, 2 skipped; 14 new).
  - Ran on gpu-box instead of the Mac: 20 extractions in 17 minutes, eight at a time.
  - Addition to the plan: each side of `diagnose_features.py` takes several feature folders, so that differences between
    two fusions get an interval.
  - DINOv3 and all-band Panopticon were extracted again, so that every feature set has the same machine and settings.
  - Open for Phase 3 or later: DINOv3's RGB is clipped at reflectance 0.286 and Panopticon's is not.
- **Phase 5 (2026-12-23): done**, before Phases 3 and 4, which are postponed. Changed after checking the files: see the
  note at the top of Phase 5.
  - Tests: 320 passed, 2 skipped, 0 failed (baseline 309 passed, 2 skipped; 11 new).
  - Tokens of all 5,000 tiles for the four feature sets are on gpu-box only, in `features/segmentation/m-SA-crop-type/`
    (8 GB). Extraction took about 3 minutes.
  - Check on the real tokens, 300 `valid` tiles: a linear fit predicts the mean red value of a token's own patch with R²
    0.92 to 0.94 for all four sets, and 0.42 to 0.45 when the grid is transposed or flipped. So the token order is right.
  - `diagnose_segmentation.py` holds only the extraction so far; the diagnosis itself is Phase 6.
- **Phase 6 (2026-12-23): done.** DINOv3 beats Panopticon on m-SA-crop-type, joining adds 2.3 / 2.5 mIoU points over
  DINOv3, mostly from the extra bands. DINOv3's lead is not larger at boundaries, so H1 is not supported here.
  - Tests: 330 passed, 2 skipped, 0 failed (baseline 320 passed, 2 skipped; 10 new).
  - The first grid had DINOv3's learning rate at its end; it was moved up before the reported run.
  - Score by object size is the mIoU over the pixels of areas of that size, an area being connected pixels of one class.
  - The map figure is copied to `docs/results/dino-panopticon-segmentation-maps.png`, since `results/` is not in git.
