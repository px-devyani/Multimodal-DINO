# Plan: Panopticon features and a fused DINOv3 + Panopticon linear probe

- **Date:** 2026-12-21
- **Research:** [docs/research/dino-rgb-plus-geofm-feature-fusion.md](../research/dino-rgb-plus-geofm-feature-fusion.md)
- **Status:** Done (2026-12-21)

## Goal

For the five Sentinel-2 classification tasks (m-eurosat, m-brick-kiln, m-so2sat, m-bigearthnet, benv2) there is a results table comparing three frozen-feature linear probes, 3 seeds each:

1. DINOv3 ViT-L SAT on RGB (existing cached features, tag `…sat493m-eadcf0ff-fixedrgb`).
2. Panopticon ViT-B/14 on all Sentinel-2 bands the task has.
3. Both concatenated, each standardised separately.

The table makes it possible to say whether adding Panopticon's all-band features to DINOv3 helps, and by how much.

## Out of scope

- m-forestnet (Landsat) and m-pv4ger (aerial RGB): not Sentinel-2, no all-band loader.
- Panopticon on non-RGB bands only, and Panopticon on RGB only (the controls that separate "extra bands" from "second model"). The code will allow them with one extra flag later; they are not run here.
- Segmentation, learned fusion (gating, attention), late fusion of logits.
- Fine-tuning Panopticon. kNN on fused features.
- Sentinel-1 channels of m-so2sat.

## Approach

**Extraction.** Panopticon is loaded with `torch.hub.load('Panopticon-FM/panopticon', 'panopticon_vitb14')`, as its README documents. Its forward takes a dict: `imgs` (B, C, H, W) and `chn_ids` (B, C), the wavelength of each channel in nm. It was pretrained on 224 px inputs with "standard normal normalization". One call to `get_intermediate_layers(x, n=[11], return_class_token=True)` gives the last block's patch tokens (16 × 16 × 768) and CLS token (768).

Features are saved in the format the repo already uses, `{cls, patch_mean, labels}` in `features/<task>/panopticon_vitb14-allbands/{train,valid,test}.npz`. Because the format is the same, the existing `evaluate.py` scores "Panopticon alone" with no change.

**Input.** A new dataset class gives Panopticon only the bands a task really has (no zero-filled channels, unlike `GeoBenchS2`), each z-scored, in a fixed order, together with the matching wavelengths. It reuses `S2_LAYOUTS` for the storage indices and scale factors, so the band mapping that was already checked in `docs/research/geobench-s2-bands.md` is not duplicated. Tiles are resized to 224, as for DINOv3.

**Fusion.** `evaluate.py` gets `--features-b <dir>` and `--standardise`. With `--features-b`, the probe input of each directory (CLS + mean patch) is built separately and the two are concatenated (2048 + 1536 = 3584 dims). `--standardise` z-scores every dimension with the mean and std of the train split, per directory, before concatenating. The labels of the two directories must be identical for every split, which also proves the sample order matches.

**Fair comparison.** The existing DINOv3 numbers were produced without standardisation. Standardising changes a linear probe trained with SGD, so the two single-model probes are re-run with `--standardise` too. The table then shows, for each of the three setups, numbers that differ only in the features.

**Why this over alternatives.**
- Concatenation rather than a learned fusion: it stays a linear probe, and the literature in the research note found learned routers collapse onto the stronger model.
- A new dataset class rather than reusing `GeoBenchS2`: that class puts RGB on a clipped display scale with DINOv3's RGB mean and std and zero-fills missing bands. Panopticon expects z-scored bands and can simply be given fewer channels.
- An `extract_fn` parameter on `extract_split` rather than a second extraction loop: the batching, caching and label handling stay in one place.

## Files to change

| File | Change | Why |
|---|---|---|
| `benchmarking/panopticon.py` (new) | Sentinel-2 wavelength table; `GeoBenchS2Bands` dataset; `load_panopticon`; `panopticon_extract` | Panopticon's input and feature extraction |
| `benchmarking/tests/test_panopticon.py` (new) | Tests for the above | TDD |
| `benchmarking/features.py` | `extract_split` gets an optional `extract_fn` (default: `misc.backbone.extract`) | Reuse the extraction loop and cache for a second model |
| `benchmarking/tests/test_features.py` | Test for `extract_fn` | TDD |
| `benchmarking/scripts/extract_features.py` | `--panopticon` flag and its branch | Command-line entry |
| `benchmarking/probes.py` | `standardise` and `fused_probe_input` helpers | Fusion logic, testable without the CLI |
| `benchmarking/tests/test_probes.py` | Tests for the helpers | TDD |
| `benchmarking/scripts/evaluate.py` | `--features-b`, `--standardise`, result naming | Command-line entry |
| `benchmarking/tests/test_evaluate.py` (new) | CLI tests on tiny fake feature folders | TDD; `evaluate.py` has no test file today |
| `docs/results/panopticon-dinov3-fusion.md` (new) | Results table and commands | Phase 4 output |
| `README.md` | Two usage lines | Document the new flags |

`extract_features.py` and `test_features.py` have uncommitted changes in the working tree (see Open questions).

## Phases

### Phase 1: Panopticon input dataset (no model)

- [x] Tests first, in `test_panopticon.py`, with the fake geobench datasets used in `test_data_s2.py`:
  - each of the five tasks returns exactly the bands it has, in the documented order (m-brick-kiln without B6 and B9, m-so2sat without B1 and B9, the others 12 bands);
  - `chn_ids` has one wavelength per returned channel, in the same order;
  - each band is `(reflectance − mean) / std` with the given statistics; m-so2sat's 0..1 values are scaled first;
  - output is `(C, 224, 224)`; a no-data pixel becomes 0;
  - an integer label and a multi-label 0/1 vector both pass through; an unknown task raises.
- [x] Changes: `S2_WAVELENGTHS_NM`, `GeoBenchS2Bands` in `benchmarking/panopticon.py`.
- [x] Verify: `.venv/bin/pytest -q` (full suite).

### Phase 2: Panopticon extraction

- [x] Tests first:
  - `panopticon_extract` with a fake model whose `get_intermediate_layers` returns known tokens: returns `cls` (B, D) and `patch_mean` (B, D) equal to the mean over tokens, and passes `chn_ids` repeated per batch item;
  - `extract_split(..., extract_fn=f)` calls `f` and still returns `cls`, `patch_mean`, `labels`; without it the behaviour is unchanged (existing tests untouched);
  - `extract_features.py --panopticon`: writes to `features/<task>/panopticon_vitb14-allbands/`; rejected together with `--adapter`, `--fixed-rgb`, `--weights`, `--window`, or a task outside `S2_LAYOUTS`; a cached folder is reused without loading the model;
  - the per-band mean and std of a task's train split are computed on reflectance x 10,000 over the task's bands and cached as JSON (added after Phase 1, see Progress log);
  - one opt-in test that loads the real weights and checks output shapes (skipped unless an environment variable is set, like `test_real_eurosat.py`).
- [x] Changes: `load_panopticon`, `panopticon_extract`; `extract_fn` in `features.py`; the `--panopticon` branch in `extract_features.py`.
- [x] Verify: `.venv/bin/pytest -q`. Then a manual smoke run on m-eurosat (4,000 tiles), reporting images per second and whether MPS works. **Stop here**: this number replaces the 1.5–2.5 h estimate.

### Phase 3: Fused probe

- [x] Tests first:
  - `standardise` uses the train split's mean and std for all three splits; a constant dimension does not produce NaN;
  - `fused_probe_input` returns 3584-dim rows for a 1024-dim and a 768-dim model, each block standardised separately;
  - different labels in the two folders raise an error naming the split;
  - `evaluate.py` without the new flags writes the same file name and summary row as today; with `--features-b` the name is `<a>+<b>`, with `--standardise` it ends in `-std`.
- [x] Changes: helpers in `probes.py`; flags in `evaluate.py`.
- [x] Verify: `.venv/bin/pytest -q`.

### Phase 4: Run and write up (no code)

- [x] Extract Panopticon features for the remaining four tasks.
- [x] Per task, seeds 0, 1, 2, linear probe only (`--skip-knn`), `--multilabel` for m-bigearthnet and benv2:
  - DINOv3 `--standardise`;
  - Panopticon, raw and `--standardise`;
  - DINOv3 + Panopticon `--standardise`.
- [x] Check that no chosen learning rate sits at either end of the grid; report it if one does.
- [x] Write `docs/results/panopticon-dinov3-fusion.md`: mean and spread over seeds, next to the existing DINOv3 numbers; add the README lines.
- [x] Verify: `.venv/bin/pytest -q`; the numbers in the table match `results/summary.csv`.

## Risks

- **Wrong wavelengths or band order** would silently give Panopticon scrambled input. Covered by the Phase 1 order tests, and by taking the wavelengths from Panopticon's own Sentinel-2 config rather than from memory (to be read in Phase 1; the README shows only RGB: 664, 559, 493).
- **Normalisation mismatch.** The README says only "standard normal normalization". If Panopticon's evaluation code uses something different (for example reflectance clipping), features will be worse than they should be and the comparison unfair to Panopticon. Mitigation: read their Sentinel-2 evaluation config in Phase 1, and compare the m-eurosat result with the number their paper reports.
- **MPS support.** Panopticon's channel-attention layer is untested on MPS here. Fallback is CPU, which could make extraction several times slower. Found in the Phase 2 smoke run, before the long run.
- **Sample order.** Both feature sets must list samples in the same order. Covered by the label-equality check in Phase 3.
- **Standardisation changes the baseline.** Handled by re-running the single-model probes standardised, so the comparison is like for like.
- **torch.hub runs code from GitHub.** `torch.hub.load` downloads and executes the Panopticon repository. Mitigation: pin a commit hash in the call, and you approve the download before the first run.
- **m-eurosat is L1C** while any global statistics are L2A. This already applies to the existing all-band pipeline; noted, not solved here.

## Open questions

1. **Band statistics for z-scoring.** Options: (a) per-task mean and std from each task's train split, cached to JSON; (b) MMEarth's global L2A statistics, already used for the extra bands. I recommend (a): it is what "standard normal" most directly means and needs no assumption about MMEarth's file holding raw RGB statistics. It costs one extra pass over each train split.
2. **Loading route.** `torch.hub` pinned to a commit (recommended, documented in their README) or adding TorchGeo ≥ 0.7 as a dependency. Either way the first run downloads code and weights; do you approve that download?
3. **Uncommitted changes.** `benchmarking/scripts/extract_features.py` and `benchmarking/tests/test_features.py` are modified but not committed. Should those be committed before Phase 2 touches the same files?
4. **Patch token layer.** Use the last block only (recommended, matches the DINOv3 probe), or average the four blocks their README example uses (3, 5, 7, 11)?

### Resolved at approval (2026-12-21)

The plan was approved without changes, so the recommended options apply:

1. Per-task train-split statistics.
2. `torch.hub` pinned to a commit. The download is still confirmed with the user before the first real run in Phase 2.
3. The uncommitted changes were committed first (the patch-size 8 finetuning work, one commit).
4. Last block only.

## Progress log

(Filled in during implementation: phase, date, result, notes.)

- **Phase 1, 2026-12-21: done.** `.venv/bin/pytest -q`: 257 passed, 1 skipped (baseline 242 passed, 1 skipped). No deviation.
  - Wavelengths are the `gaussian.mu` values of Panopticon's evaluation code (geobreeze `sensors/sentinel2.yaml`), rounded to 0.01 nm.
  - Normalisation checked: geobreeze's GEO-Bench loader z-scores with the dataset's own mean and std (`normalization_stats()`), no clipping and no division by 10,000. This matches the per-task statistics chosen at approval. Its per-dataset band order was not read; it does not matter because each channel carries its wavelength.
  - Note for Phase 2: Phase 1 takes mean and std as arguments. Computing and caching them per task was not listed in any phase, so a test line was added to Phase 2.
- **Phase 2, 2026-12-21: code and tests done, smoke run pending.** `.venv/bin/pytest -q`: 263 passed, 2 skipped (baseline 257 passed, 1 skipped; the new skip is the opt-in real-model test, `PANOPTICON_NETWORK_TEST=1`).
  - `torch.hub` is pinned to commit `24a229a` of Panopticon-FM/panopticon (its `HEAD` on 2026-12-21), with `skip_validation=True` because the validation only accepts branches and tags.
  - Added beyond the listed changes: `compute_band_stats` / `load_or_compute_band_stats` (the test line added after Phase 1), and a check that `--size` is a multiple of 14 with `--panopticon`.
  - Not yet verified against the real model: `get_intermediate_layers(x, n=1, return_class_token=True)` is the DINOv2 call for the last block; the README shows it with a list of block indices. The smoke run will confirm it, together with MPS support and the speed.
- **Phase 2, 2026-12-21: done.** `.venv/bin/pytest -q`: 264 passed, 2 skipped. With `PANOPTICON_NETWORK_TEST=1` the real-model test passes too.
  - Bug found with the real model and fixed, with a test: Panopticon floor-divides the wavelengths it is given **in place**. `panopticon_extract` passed an expanded view of the dataset's `chn_ids`, so every batch would have shrunk the wavelengths further. It now passes a copy (`repeat`).
  - Smoke run, m-eurosat, MPS, batch 32: 234 s for 4,000 tiles end to end, including a 12 s weights download (378 MB, cached at `~/.cache/torch/hub/panopticon_vitb14_teacher.pth`) and the band-statistics pass over the train split. About 17 tiles per second. `get_intermediate_layers(x, n=1, return_class_token=True)` works; features are 768 wide.
  - Sanity probe (seed 0, results written outside `results/`): linear 97.60 test / 97.80 valid, kNN 96.10 test. DINOv3 fixed-RGB baseline on the same task: 95.23.
  - New estimate for Phase 4: the remaining 89,000 tiles at this speed take about 1.5 h. The large-tile tasks (120 px) may load slower than m-eurosat's 64 px tiles.
- **Phase 3, 2026-12-21: done.** `.venv/bin/pytest -q`: 273 passed, 2 skipped (baseline 264 passed, 2 skipped). No deviation.
  - `standardise` and `fused_probe_input` in `probes.py`; `--features-b`, `--standardise` and `features_name` in `evaluate.py`. Without the new flags the file names and summary rows are unchanged.
  - With `--features-b`, kNN (when not skipped) also runs on the joined features. Phase 4 uses `--skip-knn`.
- **Phase 4, 2026-12-21: done.** Results: [docs/results/panopticon-dinov3-fusion.md](../results/panopticon-dinov3-fusion.md).
  - Joined probe vs the better single model: m-bigearthnet +2.0 micro-F1 / +2.3 mAP, benv2 +1.0 / +1.1, m-so2sat +0.1, m-eurosat −0.5, m-brick-kiln −0.3.
  - No chosen learning rate at an end of the grid in the new runs.
  - Extraction of m-so2sat took 84 min of wall time because the Mac slept; the others ran at 17 to 20 tiles per second.
  - 84 rows were added to `results/summary.csv`. README: two usage notes.
