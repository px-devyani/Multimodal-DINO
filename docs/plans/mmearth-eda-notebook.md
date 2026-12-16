# Plan: MMEarth data-analysis notebook
- **Date:** 2026-12-15
- **Research:** none (targeted investigation only; findings summarised under "What the data offers")
- **Status:** Approved (2026-12-15, with the recommended defaults; see "Decisions")

## Goal
A notebook, `finetuning/notebooks/mmearth_eda.ipynb`, that runs top to bottom on the local
MMEarth100k copy (`data/mmearth/data_100k_v001/`) and answers:

1. **How many samples** there are, and how many the finetuning actually trains on.
2. **How big a sample is**: pixels, bands, ground footprint, ViT patch tokens, bytes.
3. **Where the samples are**: world maps.
4. **When the samples were acquired**: time plots.

Sections 1, 3 and 4 use metadata only, so they run in seconds. Nothing reads the 48 GB
HDF5 pixel arrays except the optional Phase 4.

## Out of scope
- Any change to `finetuning/data.py`, the training code or the hold-out split.
- Non-Sentinel-2 modalities beyond listing their shapes (Sentinel-1, ASTER, ERA5, ...).
- Comparison with other datasets (GEO-Bench, SAT-493M).

## What the data offers (verified on disk)
- `data_100k_v001.h5`: 99,947 rows. `sentinel2` is (13, 128, 128) uint16. A `metadata`
  compound dataset gives `tile_id` and `S2_type` per row.
- `data_100k_v001_tile_info.json`: keyed by `tile_id`, with `S2_DATE`, `S2_type`, `lat`,
  `lon`, `CRS`, `biome`, `eco_region`. It has 100,401 entries, 454 more than the HDF5.
- S2 product type: 28,708 L2A and 71,239 L1C rows. Finetuning uses L2A only.
- `splits.json` is train-only; the train/hold-out split is ours (`holdout_mask`, 10° cells, 5%).
- `saturated_rows_l2a.json`: cached list of saturated L2A rows dropped from training.
- No cloud-fraction field; it would have to be computed from `sentinel2_cloudmask` / `scl`.
- Ground resolution is not recorded in the repo. 10 m is the MMEarth convention and will be
  stated in the notebook as taken from the MMEarth paper, not measured.

## Approach
All table-building logic goes in a small tested module, `finetuning/eda.py`. The notebook
only calls it and plots. This keeps the logic under TDD and the notebook short enough to review.

The module builds one pandas DataFrame with **one row per HDF5 row**:
`row, tile_id, s2_type, date, lat, lon, biome, eco_region, crs, split, saturated`.
`split` and `saturated` reuse `holdout_mask` and `load_or_find_saturated_rows` from
`finetuning/data.py`, so the notebook's counts cannot drift from what training sees.

Alternative rejected: doing everything inline in notebook cells. Faster to write, but
untestable and the join between `tile_info.json` and HDF5 rows is exactly where a silent
mistake would hide (the 454-entry mismatch).

### Refined notebook outline
| # | Section | Content |
|---|---|---|
| 0 | Setup | Paths, load the metadata table, list files and sizes on disk |
| 1 | Sample counts | Funnel table: tile_info entries → HDF5 rows → by S2 type → train / hold-out → minus saturated = samples trained on. Bar chart of the same. Note on the 454 tile_info entries with no HDF5 row |
| 2 | Sample and patch size | 128×128 px, 13 bands stored / 12 used, uint16; footprint 1.28 km at 10 m; ViT/16 → 8×8 = 64 patch tokens at native size; bytes per sample raw vs gzip on disk; table of all modalities with shape and dtype |
| 3 | Where | (a) global density map (hexbin); (b) points coloured by train / hold-out, which makes the 10° hold-out cells visible; (c) L2A vs L1C; (d) coloured by biome; (e) latitude histogram, sample count per biome |
| 4 | When | (a) samples per month over the full date range, stacked L2A / L1C; (b) month-of-year histogram, split by hemisphere to show seasonal coverage; (c) samples per year; (d) latitude × date scatter to show season-by-latitude gaps; (e) train vs hold-out date distributions overlaid |
| 5 | Pixel-level checks (optional, Phase 4) | On a fixed random subsample (~2,000 L2A rows): RGB gallery grid, per-band reflectance histograms against `band_stats.json`, cloud fraction from `sentinel2_cloudmask`, fraction of no-data pixels |
| 6 | Summary | One table of the headline numbers |

Additions beyond the original four bullets: the count funnel (1), the biome and
train/hold-out views (3b, 3d, 3e), hemisphere-aware seasonality (4b, 4d), and the
optional pixel-level section (5).

## Files to change
| File | Change | Why |
|---|---|---|
| `finetuning/eda.py` | New. `load_metadata_table(root) -> DataFrame`, `count_funnel(df) -> DataFrame` | Tested logic behind the notebook |
| `finetuning/tests/test_eda.py` | New. Fake-HDF5 fixtures in the style of `test_data.py` | TDD for the module |
| `finetuning/notebooks/mmearth_eda.ipynb` | New | The deliverable |
| `requirements.txt` | Add `pandas`, `matplotlib`, `jupyter`, `cartopy` (pending open questions 2 and 3) | None are installed in `.venv` today |

`finetuning/data.py` is read, not changed.

## Phases
### Phase 1: metadata table module
- [ ] Tests first (`finetuning/tests/test_eda.py`, fake HDF5 + fake tile_info):
  - one DataFrame row per HDF5 row, in HDF5 row order
  - tile_info entries with no HDF5 row are excluded; an HDF5 tile_id missing from tile_info raises
  - `date` parsed to datetime; `s2_type` decoded from bytes to `l2a` / `l1c`
  - `split` matches `select_rows(root, "train" | "holdout", s2_type)` for both types
  - `saturated` matches `load_or_find_saturated_rows` for L2A, and is NA for L1C
  - `count_funnel` totals are consistent (train + hold-out = rows per type)
  - real-data test, skipped when the HDF5 is absent: 99,947 rows, 28,708 L2A
- [ ] Changes: add `finetuning/eda.py`; add dependencies to `requirements.txt` and install them.
- [ ] Verify: `.venv/bin/pytest -q` (full suite).

### Phase 2: notebook sections 0-2 (setup, counts, sizes)
- [ ] Tests first: none new; logic is covered by Phase 1.
- [ ] Changes: create the notebook with sections 0, 1, 2.
- [ ] Verify: `.venv/bin/jupyter nbconvert --to notebook --execute finetuning/notebooks/mmearth_eda.ipynb`
  runs clean; `.venv/bin/pytest -q`; eyeball the funnel numbers against the Phase 1 plan notes.

### Phase 3: notebook sections 3-4 (maps, time) and 6 (summary)
- [ ] Tests first: none new.
- [ ] Changes: add sections 3, 4, 6.
- [ ] Verify: same `nbconvert --execute` run; `.venv/bin/pytest -q`; visual review of each figure.

### Phase 4 (optional): pixel-level checks, section 5
- [ ] Tests first: `sample_rows(df, n, seed)` returns a deterministic, sorted subsample;
  `cloud_fraction(mask)` on a hand-built mask.
- [ ] Changes: add the two helpers to `finetuning/eda.py`; add section 5.
- [ ] Verify: `nbconvert --execute`; `.venv/bin/pytest -q`. Expect a few minutes of HDF5 reads.

## Risks
- **Wrong join between tile_info and HDF5 rows.** Covered by the Phase 1 row-order and missing-key tests.
- **Biome integer → name mapping.** The 14 biome ids need names for the legend. If the mapping
  cannot be confirmed from MMEarth's own source, the notebook shows ids only and says so.
- **cartopy** downloads Natural Earth coastlines on first use (needs network once) and is the
  heaviest new dependency. Fallback: plain lon/lat matplotlib axes with no coastlines.
- **Saturated-row cache.** If `saturated_rows_l2a.json` is missing, building it scans all L2A
  tiles (~1 minute). It is present today.
- **Notebooks are not unit-tested.** Mitigated by keeping logic in `eda.py` and executing the
  notebook end to end as the verify step.

## Decisions (approved 2026-12-15)
1. **Scope:** all 99,947 rows, with an L2A / L1C breakdown.
2. **Map library:** cartopy with coastlines.
3. **Dependencies:** `pandas`, `matplotlib`, `jupyter`, `cartopy` go in `requirements.txt`.
4. **Phase 4:** included, as the last phase.
5. **"Size of samples, patches":** image size (128×128 px, 1.28 km) plus ViT patch-token count.
6. **Notebook outputs:** committed with figures embedded.

## Open questions
None.

## Progress log
(Filled in during implementation: phase, date, result, notes.)
