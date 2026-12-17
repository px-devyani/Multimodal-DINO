# GEO-Bench-2 Sentinel-2 classification data: BigEarthNet V2 and TreeSatAI

- **Date:** 2026-12-16
- **For:** `docs/plans/s2-classification-baseline-vs-finetuned.md`, Phase 5
- **Sources:** the Hugging Face repos `aialliance/benv2` and `aialliance/treesatai` (file lists from the HF API;
  index tables and a few samples read straight from the `.tortilla` files with HTTP range requests, nothing
  downloaded in full); the GEO-Bench-2 loaders `geobench_v2/datasets/benv2.py` and `treesatai.py`; Zenodo
  record 6780578 (TreeSatAI source archive).

## Summary

| | BigEarthNet V2 (`benv2`) | TreeSatAI (`treesatai`) |
|---|---|---|
| Download | one file, 9.10 GB | one file, 1.77 GB |
| Samples (train / validation / test) | 20,000 / 4,000 / 4,000 | 4,000 / 1,000 / 2,000 |
| Label | multi-label, 19 classes, about 2.9 per tile | multi-label, 15 classes, about 1.9 per tile |
| Sentinel-2 raster | 12 bands, 120 × 120 px, uint16 | 12 bands, stored as 304 × 304 px, uint16 |
| Real Sentinel-2 resolution | 120 × 120 px at 10 m | **6 × 6 px at 10 m**, enlarged to 304 × 304 by pixel repetition |
| Band order as stored | B1–B8, B8A, B9, B11, B12 | B2, B3, B4, B8, B5, B6, B7, B8A, B11, B12, B1, B9 |
| Value scale | reflectance × 10,000 | reflectance × 10,000 |
| Of the 9 extra bands | all present | all present |
| Other modalities (not used) | Sentinel-1 VV, VH | aerial RGB + NIR at 0.2 m (304 × 304), Sentinel-1 |

## BigEarthNet V2

- Stored band order checked against medians over 12 evenly spaced samples: 318, 421, 752, 766, 1238, 2188,
  2348, 2535, 2562, 2609, 2274, 1363. Same shape as m-bigearthnet: rising through the red edge, B8A close to
  B8, B9 as bright as B8A, SWIR falling off. Consistent with the loader's `band_default_order`.
- B9 as bright as B8A is the L2A pattern (in L1C, B9 is much darker). The loader's docs also call the modality
  "S2L2A". Processing level is not stated on the dataset card.
- It is a 28,000-tile subset of BigEarthNet V2, so both models can be run on all of it; no further
  subsampling is needed. For comparison, m-bigearthnet is 22,000 tiles and took about 35 minutes end to end.
- Labels are stored as a list of class names per tile (`labels` column); the 19 names and their order are in
  the loader (`label_names`).
- The raster's geotransform says 60 m pixels, which is wrong for 120 px tiles of a 1.2 km patch; pixel data
  is unaffected.

## TreeSatAI

- **The Sentinel-2 patch is 6 × 6 real pixels.** Checked on five samples across all three splits: every band
  of the 304 × 304 raster is made of 6 × 6 constant blocks (block edges at columns 51, 102, 152, 203, 254),
  with 34–36 distinct values per band. The 12-band, 304 × 304 raster of the first sample is 1,567 bytes
  compressed. GEO-Bench-2 therefore uses the 60 m variant of the source archive, not the 200 m (20 × 20 px)
  one, and stores it enlarged to match the aerial image.
- A 60 m patch covers a small forest stand. Resized to 224 px for the model, each real pixel covers about
  37 × 37 px, more than two 16 px patches in each direction: the model sees 36 flat colour squares. The task
  was built for the aerial image (0.2 m), which is where the tree-species signal is; GEO-Bench-2's default
  band order for this dataset is the aerial RGB.
- Stored band order is the Zenodo order (B2, B3, B4, B8, B5, B6, B7, B8A, B11, B12, B1, B9); the first
  sample's band means agree with it (B8, B8A and B9 high, B11 and B12 lower, visible bands low).
- Labels: `species_labels` (list of genus names) with `dist_labels` (area share of each). The loader sets a
  class to 1 if it is listed. 15 class names occur in the index, matching the loader; its docstring says 13.

## Reading the files

A `.tortilla` file is a plain container: 2 magic bytes, the offset and length of an index table (Parquet) at
the end, and the samples in between. Each sample is itself a small tortilla holding one GeoTIFF per modality.
The index and the GeoTIFFs were read here with `pyarrow` and `rasterio`, both already installed.

Three ways to load the data:

| Option | New dependency | Notes |
|---|---|---|
| Own reader with `pyarrow` + `rasterio` | none | About 40 lines; only what is needed (S2 raster and labels) |
| `tacoreader` | one PyPI package | The official tortilla reader; the GEO-Bench-2 loader was written against an older API of it |
| `geobench_v2` | GitHub install only (not on PyPI); pulls in torchgeo, kornia, lightning | The reference loader, but it only adds band reordering and z-scoring, which we replace with our own preprocessing anyway |

## What this means for the evaluation

1. **BigEarthNet V2 fits the existing pipeline directly:** same band set, unit, tile size and label type as
   m-bigearthnet. It needs a reader for the file, the 19 class names, and a layout entry.
2. **TreeSatAI's Sentinel-2 input is too small to say anything about the weights.** 36 pixels per tile is a
   spectral signature, not an image; a difference between the two models there would mostly reflect how each
   handles an extreme upsampling, not what finetuning learned. Recommendation: drop it from this comparison
   and say so in the report.
3. **m-bigearthnet and BigEarthNet V2 overlap in source** (both are subsets of BigEarthNet, with 43 and 19
   classes); they are not independent evidence.

## Not verified

- The Sentinel-2 processing level of either dataset from a primary statement (inferred from band brightness).
- Whether BigEarthNet V2 tiles in GEO-Bench-2 overlap with m-bigearthnet tiles.
- The TreeSatAI 6 × 6 block structure on more than five samples.
