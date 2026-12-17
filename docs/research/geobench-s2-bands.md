# GEO-Bench Sentinel-2 bands: what each classification task stores

- **Date:** 2026-12-15
- **For:** `docs/plans/ablations-mlflow-tracking.md`, Phase 6 (evaluating a finetuned 12-band model)
- **Sources:** the local download in `~/dataset/geobench/classification_v1.0` (band names from `geobench`, value
  statistics from 40 evenly spaced train samples per task); geo-bench issues #28 and #29; MMEarth's
  `band_stats.json` in `data/mmearth/data_100k_v001`.

## What the model was trained on (MMEarth)

12 channels: R, G, B (B4, B3, B2), then B1, B5, B6, B7, B8A, B8, B9, B11, B12. Level L2A, values are
reflectance × 10,000. RGB is scaled with a fixed factor and gain; the extra bands are z-scored with MMEarth's
L2A statistics:

| | B1 | B5 | B6 | B7 | B8A | B8 | B9 | B11 | B12 |
|---|---|---|---|---|---|---|---|---|---|
| L2A mean | 1310 | 2222 | 2778 | 2978 | 3126 | 3084 | 3190 | 2409 | 1818 |
| L2A std | 2291 | 2258 | 2007 | 1901 | 1803 | 1969 | 1933 | 1480 | 1396 |
| L1C mean (for comparison) | 1855 | 1839 | 2412 | 2696 | 2898 | 2611 | 970 | 2164 | 1475 |

## Per task

| Task | Label | Tile | Value scale | Level | Of the 9 extra bands | Usable now |
|---|---|---|---|---|---|---|
| m-eurosat | single | 64 px | reflectance × 10,000 (int16) | L1C | all 9 present (plus B10, unused) | yes |
| m-brick-kiln | single | 64 px | reflectance × 10,000 (float) | not stated | 7 present; **B6 and B9 missing** | yes |
| m-so2sat | single | 32 px | reflectance 0–1 (float), so × 10,000 | L2A (So2Sat LCZ42) | 7 present; **B1 and B9 missing** | yes |
| m-bigearthnet | **multi-label** | 120 px | reflectance × 10,000 | L2A | all 9 present | yes (multi-label probes, 2026-12-16) |
| m-forestnet | single | 332 px | 8-bit Landsat 8 | – | not Sentinel-2 | no |
| m-pv4ger | single | 320 px | 8-bit aerial RGB | – | not Sentinel-2 | no |

m-so2sat also stores 8 Sentinel-1 channels; they are ignored.

## Stored band names are wrong in two tasks

The local download has the wrong names (the upstream fix in geo-bench PR #30 is in the converter, not in this
data). RGB (B2, B3, B4) is named correctly in both; the existing RGB pipeline is unaffected.

**m-eurosat** (issue #28): the source files end with B8A, the converter assumed B8A after B8.

| Stored index | Stored name | Really | Median in the data |
|---|---|---|---|
| 8 | 08A | B9 | 763 |
| 9 | 09 | B10 (cirrus) | 12 |
| 10 | 10 | B11 | 1913 |
| 11 | 11 | B12 | 1127 |
| 12 | 12 | B8A | 2672 |

Indices 0–7 are B1–B8 as named. The medians agree with this mapping (B10 near zero, B8A close to B8).

**m-brick-kiln** (issue #29): the source exports 13 channels that are not the 13 Sentinel-2 bands.

| Stored index | Stored name | Really | Median in the data |
|---|---|---|---|
| 0–4 | 01–05 | B1, B2, B3, B4, B5 | 594, 652, 846, 743, 1087 |
| 5 | 06 | B7 | 2060 |
| 6 | 07 | B8A | 2227 |
| 7 | 08 | B8 | 2169 |
| 8 | 08A | B11 | 1671 |
| 9 | 09 | B12 | 1067 |
| 10–12 | 10, 11, 12 | TCI_R, TCI_G, TCI_B (true-colour image, 0–255) | 76, 86, 67 |

The index list comes from the issue; the medians agree with it (three channels in the 0–255 range, SWIR-like
values at 8 and 9).

## m-bigearthnet: stored names are right (checked 2026-12-16)

12 channels, no B10, in the order B1–B8, B8A, B9, B11, B12, as named. Medians over 40 evenly spaced train
samples: 293, 390, 620, 571, 1056, 1949, 2205, 2369, 2459, 2467, 1984, 1205. They rise through the red edge,
B8A is close to B8, B9 is as bright as B8A (as expected for L2A; in L1C it is much darker), and the two SWIR
bands fall off. Labels are a 0/1 vector of 43 classes, about 4 per tile. Splits: 20,000 / 1,000 / 1,000.

## What this means for the evaluation

1. **Units can be mapped for all three single-label tasks.** m-so2sat needs × 10,000; the other two are already
   in MMEarth's unit.
2. **Bands must be picked by stored index, per task**, not by name, with the two tables above.
3. **Missing bands** (brick-kiln: B6, B9; so2sat: B1, B9) are filled with zero after z-scoring, which is the band
   mean. This is the same value band dropout gives the student, so runs trained with band dropout should cope
   better; that is an effect to keep in mind when reading the ablation.
4. **m-eurosat is L1C, the model saw L2A.** With L2A statistics, B9 sits about 1.1 std below what the model saw
   (L1C mean 970 against L2A 3190) and B1 about 0.25 std above; the other bands shift by less than 0.25 std.
   Choices: (a) accept the shift and z-score everything with the L2A statistics, as in training; (b) zero-fill
   B9 on m-eurosat and keep the rest; (c) z-score m-eurosat with MMEarth's L1C statistics. (a) is the simplest
   and treats all tasks alike; (c) hides the level difference from the model but uses statistics it was not
   trained with.
5. **The RGB-only baseline must use the same RGB scaling as the finetuned models** (fixed factor and gain, not
   the percentile scaling of the existing results), otherwise the scaling is confounded with finetuning. An
   untrained adapted model gives exactly that baseline, by step-0 equality.
6. **m-bigearthnet is the closest match to the training data** (L2A, all 12 bands, same unit) but needs a
   multi-label probe, which the benchmarking code does not have. Worth a later plan.
7. **Tile sizes differ from training** (MMEarth 128 px at 10 m; these are 32–64 px, resized to 224 as in the
   existing pipeline). Unchanged from the RGB evaluation.

## Not verified

- The processing level of m-brick-kiln (neither the data nor the issue states it).
- Whether m-eurosat indices 4–7 are exactly B5–B8; the names and medians are consistent with it.
