# GEO-Bench-2 Sentinel-2 segmentation data

- **Date:** 2026-12-24
- **For:** `docs/plans/finetuned-vs-dino-sentinel-tasks.md`, Phases 5 to 7
- **Sources:** the files themselves (every tile was read), the GEO-Bench-2 loaders, the source datasets' cards.

## CloudSEN12 (`cloudsen12`)

One file, 9.94 GB, from the Hugging Face repo `aialliance/cloudsen12`; its checksum matches. Each sample holds an image
(`s2l2a`) and a mask (`target`).

| | |
|---|---|
| Tiles train / valid / test | 4,000 / 535 / 975, as in the paper |
| Places (`roi_id`) | 1,623 / 107 / 195, up to 5 dates each |
| Places shared between splits | none; no test tile overlaps a train tile |
| Tile | 512 px at 10 m, of which 509 px are data |
| Stored channels | 14: B1–B8, B8A, B9, B11, B12, aerosol, water vapour. The last two are not used |
| Value scale | reflectance × 10,000, uint16 |
| Dates | January 2018 to July 2020 |
| Labels | 0 clear, 1 thick cloud, 2 thin cloud, 3 cloud shadow |
| Share of pixels in train | 55 / 26 / 10 / 9% |

- **Processing level: L2A.** The raster is named `s2l2a`. Medians of the clear pixels in B1…B12 order, train: 560, 628,
  880, 853, 1336, 2368, 2672, 2740, 2884, 2912, 2036, 1248: a red edge, B8A close to B8, and B9 as bright as B8A, as in
  the other L2A tasks. The GEO-Bench-2 band registry calls it L1C, which does not fit.
- **No offset to remove.** The product baselines are N0206 to N0209, from before the change of January 2022 that added
  1,000 to every value.
- **Padding:** the last 3 rows and 3 columns of every tile are 0 in all channels, 1.2% of the pixels, and labelled 0,
  "clear". The reader gives them no label. The GEO-Bench-2 loader keeps them, so scores differ slightly from that.
- **The fixed RGB scale saturates on clouds:** about 20% of all pixels are above its limit in all three bands. Bright
  clouds therefore look the same to DINOv3. The extra bands are not clipped.
- Labels are made by hand (`label_type` is "high" for every tile).

## HLS Burn Scars (`burn_scars`)

One file, 5.49 GB, checksum matches. Each sample holds `image` and `label`.

| | |
|---|---|
| Tiles train / valid / test | 524 / 160 / 120, as in the paper |
| Places | 398 / 127 / 92, after joining overlapping tiles |
| Overlap between splits | none (compared within one map projection) |
| Tile | 512 px at 30 m |
| Bands | B2, B3, B4, B8A, B11, B12 of HLS, which makes Landsat 8 and Sentinel-2 alike |
| Value scale | reflectance from 0 to 1, float32 |
| Labels | 0 not burned, 1 burn scar, −1 no label |
| Share of pixels in train | 88.8 / 10.8 / 0.5% |

- **Overlap inside the splits:** 192 / 58 / 42 tiles overlap another tile of their own split. They are not independent, so
  overlapping tiles count as one place in the intervals.
- Pixels that are 0 in every band (0.6%) are all labelled −1 already.
- The file gives 2016 as the date of every tile; it is a placeholder.
- Band order checked on the medians in train: 0.052, 0.076, 0.094, 0.211, 0.241, 0.180.
- Six bands, of which three (B8A, B11, B12) are extra bands of the finetuned model. Pixels are three times as large as
  in its training data.

## Fields of the World (`fotw`)

One file, 3.99 GB, checksum matches. Each sample holds two dates (`win_a`, `win_b`), an instance mask and
`semantic_3class_mask`. Only the first date is used.

| | |
|---|---|
| Tiles train / valid / test | 4,000 / 1,000 / 2,000, from 14 countries |
| Places | 1,992 / 716 / 1,103 |
| Tile | 256 px in degrees (EPSG:4326), stored with south at the top |
| Bands | red, green, blue, near infrared (B4, B3, B2, B8) |
| Value scale | reflectance × 10,000, uint16; **1,000 is added in 2022** |
| Labels | 0 background, 1 field, 2 field boundary, 3 unknown (ignored) |
| Share of pixels in train | 60.3 / 32.0 / 2.9 / 4.8% |

- **The 2022 offset is not removed in the file.** Every tile of Luxembourg and the Netherlands (706, all of 2022) has its
  darkest 1% of blue above 1,000; in the other countries that value has a median of 100 to 700. The reader takes the 1,000 off.
  The GEO-Bench-2 loader does not.
- **Unknown pixels:** 99% of India, 81% of Rwanda and 37% of Brazil. Only some fields are mapped there.
- **Splits are not independent.** Of the test tiles 293 touch a train tile, by at most 1% of their area, and most places
  of the test split also have tiles in train. That is GEO-Bench-2's split; it favours all three models alike.
- **Places:** the tile id without its last part. In India and Rwanda the id has no such part, so every tile is its own
  place.
- One extra band of the finetuned model (B8) is present.

## PASTIS-R (`pastis`)

Three files, 53.4 GB, checksums match. Each sample holds a Sentinel-2 series, two Sentinel-1 series and masks, as HDF5.

| | |
|---|---|
| Patches train / valid / test | 1,455 / 482 / 496, at least 2.4 km apart |
| Patch | 128 px at 10 m, so 8 × 8 tokens |
| Dates | 38 to 61 per patch, September 2018 to October 2019 |
| Bands | B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12 |
| Value scale | reflectance × 10,000, int16, L2A (Theia); −10,000 is missing |
| Labels | 0 background, 1 to 18 crops, 19 void (ignored) |
| Share of background / void in train | 40.0 / 9.4% |

- **One date per patch:** the one with the fewest cloudy (red above 2,000) or missing pixels in May to August 2019, the
  earliest if several are equal. The months were chosen before any score was seen: winter and summer crops are both on
  the field for part of them. Every patch has at least 16 dates to choose from. The picked dates have a median of 0% and a
  99th percentile of 5.9% unusable pixels.
- **Missing pixels must count as cloudy.** Otherwise 572 patches would get a date with missing pixels, since those are not
  bright.
- The mask is the first of three channels of `semantic`. Class names are those of the PASTIS documentation.
- B1 and B9 are missing; the other seven extra bands of the finetuned model are present.
