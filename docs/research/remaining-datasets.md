# What the files of the remaining datasets hold

- **For:** [dino-panopticon-all-datasets.md](../plans/dino-panopticon-all-datasets.md)
- **Checked on the files.** Pixel values and channel order on 150 random tiles per split, everything else on all tiles.

## m-forestnet (2026-12-26)

| | |
|---|---|
| Kind | classification, 12 drivers of forest loss in Indonesia |
| Sensor | Landsat 8, 332 px at 15 m, 8-bit. The infrared bands are 30 m, stored at 15 m |
| Channels as stored | red, green, blue, near infrared, SWIR 1, SWIR 2; names are right, no channel is a copy of another |
| Wavelengths (nm) | 654.29, 560.99, 482.63, 864.61, 1608.75, 2203.50 (geobreeze `sensors/landsat8.yaml`, which its m-forestnet file uses) |
| Tiles, train / valid / test | 6,464 / 989 / 993 |
| **Places**, train / valid / test | **1,616 / 437 / 565** |
| Overlap between splits | none: no shared place, nearest train place at least 5.0 km away, no tile area in common |
| Class of a place | always one class |

- **Tiles are not independent.** A train place has 4 dates, a valid or test place 1 to 4, and 1,495 groups of tiles are pixel-identical (all inside one
  split). Intervals and any holdout must therefore keep a place together.
- The largest class has 22% of the valid and test tiles. Fish pond has 14 tiles on each, mining 29.
- 0 is a dark pixel, not missing data: 0.16% of blue, almost never in the other bands.

## m-pv4ger (2026-12-26)

| | |
|---|---|
| Kind | classification, solar panel or not |
| Sensor | aerial RGB, 0.1 m, 320 px, 8-bit; the camera is not known |
| Wavelengths (nm) | Sentinel-2's red, green, blue (664.63, 559.60, 493.00), as geobreeze's m-pv4ger file does |
| Tiles, train / valid / test | 11,814 / 999 / 999, each its own place |
| Overlap between splits | 0.2% of valid and 0.1% of test tiles touch a train tile, none by more than half; no identical tiles |

- 84.7% of the valid and test tiles show no panel, so accuracy starts at 84.7.
- Sample names hold the two coordinates in both orders.
