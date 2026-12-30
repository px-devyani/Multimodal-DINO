# SAM 3's image encoder on crop segmentation: m-SA-crop-type and PASTIS

- **Date:** 2026-12-30
- **Plan:** [sam3-semantic-segmentation.md](../plans/sam3-semantic-segmentation.md)
- **Question:** are the features of SAM 3's frozen image encoder better than DINOv3's for predicting the crop of every pixel?
- **Status:** complete. Both tasks, at two token grids.

## Result

**No. SAM 3 is behind DINOv3 in three of four comparisons, and level in the fourth.**

- **m-SA-crop-type:** SAM 3 is 3.6 / 3.2 points behind (valid / test) on the 16 x 16 grid and 6.0 / 6.0 behind on 32 x 32.
- **PASTIS:** no clear difference on the coarse 8 x 8 grid; SAM 3 is 3.5 / 3.5 points behind on 16 x 16.
- **SAM 3 is not better near boundaries either.** There it is never ahead of DINOv3 on the same grid. Where it is clearly behind, the gap is smaller there than inside the fields.
- **The finer grid helps DINOv3 on both tasks** (+2.1 / +2.6 on crops, +4.6 / +4.2 on PASTIS). It helps SAM 3 on PASTIS only (+1.3 / +1.3).
- **DINOv3 on the finer grid scores about as high as DINOv3 + Panopticon did on the coarse one:** 37.2 / 34.5 against 37.4 / 34.5 on crops, and
  18.4 / 18.6 against 18.4 / 18.1 on PASTIS ([dino-panopticon-all-datasets.md](dino-panopticon-all-datasets.md)). This compares two separate runs, without an interval.

## Setup

| | DINOv3 | SAM 3 |
|---|---|---|
| Weights | `dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth` | `facebook/sam3`, image encoder only |
| Input, coarse / fine grid | m-SA-crop-type 256 / 512 px, PASTIS 128 / 256 px | 1008 px for both |
| How the grid is made finer | the tile is enlarged to twice the size | its 72 x 72 tokens are averaged less |
| Numbers per token | 1024 | 1024 |

- Both encoders are frozen and see the same RGB bands on the fixed reflectance scale. One linear head per task and model is trained on the z-scored tokens.
- The head's settings are picked on 20% of the train places; then 3 seeds, 20 epochs.
- Intervals: 95%, paired bootstrap over places. Bold: the interval excludes 0. "Boundary" is within 3 pixels of a boundary between classes.
- This is SAM 3, not SAM 3.1. Whether 3.1 changed the image encoder is not documented.

## m-SA-crop-type

mIoU (%), valid / test, mean of 3 seeds. 250 valid and 264 test places.

| Tokens | all pixels | boundary | interior |
|---|---|---|---|
| DINOv3, 16 x 16 | 35.2 / 31.9 | 29.4 / 26.0 | 38.0 / 34.7 |
| SAM 3, 16 x 16 | 31.6 / 28.8 | 27.3 / 24.7 | 33.7 / 30.7 |
| DINOv3, 32 x 32 | 37.2 / 34.5 | 31.5 / 28.2 | 40.0 / 37.5 |
| SAM 3, 32 x 32 | 31.3 / 28.5 | 27.1 / 24.6 | 33.3 / 30.3 |

Differences (points):

| Difference | Split | all pixels | boundary | interior |
|---|---|---|---|---|
| SAM 3 - DINOv3, 16 x 16 | valid | **-3.6 [-5.1, -2.2]** | **-2.1 [-3.3, -1.1]** | **-4.2 [-6.1, -2.6]** |
| SAM 3 - DINOv3, 16 x 16 | test | **-3.2 [-4.6, -1.9]** | **-1.4 [-2.5, -0.3]** | **-4.0 [-5.7, -2.4]** |
| SAM 3 - DINOv3, 32 x 32 | valid | **-6.0 [-7.4, -4.6]** | **-4.4 [-5.6, -3.2]** | **-6.7 [-8.4, -5.1]** |
| SAM 3 - DINOv3, 32 x 32 | test | **-6.0 [-7.5, -4.7]** | **-3.6 [-4.8, -2.7]** | **-7.1 [-8.9, -5.5]** |
| DINOv3, 32 x 32 - 16 x 16 | valid | **+2.1 [+1.1, +3.0]** | **+2.1 [+1.3, +3.0]** | **+2.0 [+1.0, +3.1]** |
| DINOv3, 32 x 32 - 16 x 16 | test | **+2.6 [+1.7, +3.5]** | **+2.2 [+1.6, +2.8]** | **+2.8 [+1.7, +3.9]** |
| SAM 3, 32 x 32 - 16 x 16 | valid | -0.3 [-0.7, +0.0] | -0.2 [-0.5, +0.2] | -0.4 [-0.9, +0.0] |
| SAM 3, 32 x 32 - 16 x 16 | test | -0.3 [-0.6, +0.0] | -0.1 [-0.4, +0.2] | **-0.4 [-0.7, -0.0]** |

IoU per class (%), valid / test:

| Class | DINOv3, 16 x 16 | SAM 3, 16 x 16 | DINOv3, 32 x 32 | SAM 3, 32 x 32 |
|---|---|---|---|---|
| Lucerne/medics | 30.9 / 28.1 | 22.8 / 21.5 | 31.2 / 30.4 | 22.4 / 21.5 |
| Planted pastures | 38.6 / 32.6 | 31.1 / 27.4 | 39.4 / 33.3 | 29.5 / 26.8 |
| Fallow | 24.2 / 28.1 | 24.8 / 24.4 | 27.9 / 29.8 | 24.0 / 22.4 |
| Wine grapes | 70.6 / 62.6 | 71.6 / 61.8 | 73.8 / 69.6 | 73.0 / 63.9 |
| Weeds | 26.6 / 21.5 | 25.5 / 19.0 | 27.8 / 22.1 | 24.7 / 17.9 |
| Small grain grazing | 17.4 / 16.8 | 13.6 / 15.0 | 17.9 / 18.3 | 13.9 / 14.5 |
| Wheat | 49.5 / 50.4 | 43.9 / 45.4 | 51.4 / 53.5 | 42.6 / 44.4 |
| Canola | 8.0 / 8.8 | 3.6 / 7.7 | 10.1 / 11.4 | 6.6 / 9.9 |
| Rooibos | 50.7 / 38.5 | 47.4 / 36.8 | 55.5 / 42.2 | 44.7 / 35.3 |

## PASTIS

mIoU (%), valid / test, mean of 3 seeds. 482 valid and 496 test places.

| Tokens | all pixels | boundary | interior |
|---|---|---|---|
| DINOv3, 8 x 8 | 13.8 / 14.4 | 11.0 / 11.3 | 18.0 / 19.0 |
| SAM 3, 8 x 8 | 13.6 / 13.8 | 10.7 / 10.7 | 18.4 / 18.3 |
| DINOv3, 16 x 16 | 18.4 / 18.6 | 14.8 / 14.7 | 24.5 / 24.7 |
| SAM 3, 16 x 16 | 14.9 / 15.1 | 12.2 / 12.2 | 19.1 / 19.3 |

Differences (points):

| Difference | Split | all pixels | boundary | interior |
|---|---|---|---|---|
| SAM 3 - DINOv3, 8 x 8 | valid | -0.1 [-0.7, +0.4] | -0.3 [-0.8, +0.2] | +0.4 [-0.6, +1.2] |
| SAM 3 - DINOv3, 8 x 8 | test | -0.6 [-1.3, +0.1] | **-0.5 [-1.0, -0.0]** | -0.7 [-1.7, +0.4] |
| SAM 3 - DINOv3, 16 x 16 | valid | **-3.5 [-4.2, -2.8]** | **-2.5 [-3.0, -2.0]** | **-5.4 [-6.6, -4.1]** |
| SAM 3 - DINOv3, 16 x 16 | test | **-3.5 [-4.2, -2.8]** | **-2.5 [-3.0, -1.9]** | **-5.4 [-6.5, -4.2]** |
| DINOv3, 16 x 16 - 8 x 8 | valid | **+4.6 [+3.8, +5.4]** | **+3.7 [+3.1, +4.3]** | **+6.5 [+5.1, +7.8]** |
| DINOv3, 16 x 16 - 8 x 8 | test | **+4.2 [+3.6, +4.9]** | **+3.4 [+2.9, +4.0]** | **+5.6 [+4.6, +6.8]** |
| SAM 3, 16 x 16 - 8 x 8 | valid | **+1.3 [+1.0, +1.5]** | **+1.5 [+1.3, +1.7]** | **+0.7 [+0.3, +1.2]** |
| SAM 3, 16 x 16 - 8 x 8 | test | **+1.3 [+1.0, +1.5]** | **+1.5 [+1.3, +1.7]** | **+0.9 [+0.5, +1.4]** |

IoU per class (%), valid / test:

| Class | DINOv3, 8 x 8 | SAM 3, 8 x 8 | DINOv3, 16 x 16 | SAM 3, 16 x 16 |
|---|---|---|---|---|
| Background | 57.0 / 56.3 | 58.0 / 57.4 | 62.1 / 62.3 | 60.4 / 60.2 |
| Meadow | 37.4 / 36.3 | 38.1 / 36.3 | 42.8 / 42.0 | 40.0 / 38.5 |
| Soft winter wheat | 29.6 / 30.9 | 29.6 / 30.0 | 40.0 / 40.9 | 32.7 / 33.1 |
| Corn | 29.5 / 26.4 | 29.7 / 27.3 | 39.7 / 36.6 | 32.3 / 29.3 |
| Winter barley | 9.7 / 11.1 | 12.1 / 11.6 | 18.2 / 18.8 | 14.2 / 14.0 |
| Winter rapeseed | 17.8 / 20.6 | 17.0 / 22.8 | 23.9 / 27.2 | 18.7 / 24.8 |
| Spring barley | 1.8 / 3.4 | 0.8 / 0.2 | 4.3 / 2.6 | 1.2 / 0.3 |
| Sunflower | 6.9 / 7.8 | 5.4 / 7.0 | 10.6 / 10.2 | 5.7 / 8.3 |
| Grapevine | 21.2 / 24.7 | 20.2 / 20.9 | 25.3 / 27.2 | 22.8 / 23.7 |
| Beet | 14.5 / 19.5 | 12.3 / 21.3 | 27.4 / 34.1 | 16.3 / 24.5 |
| Winter triticale | 0.8 / 0.1 | 0.6 / 0.3 | 4.2 / 3.0 | 1.4 / 0.7 |
| Winter durum wheat | 10.4 / 14.3 | 9.0 / 11.1 | 14.0 / 16.0 | 9.8 / 10.4 |
| Fruits, vegetables, flowers | 12.7 / 7.3 | 14.7 / 7.7 | 12.5 / 7.9 | 15.2 / 9.2 |
| Potatoes | 0.0 / 0.0 | 1.3 / 0.7 | 0.6 / 3.0 | 0.8 / 1.2 |
| Leguminous fodder | 0.9 / 2.2 | 0.8 / 0.9 | 4.0 / 3.2 | 1.6 / 1.2 |
| Soybeans | 2.6 / 5.6 | 1.6 / 2.4 | 7.5 / 11.7 | 2.5 / 2.3 |
| Orchard | 8.5 / 7.6 | 7.4 / 4.4 | 11.7 / 7.6 | 6.8 / 5.1 |
| Mixed cereal | 0.0 / 0.0 | 0.2 / 0.0 | 0.5 / 0.0 | 0.0 / 0.0 |
| Sorghum | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |

## Checks

- **DINOv3 reproduces its earlier scores** on the coarse grids: 35.2 / 31.9 (earlier 35.1 / 31.9) on crops and 13.8 / 14.4 (the same) on PASTIS.
- **SAM 3's tokens are in the right order:** blanking one quarter of a tile changes the tokens there most.
- **The head's settings do not explain the gap on crops.** For each model, the settings tried differ by at most 0.6 points on the held-out train places.
  On PASTIS they differ by 1.1 to 1.6 points, still less than the 3.5-point gap on the finer grid.
  Most heads chose the highest learning rate tried (0.01), so a higher one might add a little.

## Limits

- **The two finer grids are not made in the same way.** DINOv3 computes new tokens from an enlarged tile. SAM 3's input stays the same.
- **Why SAM 3 is behind was not tested.** The models differ in training images (satellite against ordinary photos), in training task and in input size.
- **A linear head on the last layer only.** Finetuning, a larger decoder, other layers or SAM 3's own masks could change the picture.
- RGB only, and one date per PASTIS patch. All PASTIS scores are low.
- License: the SAM License restricts some uses, among them military use. Check it before using the model in a product.

## Reproduce

SAM 3's weights are gated: accept Meta's terms at https://huggingface.co/facebook/sam3 first.

```bash
W=weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
D=dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff-fixedrgb
for T in m-SA-crop-type pastis; do for S in 1 2; do
  python benchmarking/scripts/diagnose_segmentation.py --task $T --features sam3 --scale $S --batch-size 16
  python benchmarking/scripts/diagnose_segmentation.py --task $T --features dino --scale $S --weights $W
done; done
python benchmarking/scripts/compare_segmentation.py --task m-SA-crop-type --results results/sam3 \
    --features $D-size256 sam3-fixedrgb-size1008-grid16 $D-size512 sam3-fixedrgb-size1008-grid32
python benchmarking/scripts/compare_segmentation.py --task pastis --results results/sam3 \
    --features $D-size128 sam3-fixedrgb-size1008-grid8 $D-size256 sam3-fixedrgb-size1008-grid16
```

Scores: `results/sam3/<task>.{json,md}`. Logs: `results/logs/sam3/`, on the server. Neither is in git, nor are the tokens.
