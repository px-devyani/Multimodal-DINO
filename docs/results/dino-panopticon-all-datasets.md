# DINOv3 and Panopticon on the remaining datasets

- **Plan:** [dino-panopticon-all-datasets.md](../plans/dino-panopticon-all-datasets.md)
- **What the files hold:** [remaining-datasets.md](../research/remaining-datasets.md)
- **Status:** m-forestnet and m-pv4ger done (Phase 2). TreeSatAI, CloudSEN12, Burn Scars, Fields of the World and PASTIS-R
  done on optical bands (parts of Phases 3, 5, 6 and 7). Radar and the band-average baseline (Phase 1b) are not done.

## Macro-F1 on every task so far
Valid / test, %. Macro-F1 is the mean F1 over the classes. Bold in the last two columns: the 95% interval excludes 0 on both
splits.

| Task | Kind | DINOv3 | Panopticon | Joined | Joined − DINOv3 | Joined − Panopticon |
|---|---|---|---|---|---|---|
| m-eurosat | classification | 96.8 / 97.2 | 98.2 / 98.1 | 97.4 / 97.4 | +0.6 / +0.2 | −0.8 / −0.7 |
| m-brick-kiln | classification | 97.5 / 97.1 | 97.1 / 96.5 | 97.9 / 97.0 | +0.3 / −0.1 | +0.8 / +0.4 |
| m-so2sat | classification | 54.5 / 56.7 | 61.8 / 62.3 | 61.4 / 63.7 | **+6.8 / +7.0** | −0.4 / +1.5 |
| m-bigearthnet | multi-label | 62.6 / 62.8 | 62.6 / 62.8 | 65.9 / 66.1 | **+3.3 / +3.3** | **+3.3 / +3.3** |
| benv2 | multi-label | 66.8 / 61.3 | 65.2 / 62.1 | 68.2 / 62.9 | **+1.4 / +1.5** | **+2.9 / +0.8** |
| m-forestnet | classification | 47.7 / 49.0 | 54.0 / 47.1 | 52.0 / 48.9 | +4.2 / −0.1 | −2.0 / +1.8 |
| m-pv4ger (RGB only) | classification | 84.5 / 91.2 | 88.7 / 93.7 | 88.7 / 93.8 | **+4.2 / +2.6** | 0.0 / +0.1 |
| TreeSatAI | multi-label | 24.3 / 24.5 | 31.3 / 29.5 | 31.6 / 30.2 | **+7.3 / +5.7** | +0.3 / +0.7 |
| m-SA-crop-type | segmentation | 49.4 / 46.3 | 47.7 / 43.7 | 52.3 / 49.3 | +2.9 / +3.0 ¹ | +4.6 / +5.6 ¹ |
| CloudSEN12 | segmentation | 78.1 / 77.3 | 78.9 / 77.9 | 81.2 / 79.9 | **+3.1 / +2.6** | **+2.3 / +2.0** |
| Burn Scars | segmentation | 83.4 / 84.7 | 87.8 / 87.9 | 87.0 / 87.6 | **+3.6 / +2.8** | −0.7 / −0.3 |
| Fields of the World | segmentation | 58.2 / 58.5 | 57.6 / 58.0 | 58.9 / 59.2 | **+0.7 / +0.7** | **+1.3 / +1.2** |
| PASTIS-R | segmentation | 21.5 / 22.6 | 25.5 / 25.4 | 28.3 / 27.6 | **+6.7 / +5.0** | **+2.7 / +2.3** |

¹ From rounded per-class IoU, without an interval.

- F1 can be compared within a row, not between rows: the tasks differ in classes and in how rare they are.
- The first five tasks pick the ridge strength on random tiles; they were not checked for the problem found on m-forestnet.

## TreeSatAI, CloudSEN12, Burn Scars, Fields of the World, PASTIS-R
Run on the server on 2026-12-26. DINOv3 gets RGB on the fixed reflectance scale. "Panopticon" gets all optical bands.

### Result
1. **Joining beats DINOv3 on all five.** It beats Panopticon too on CloudSEN12, Fields of the World and PASTIS-R. On Burn Scars
   and TreeSatAI, Panopticon alone does as well.
2. **What the gain comes from depends on the task.** On Burn Scars and TreeSatAI it is the extra bands. On CloudSEN12 it is the
   second model: Panopticon on RGB gives the same gain. PASTIS-R uses both, the bands more.
3. **DINOv3's edge advantage holds for fields, not everywhere.** It is large on Fields of the World and m-SA-crop-type, about
   1 point on PASTIS-R and CloudSEN12, and absent on Burn Scars.
4. **The joined tokens find edges best** on all of these except Burn Scars. Taking regions from DINOv3 and class names
   from Panopticon is never better than plain joining.

### mIoU and F1
| Features | CloudSEN12 | Burn Scars | Fields of the World | PASTIS-R |
|---|---|---|---|---|
| DINOv3 | 65.5 / 64.8 | 73.5 / 75.4 | 51.6 / 52.1 | 13.8 / 14.4 |
| Panopticon RGB | 67.4 / 65.6 | 72.6 / 71.9 | 49.7 / 50.3 | 13.2 / 13.3 |
| Panopticon non-RGB | 65.0 / 64.0 | 80.8 / 81.2 | 49.1 / 49.9 | 15.5 / 15.6 |
| Panopticon all | 66.8 / 65.8 | 79.4 / 79.6 | 50.7 / 51.1 | 16.6 / 16.6 |
| DINOv3 + Panopticon RGB | 69.5 / 67.9 | 73.9 / 74.6 | 52.3 / 52.5 | 15.0 / 15.2 |
| DINOv3 + Panopticon non-RGB | 69.1 / 68.0 | 80.3 / 80.4 | 52.3 / 52.8 | 18.3 / 18.0 |
| DINOv3 + Panopticon all | 69.6 / 68.2 | 78.3 / 79.2 | 52.5 / 52.9 | 18.4 / 18.1 |

*mIoU, valid / test, %.*

| Features | macro-F1 | micro-F1 | mAP |
|---|---|---|---|
| Every genus everywhere | 20.6 / 20.5 | | |
| DINOv3 | 24.3 / 24.5 | 41.6 / 49.0 | 22.0 / 25.3 |
| Panopticon RGB | 23.8 / 24.6 | 41.5 / 50.5 | 22.9 / 26.2 |
| Panopticon non-RGB | 27.9 / 27.9 | 50.5 / 56.1 | 29.9 / 32.7 |
| Panopticon all | 31.3 / 29.5 | 51.8 / 56.1 | 32.2 / 33.2 |
| DINOv3 + Panopticon RGB | 24.9 / 25.3 | 42.5 / 50.6 | 23.3 / 26.6 |
| DINOv3 + Panopticon non-RGB | 28.7 / 29.2 | 50.7 / 55.9 | 31.2 / 34.1 |
| DINOv3 + Panopticon all | 31.6 / 30.2 | 52.2 / 56.1 | 31.4 / 33.2 |

*TreeSatAI, valid / test, %.*

### Where the gain comes from
Points with the 95% interval over places. mIoU, for TreeSatAI macro-F1. Bold: the interval excludes 0.

| Task | | Total: joined − DINOv3 | Second model, same RGB | Extra bands in the fusion |
|---|---|---|---|---|
| CloudSEN12 | valid | **+4.1 [+2.6, +6.2]** | **+4.1 [+2.4, +6.1]** | +0.1 [−0.6, +0.7] |
| | test | **+3.4 [+2.4, +4.5]** | **+3.1 [+2.3, +4.1]** | +0.3 [−0.2, +0.8] |
| Burn Scars | valid | **+4.8 [+3.0, +6.7]** | +0.4 [−1.0, +1.7] | **+4.5 [+2.6, +6.6]** |
| | test | **+3.8 [+1.5, +6.2]** | −0.8 [−2.3, +0.7] | **+4.6 [+2.6, +6.8]** |
| Fields of the World | valid | **+0.9 [+0.6, +1.2]** | **+0.7 [+0.5, +0.9]** | **+0.2 [+0.0, +0.4]** |
| | test | **+0.8 [+0.6, +1.0]** | **+0.4 [+0.3, +0.6]** | **+0.4 [+0.3, +0.5]** |
| PASTIS-R | valid | **+4.6 [+3.9, +5.4]** | **+1.3 [+0.8, +1.7]** | **+3.4 [+2.7, +4.0]** |
| | test | **+3.7 [+3.1, +4.3]** | **+0.8 [+0.3, +1.2]** | **+2.9 [+2.4, +3.5]** |
| TreeSatAI | valid | **+7.3 [+5.5, +9.0]** | +0.5 [−0.5, +1.6] | **+6.8 [+5.3, +8.3]** |
| | test | **+5.7 [+4.9, +6.5]** | **+0.8 [+0.2, +1.3]** | **+4.9 [+4.1, +5.8]** |

### Edges
A linear probe on the tokens predicts, for every 4 × 4 px, whether an edge between two classes runs through it. Average
precision, valid / test, %. The last column is the interval of Panopticon − DINOv3.

| Task | DINOv3 | Panopticon | Panopticon RGB | Joined | Panopticon − DINOv3 |
|---|---|---|---|---|---|
| m-SA-crop-type | 27.4 / 27.9 | 22.9 / 23.2 | | 29.1 / 30.2 | see the [research note](../research/sa-crop-what-dino-misses.md) |
| Fields of the World | 58.0 / 58.4 | 53.2 / 53.6 | 52.2 / 52.8 | 61.9 / 62.3 | **[−5.5, −4.0] / [−5.4, −4.1]** |
| PASTIS-R | 60.7 / 59.5 | 59.9 / 58.6 | 59.8 / 58.5 | 63.3 / 62.4 | **[−1.4, −0.2] / [−1.4, −0.3]** |
| CloudSEN12 | 34.9 / 35.6 | 34.0 / 34.1 | 33.7 / 34.1 | 38.4 / 39.0 | [−1.9, −0.0] / **[−2.0, −1.1]** |
| Burn Scars ² | 13.1 / 12.7 | 13.4 / 14.6 | 5.7 / 6.4 | 9.9 / 10.1 | [−0.8, +1.6] / [+0.3, +3.3] |

² Not reliable: under 2% of the cells hold an edge, and for DINOv3 the best learning rate was the largest one tried.

Edges of the predicted class maps, F1 within 4 px, valid / test:

| Task | DINOv3 | Panopticon | Joined |
|---|---|---|---|
| Fields of the World | 38.7 / 37.1 | 35.5 / 33.2 | 39.4 / 37.8 |
| PASTIS-R | 55.6 / 56.4 | 54.3 / 54.3 | 57.3 / 57.8 |
| CloudSEN12 | 50.9 / 51.1 | 49.4 / 50.1 | 53.0 / 54.0 |
| Burn Scars | 23.7 / 22.5 | 29.2 / 29.1 | 26.5 / 26.8 |

DINOv3 − Panopticon excludes 0 on both splits in every row, on Burn Scars in favour of Panopticon.

### Regions of one model, names of the other
Macro-F1, valid / test. Each region of the first model's map gets the class the second model predicts most often in it.

| | CloudSEN12 | Burn Scars | Fields of the World | PASTIS-R |
|---|---|---|---|---|
| Joined | 81.2 / 79.9 | 87.0 / 87.6 | 58.9 / 59.2 | 28.3 / 27.6 |
| DINOv3 regions, Panopticon names | 78.7 / 76.9 | 87.0 / 87.6 | 58.0 / 58.4 | 21.9 / 22.5 |
| Panopticon regions, DINOv3 names | 77.0 / 77.0 | 88.2 / 89.6 | 57.9 / 58.0 | 21.2 / 21.7 |
| True regions, DINOv3 names | 86.5 / 85.7 | 96.1 / 97.0 | 61.3 / 61.2 | 25.8 / 26.9 |
| True regions, Panopticon names | 87.5 / 86.0 | 96.6 / 97.5 | 61.0 / 60.9 | 30.0 / 29.4 |
| True regions, joined names | 89.6 / 88.1 | 98.5 / 98.0 | 61.8 / 61.8 | 34.3 / 33.0 |

- Panopticon names regions clearly better than DINOv3 only on PASTIS-R (+4.2 / +2.5 points).
- The last row is a ceiling, since true outlines are not available in use. Better outlines could add up to about 5 to 11
  points to the joined model, on Fields of the World 3.

### Classes that gain
Joined − DINOv3 in F1, clear on both splits:
- **PASTIS-R:** soybeans (+21.6 / +20.7), beet (+18.6 / +17.6), corn (+12.3 / +11.7), winter rapeseed (+11.3 / +10.1), sunflower
  (+13.6 / +5.4), winter triticale, soft winter wheat, meadow, winter barley. Not vineyards, orchards, durum wheat, vegetables.
- **CloudSEN12:** all four; most on thin cloud (+5.1 / +3.2) and cloud shadow (+2.8 / +3.5).
- **Burn Scars:** burn scar, 71.2 → 77.5 / 72.9 → 78.0.
- **TreeSatAI:** *Acer*, *Fagus*, *Larix*, *Picea*, *Pinus*, *Pseudotsuga*, *Quercus* and cleared ground.

### Limits
- **TreeSatAI hardly shows what DINOv3 can do.** Both models got the Sentinel-2 image, which has 6 × 6 real pixels. The aerial
  image planned for DINOv3 was not used. Four genera have too few test tiles for any score above 0 or close to it.
- **Fields of the World:** the class "field boundary" is thinner than a patch and hardly predicted (F1 about 1%), which pulls
  down every mean. Its only extra band is near infrared.
- **CloudSEN12:** tiles have an unlabelled black margin of a few pixels. Only edges between two classes are shown for that reason.
- **PASTIS-R:** one date per tile, while crops are usually told apart by their growth over the season.
- One seed set (0, 1, 2) and a linear head. Test was only scored, never used for a choice.
- F1, edges and swaps come from analysis scripts outside the repository's code. They and the raw outputs are in
  `results/all-datasets/`, which git ignores.

## Phase 2: m-forestnet and m-pv4ger

### Result
1. **m-pv4ger: the gain is Panopticon's, not the fusion's.** Joining beats DINOv3 by +1.9 / +1.3 points (valid / test), but
   Panopticon on the same RGB alone is just as good as the two joined.
2. **m-forestnet: no clear gain from joining,** +2.0 / +0.4 points, both intervals include 0.
3. **m-forestnet: no clear use of the infrared bands** in the fusion, +0.3 / −0.5. For Panopticon alone they give +1.9 / +1.9,
   also not distinguishable from 0. With 437 and 565 places, effects below about 2 to 3 points cannot be seen here.

### Scores
Ridge probe, valid / test, %. DINOv3 gets RGB scaled to the 2–98% range of the train split. Panopticon on the infrared
bands only is "non-RGB".

| Features | m-forestnet accuracy | macro-F1 | m-pv4ger accuracy | macro-F1 |
|---|---|---|---|---|
| Largest class | 22.1 / 22.1 | | 84.7 / 84.7 | |
| DINOv3 | 57.3 / 58.4 | 47.7 / 49.0 | 92.8 / 95.7 | 84.5 / 91.2 |
| Panopticon RGB | 57.2 / 55.4 | 48.6 / 45.0 | 94.8 / 97.0 | 88.7 / 93.7 |
| Panopticon non-RGB | 57.3 / 53.2 | 49.3 / 43.1 | – | – |
| Panopticon all | 59.2 / 57.3 | 54.0 / 47.1 | – | – |
| DINOv3 + Panopticon RGB | 59.0 / 59.3 | 50.6 / 48.8 | 94.7 / 97.0 | 88.7 / 93.8 |
| DINOv3 + Panopticon non-RGB | 59.6 / 59.5 | 53.3 / 48.4 | – | – |
| DINOv3 + Panopticon all | 59.4 / 58.8 | 52.0 / 48.9 | – | – |

### Comparisons
Points of accuracy with the 95% interval over 2,000 redraws of the **places**. Bold: the interval excludes 0.

| Comparison | m-forestnet valid | test | m-pv4ger valid | test |
|---|---|---|---|---|
| Second model, same RGB: (DINOv3 + RGB) − DINOv3 | +1.7 [−0.4, +4.1] | +0.9 [−1.1, +2.9] | **+1.9 [+0.8, +3.0]** | **+1.3 [+0.6, +2.1]** |
| Panopticon RGB − DINOv3 | −0.1 [−2.7, +2.8] | **−3.0 [−5.8, −0.3]** | **+2.0 [+0.8, +3.2]** | **+1.3 [+0.3, +2.3]** |
| (DINOv3 + RGB) − Panopticon RGB | +1.8 [−0.5, +4.1] | **+3.9 [+1.7, +6.3]** | −0.1 [−0.9, +0.7] | +0.0 [−0.8, +0.7] |
| Extra bands, Panopticon alone: all − RGB | +1.9 [−1.0, +4.7] | +1.9 [−0.4, +4.2] | | |
| Extra bands in the fusion: (DINOv3 + all) − (DINOv3 + RGB) | +0.3 [−2.0, +2.8] | −0.5 [−2.4, +1.6] | | |
| RGB for Panopticon: (DINOv3 + all) − (DINOv3 + non-RGB) | −0.2 [−2.4, +2.1] | −0.7 [−2.8, +1.3] | | |
| **Total: (DINOv3 + all) − DINOv3** | +2.0 [−0.5, +4.8] | +0.4 [−1.9, +2.8] | | |

### Classes
- **m-pv4ger:** the F1 of "solar panel" goes from 73.1 to 80.4 on valid (+7.3 [+2.9, +11.9]) and from 84.9 to 89.4 on test
  (+4.5 [+1.8, +7.6]).
- **m-forestnet:** no class gains clearly on both splits. Mining comes closest: +12.1 [+2.0, +25.5] on valid and
  +9.2 [−8.1, +27.2] on test, from 19 and 17 places.
- On m-forestnet both models are wrong on the same 35% of the tiles. Only 6 to 8% are right for just one of them, so there
  is little for a fusion to pick up.

### Method notes
- **m-forestnet needs its places kept together.** A train place has 4 tiles, often the same image. If the ridge strength is
  picked on random held-out tiles, as `diagnose_features.py` does, it comes out about 100 times too small and test accuracy
  drops: 58.4 → 50.4 for DINOv3, 58.8 → 47.3 for DINOv3 + Panopticon all. The numbers above pick it on held-out **places**. They come from an
  analysis script that is not in the repository.
- Stored DINOv3 features were recomputed for 96 test tiles of each task: identical.
- One probe, ridge. m-pv4ger's camera is unknown, so its wavelengths are Sentinel-2's, as in Panopticon's own evaluation.
