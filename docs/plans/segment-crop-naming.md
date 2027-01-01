# Plan: name the crop of SAM 3 segments from the 12 Sentinel-2 bands, three ways
- **Date:** 2026-12-31
- **Research:** literature search in chat on 2026-12-31 (sources at the end); [sa-crop-what-dino-misses.md](../research/sa-crop-what-dino-misses.md)
- **Status:** In progress (Phases 1 to 3 done; Phase 4: whole-image scores done, results document open)

## Goal
A table for `m-SA-crop-type` that says which of three small models names a segment best, from the 12 bands inside it:
- **A, band statistics:** the mean and spread (standard deviation) of each band over the segment (24 numbers) -> small neural network -> crop.
- **B, masked CNN:** a crop of the image with everything outside the segment set to 0, and the segment's mask as a 13th channel -> small CNN -> linear layer -> crop.
- **C, pixel transformer:** 256 random pixels of the segment, each a token of 12 numbers, plus a CLS token -> 1 or 2 transformer layers -> crop.

## Out of scope
- DINOv3 or ResNet-50 features as extra input. Next step if one of the three works; its own plan.
- Better outlines, several dates per field, other datasets.
- Naming ground that has no label: it cannot be scored.

## How "labels from SAM 3" is read here
SAM 3 gives **outlines without names**. The crop used for training and scoring comes from the dataset's labels: a segment gets the most common
labelled crop inside it. SAM 3's names from text prompts are not used, because they were almost never right (chat, 2026-12-31).

## Feasibility: yes for all three, C only with a limit on pixels
Measured on the Mac (M5, 16 GB) on 2026-12-31 with scratch scripts. Segments: 40 random test tiles, 16 x 16 points. Speed: made-up data of the right size.

**Data**
| | |
|---|---|
| SAM 3 segments per tile | 54 |
| Usable per tile (at least 64 px, at least half labelled) | 27 |
| Of those, at least 80% one crop | 96% |
| Labelled ground that lies in a segment of 64 px or more | 84% |
| Pixels per usable segment: 10% / median / 90% / 99% | 136 / 530 / 2,723 / 7,033 |
| Longest side: median / 75% / 90% / 99% | 44 / 68 / 97 / 165 px |
| Rarest crops among 1,029 usable segments | Weeds 49, Rooibos 46, Canola 65 |

1,000 train tiles give about 26,000 segments, all 3,000 about 77,000. No place is shared between splits in a sample of the tiles.

**Time.** Training = 3 learning rates + 3 seeds = 6 runs of 30 epochs. The training times are calculated from the measured speed, without reading data.
| Step | Speed | 1,000 train tiles | 3,000 train tiles |
|---|---|---|---|
| SAM 3 outlines, incl. 300 valid + 300 test tiles | about 5.5 s per tile | **2.4 h** | 5.5 h |
| A, mean and spread | 409,000 segments/s | under 1 min | under 1 min |
| B, masked CNN, 64 x 64 px | 3,300 segments/s | 25 min | 1.2 h |
| C, transformer, at most 256 px | 1,300 segments/s | 1 h | 3 h |
| C, at most 1,024 px | 126 segments/s | 10 h | 31 h |
| C, at most 4,096 px | 7 segments/s | 8 days | not feasible |

- SAM 3 is the slow part, but runs once; its segments are stored and all three models use the same ones.
- **The experiments run on the GPU server** (user, 2026-12-31). If it is the A100 used before, it should be clearly faster for SAM 3 and C. Not measured; the times above are the Mac's.
- **Memory is tight.** During these checks the Mac had 42 GB of swap in use, and SAM 3 became much slower than 5.5 s per tile. Close other apps first.

## Problems of each option
| | Strength | Problems | What the plan does |
|---|---|---|---|
| **A** | Fast, hard to overfit, easy to explain | The mean alone hides the variation in a field. Border and weed pixels shift it. Knows no size, shape or texture | Mean **and spread** (24 numbers). The mean alone (12) is run too, as a reference: it takes under a minute and shows if the spread matters |
| **B** | Sees texture, rows, shape | **0 is not "nothing":** after scaling, 0 is the average field, so a normal field looks like outside. Small segments are mostly zeros. Large ones must be shrunk. Can learn SAM 3's outline shapes. Overfits most easily | The mask as a 13th channel; averages only inside the segment; flips and turns in training |
| **C** | Uses all the pixels' values, any segment size | **Cost grows with the square of the pixels.** Without positions it sees no texture or shape, only the mix of pixel values. Needs more data than A | At most 256 random pixels, new ones each epoch; no positions at first; 1 and 2 layers compared |

**For all three**
- **One date per tile.** Many crops look alike on one date, which may limit all three to similar scores.
- **Naming was already hard.** With perfect outlines, DINOv3 plus ResNet-50 features named 52% of the test fields right (scratch run, 2026-12-30). Those models saw far
  more context, so A, B and C may well land below that.
- **SAM 3 is not perfect.** 16% of the labelled ground is in no usable segment and gets no name, whichever option wins.
- **Rare crops:** the overall share right hides them, so the average over crops (macro F1) is the main number.

## Approach
**Segments.** Settings as tried in chat: 16 x 16 points, predicted IoU 0.5, stability 0.7. Smaller masks go on top; each connected area of at least 64 px is a segment.

**Which segments count.** Training: at least half labelled and at least 80% one crop. Scoring: every segment that is at least half labelled, so hard ones are not hidden.

**Same conditions.** All models get the same segments, the same scaling (mean and spread per band over train pixels), the same loss and optimiser. Learning rate and
number of epochs are picked per model on 20% of the train places, never on valid or test. About 1,500 to 100,000 weights; the sizes differ and are reported.

**Scores**, valid and test, 3 seeds:
- macro F1 over the 9 crops (main number), and the share of segments named right;
- mIoU over labelled pixels, unnamed ground counted as wrong, to compare with the maps in earlier results;
- differences between models with a 95% interval over places;
- the same by segment size, to see where B or C helps;
- next to them: always guessing the most common crop.

**How to read it.** B better than A: texture or shape helps. A better than the mean alone: the variation in a field helps. C no better than A: a transformer is not needed for it.
All alike: the 12 bands of one date are the limit, and the next step is more dates or DINOv3 features, not a bigger model.

## Files to change
| File | Change | Why |
|---|---|---|
| `benchmarking/sam3.py` | Masks from a grid of points; masks to one segment number per pixel | Outlines |
| `benchmarking/scripts/predict_sam3_segments.py` (new) | Runs it on chosen tiles, stores segments, resumes after a stop | Command line |
| `benchmarking/segment_data.py` (new) | Crop of a segment, band means and spread, masked crops, pixel sets | Input of A, B, C |
| `benchmarking/segment_models.py` (new) | The three models, one training loop, predictions | Models |
| `benchmarking/scripts/name_segments.py` (new) | Trains, picks settings, scores, writes the table and maps | Command line |
| `benchmarking/tests/`: `test_sam3.py`; `test_segment_data.py`, `test_segment_models.py`, `test_name_segments.py` (new) | Tests | TDD |
| `docs/results/segment-crop-naming.md` (new), `README.md` | Results; usage lines | Output |

`predict_sam3_segments.py` is also in the draft [sam3-segment-comparison.md](sam3-segment-comparison.md) (its Phase 2). It would be built here and used there.

## Phases
After each phase the full suite, as three parts at once, then I stop for review:

```bash
.venv/bin/pytest -q misc/tests & .venv/bin/pytest -q benchmarking/tests & .venv/bin/pytest -q finetuning/tests & wait
```

### Phase 1: SAM 3 outlines
- [x] Tests first, with a stand-in for SAM 3: smaller masks end on top; separate parts become separate segments; areas under 64 px and a tile without masks give
  0; the image is RGB in the right order; a stopped run continues and gives the same file; the drawn tiles are the same for the same seed.
- [x] Changes: `sam3.py`, `predict_sam3_segments.py`.
- [x] Verify: full suite; 5 real tiles with time per tile, on the server, reported before the long run; then all 5,000 tiles there.

### Phase 2: Segments to inputs
- [x] Tests first: the crop is the most common label; unlabelled pixels do not vote; the two rules for training and scoring; means and spread match a hand-made
  example; in a masked crop the outside is 0 and the mask channel marks it; a large segment is shrunk whole; pixel sets only hold pixels of the segment and
  mark the padding; scaling uses train tiles only.
- [x] Changes: `segment_data.py`.
- [x] Verify: full suite; number of segments and crops per split; six crops drawn for you to check.

### Phase 3: Models A, B and C
- [x] Tests first: output has 9 scores; values outside the segment do not change B's or C's answer; the order of the pixels does not change C's answer; each model learns
  a few made-up segments by heart; same seed, same result.
- [x] Changes: `segment_models.py`.
- [x] Verify: full suite; one epoch of each on real data, time reported.

### Phase 4: Comparison
- [x] Tests first: settings never come from valid or test; perfect names score 100; unnamed ground counts as wrong in mIoU; equal models differ by 0; a tiny run
  writes table and maps.
- [x] Changes: `name_segments.py`.
- [ ] Run on the server: A, the mean alone, B, C with 1 and 2 layers. Results document, README lines, maps of tiles 185, 419, 743 and 603.
- [ ] Verify: full suite; tables match the stored JSON.

## Risks
- **The segments of the train tiles differ from those of new tiles?** No: SAM 3 is not trained here, so they are equally good everywhere.
- **3,000 train tiles may still be too few for B and C.** They are also trained on half of the tiles; if the score still rises, that is reported next to the ranking.
- **Server:** code is written, committed and pushed on the Mac only; the server pulls and runs. Each commit and push needs the user's OK. SAM 3's weights and the dataset
  were used there on 2026-12-30; Phase 1 checks that they are still there.
- **SAM 3's settings were tried on 4 test tiles** in chat (185, 419, 743, 603), and came from an earlier trial on valid tiles. They stay fixed.
- **Disk:** about 7.6 GB of masked crops for the 3,000 train tiles. Free space on the server is checked first.

## Decisions (user, 2026-12-31)
1. A uses mean and spread.
2. B gets the segment mask as a 13th channel.
3. C uses 256 random pixels per segment for now.
4. The experiments run on the GPU server, which the user starts. All 5,000 tiles, as planned for the server.
5. Not objected to, so the recommendation applies: the crop names come from the dataset's labels.

## Sources
- Means per segment: [OD2RNN](https://arxiv.org/abs/1812.05530), [HOb2sRNN](https://arxiv.org/abs/1911.08815). Mean and spread, and learning from sets of
  pixels: [Pixel-Set Encoder](https://arxiv.org/abs/1911.07757). Attention over parts of a segment: [TASSEL](https://arxiv.org/abs/2004.14672).
- No paper was found that tests exactly B or C on one-date crops.

## Progress log
- **Phase 1, code (2026-12-31): done, committed as `3bf3131`.** Full suite on the Mac: 518 passed, 7 skipped.
  - Five random test tiles with the real SAM 3 on the Mac: 59 segments per tile, 76% of the ground, none under 64 px, 4.6 s per tile. Classes and places
    equal the ones stored for the edge maps.
  - Server checked: A100 80 GB, idle. The repo (at `82e599c`, clean but for four untracked files), the dataset and SAM 3's weights are there.
  - SAM 3 there: 0.63 s per tile with `OMP_NUM_THREADS=8`, so about 53 min for 5,000 tiles one after the other. The splits can run at the same time.
  - Half precision does not work on the A100 (torchvision's nms wants equal types), so full precision is used everywhere.
- **Phase 1, run (2026-12-31): done, on the server at `3bf3131`,** all 5,000 tiles in 66 min, the three splits at the same time.
  Full suite there: 522 passed, 2 skipped, 1 failed (the thinning test in `test_edges.py` that already failed there on 2026-12-30).

  | | train | valid | test |
  |---|---|---|---|
  | Segments per tile | 45 | 41 | 44 |
  | Segments at least half labelled | 78,285 | 21,057 | 22,036 |
  | Of those, at least 80% one crop | 74,976 | 20,189 | 21,169 |
  | Labelled ground in a segment | 81.9% | 82.6% | 82.6% |
  | Labelled ground in a segment that is at least half labelled | 79.0% | 78.4% | 79.0% |
  | Labelled pixels right if every such segment got its best name | 75.7% | 75.3% | 75.8% |

  - So about 24% of the labelled pixels are wrong or without a name whatever the naming model does. This limits the mIoU, not the scores per segment.
  - Rarest crop: Canola, 2,774 train segments; most common: Wine grapes, 17,638. 14 train and 6 valid tiles have no segment.
  - Classes and places equal the stored labels; no place is in two splits; no segment is under 64 px.
  - Files, only on the server, not in git: `features/segments/m-SA-crop-type/sam3-points16/{train,valid,test}.npz`, 28 MB.
- **Phase 2 (2026-12-31): done, not committed.** Full suite on the Mac: 534 passed, 7 skipped, 16 of them new.
  - Segments per split, before and after the 80% rule: train 78,285 / 74,976, valid 21,057 / 20,189, test 22,036 / 21,169, the same as counted in Phase 1.
  - On 300 train and 150 test tiles: all values finite; crops are 0 outside the segment; the mean of a crop equals A's mean.
  - 22% of the segments are longer than 64 px and are shrunk for B. 27% have fewer than 256 pixels; C gets all of them, the rest is marked as padding.
  - Scaled values reach 23 standard deviations in single very bright pixels. Not clipped; to be watched in Phase 3.
  - Inputs are built in memory in 13 ms per tile on the Mac, so about 1 min for all tiles, and are not stored. All train crops take 8 GB, for the server only.
- **Phase 3 (2026-12-31): done, not committed.** Full suite on the Mac: 563 passed, 7 skipped, 29 of them new.
  - First look on the Mac (M5 GPU): trained on 8,001 segments of 300 train tiles, scored on 3,016 segments of 150 valid tiles. One seed, one learning rate
    (2e-3), few epochs, nothing tuned. **This is a check that the models learn, not the comparison.**

  | Model | Weights | Epochs | Time per epoch | Named right | Macro F1 |
  |---|---|---|---|---|---|
  | Always the most common crop | | | | 18.9% | 3.5 |
  | A, mean only | 1,417 | 30 | under 0.1 s | 35.2% | 23.2 |
  | A, mean and spread | 2,185 | 30 | under 0.1 s | 39.6% | 29.0 |
  | B, masked CNN | 97,513 | 5 | 2.4 s | 42.1% | 32.2 |
  | C, 1 layer | 35,081 | 5 | 3.2 s | 43.1% | 33.9 |
  | C, 2 layers | 68,553 | 5 | 6.8 s | 43.8% | 34.5 |

  - All 74,976 train segments are 9.4 times as many. Calculated for the Mac, 6 runs of 30 epochs: B about 1.1 h, C about 1.5 h (1 layer) and 3.2 h (2 layers).
  - Not timed on the server, because that needs a commit and push. To be done at the start of Phase 4.
  - The very bright pixels (up to 23 standard deviations) did not disturb the training.
- **Phase 4, script (2026-12-31): done, not committed.** Full suite on the Mac: 571 passed, 7 skipped, 8 of them new.
  - Trial of the whole script on the Mac: 300 random tiles per split (plus the four map tiles), 3 epochs, 1 learning rate, 1 seed; 4 min 51 s. Table, JSON and maps are written.
    Nothing was picked from its valid or test scores, and they are not results.
  - Scoring all 1,000 test tiles: 0.6 s per model and seed, 6 s per pair of models.
  - Best possible mIoU on test with these segments: 72.8.
  - **Open, settings:** with the same 3 epochs, A is far behind (macro F1 15) although it reached 29 with 30 epochs in Phase 3. A learns slowly but costs almost
    nothing, so the default choice (learning rates 3e-4, 1e-3, 3e-3; 10 or 30 epochs) could be unfair to it. Proposal: add 1e-2 to the learning rates, for all
    models alike, and extend the list for any model whose best setting is at its edge. The script names those models under its table.
  - Next: commit and push Phases 2 to 4, time one epoch on the server, then the full run.
- **Phase 4, first run on the server (2026-12-31, `e4380e0`): not finished.** The pod was switched off after about 2 h 45 min. `name_segments.py` only writes at
  its end, so its scores are lost, except for these lines of its log. Full suite there: 575 passed, 2 skipped, 1 failed (the known thinning test).
  - Tried for all models: learning rates 3e-4, 1e-3, 3e-3, 1e-2 with 10, 30, 100 epochs. 100 epochs were added so that A is not trained too briefly.

  | Model | Learning rate | Epochs | Valid macro F1 per segment, 3 seeds | Minutes |
  |---|---|---|---|---|
  | A, mean only | 1e-2 | 100 | 42.2 | 4 |
  | A, mean and spread | 1e-2 | 100 | 44.7 | 4 |
  | B, masked CNN | 1e-3 | 100 | 50.1 | 60 |
  | C, 1 layer | 1e-3 | 100 | 50.1 | 39 |
  | C, 2 layers | not picked | | | |

  - All four chose the most epochs tried, and A also the highest learning rate, so longer training may still help.
- **Whole-image scores, wanted by the user to compare with DINOv3 (2026-12-31).** Every SAM 3 segment gets a name, every labelled pixel counts, ground without a
  segment is wrong. A trained on the Mac with the settings above, 3 seeds. In %.

  | Model | Valid mIoU / F1 | Test mIoU / F1 |
  |---|---|---|
  | A, mean only | 23.6 / 37.2 | 24.7 / 38.7 |
  | A, mean and spread | 26.9 / 41.2 | 27.4 / 42.0 |
  | B, C | open | open |
  | DINOv3, linear head, 16 x 16 tokens (F1 calculated from the stored IoU per crop) | 35.2 / 49.4 | 31.9 / 46.3 |
  | DINOv3, linear head, 32 x 32 tokens (same) | 37.2 / 51.6 | 34.5 / 49.0 |
  | DINOv3, DPT decoder, 1 seed | 39.0 / 53.6 | 37.2 / 52.0 |
  | Every segment named as well as possible | 75.7 / 86.1 | 75.6 / 86.0 |

  - On pixels inside a segment only, test mIoU is 31.3 for A (mean and spread) and 38.1 for DINOv3 with DPT: most of the gap is naming, not missing outlines.
  - A is ahead of DINOv3 (DPT) on Canola only (24.6 against 18.3 test IoU); its largest gap is Wine grapes (37.6 against 74.1).
- **To resume** (files not in git, on the Mac): `results/segments/image_bc.py` trains and scores A, B, C on whole images and saves models and maps. It ran through on
  60 tiles; it has not been run in full. It reads settings from the log of `name_segments.py` on the server and stops if a model has none there and that job is gone.
  1. Check that the log and segments are still in `/workspace/dinov3-geobench/results/segments/` and `features/segments/`; the Mac has the segments too.
  2. Pick C's settings with 2 layers: the same 12 combinations.
  3. Run `KINDS="stats cnn transformer1 transformer2" python image_bc.py <out folder>`; A should give the numbers above again.
  4. Decide whether `name_segments.py` is still run in full, for the intervals, the sizes and the half-data check.
  - DINOv3's DPT maps are in `results/segments/dinov3-dpt-maps/`.
- **Whole-image scores of A, B and C (2027-01-01): done, on the server, in 39 min.** C with 2 layers had picked its settings after all, one minute before the pod was
  switched off: learning rate 1e-3, 30 epochs, valid macro F1 per segment 50.4. A gave the same scores as on the Mac (within 0.1). 3 seeds; DINOv3 + DPT 1 run.

  | Model | Valid mIoU / F1 | Test mIoU / F1 | Test, pixels in a segment only, mIoU / F1 | Test minus DINOv3 + DPT, mIoU, 95% over places |
  |---|---|---|---|---|
  | A, mean and spread | 26.9 / 41.3 | 27.4 / 42.0 | 31.3 / 46.5 | -9.8 [-11.8, -7.9] |
  | B, masked CNN | 31.9 / 47.3 | 32.1 / 47.6 | 37.2 / 52.8 | -5.0 [-6.9, -3.2] |
  | C, 1 layer | 31.5 / 46.8 | 31.4 / 46.7 | 36.2 / 51.8 | -5.8 [-7.6, -3.9] |
  | C, 2 layers | 31.6 / 46.9 | 32.1 / 47.6 | 37.2 / 52.8 | -5.0 [-6.9, -3.3] |
  | DINOv3 + DPT | 39.0 / 53.6 | 37.2 / 52.0 | 38.1 / 53.0 | |

  - B minus A on test: +4.8 mIoU [+3.6, +5.9]. C (1 layer) minus A: +4.0 [+3.0, +5.0]. C (2 layers) minus B: 0.0 [-0.8, +0.7].
  - Two layers against one: +0.7 [+0.2, +1.2] on test, +0.1 [-0.4, +0.6] on valid, so not settled.
  - Test IoU, B against DINOv3 + DPT: Canola 31.6 / 18.3, Fallow 31.5 / 29.4, Wine grapes 50.5 / 74.1, Rooibos 33.6 / 45.9.
  - Files on the Mac, not in git: `results/segments/server/whole-image/` (models, maps, scores), `compare_whole.py`, `whole-image-maps.png`.
