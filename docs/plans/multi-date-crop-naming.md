# Plan: name crops from all dates of a place, with model C and with DINOv3 + DPT
- **Date:** 2027-01-01
- **Research:** checks in chat on 2027-01-01, summed up below; builds on [segment-crop-naming.md](segment-crop-naming.md)
- **Status:** In progress (Phase 1 done; Phase 2: code done, short training open)

## Goal
Know how much model C and DINOv3 + DPT gain when they see all dates of a place at once, in training and in prediction. Scored on whole images (mIoU, F1, IoU per
crop), next to the same models with one date.

## Out of scope
- Finetuning DINOv3; 12 bands for DINOv3; joining C and DINOv3; other datasets.
- Presto: a second step with its own plan (see below).

## What we know
- **Several dates help.** C's probabilities averaged over dates, test places with 4 or 5 dates: mIoU 32.5 with one date, 42.6 with four. Majority vote of the final
  names, four dates, valid / test: C 39.3 / 39.5, DINOv3 + DPT 41.6 / 39.3.
- **A tile's file name ends in 0 to 4, and that is the order in time.** Images of a place differ more the further apart their numbers are (median NDVI difference
  0.04, 0.06, 0.10, 0.14 for gaps 1 to 4; train). The dates themselves are not in the GEO-Bench files.
- **Train places have fewer dates than valid and test places.** Share of tiles whose place has 1 / 2 / 3 / 4 / 5 dates: train 20 / 30 / 30 / 16 / 4%, test 2 / 7 / 8 / 24 / 57%.
  So a model must cope with any number of dates.
- Labels are the same on all dates of a place. No place is in two splits. About 2% of the images are black.

## Approach
**C with dates.** Two steps, as people would read it: first each date, then the dates together.
1. The segment's outline comes from the tile that is scored. 256 random pixels are drawn in it, and the same 256 positions are read on every date of the place.
2. Each date goes through the present C (2 layers, CLS token) with the same weights. Its CLS vector (64 numbers) describes the segment on that date.
3. A learned vector for the position in time (0 to 4) is added to each date's vector.
4. A second small transformer (1 layer, its own CLS token) reads the 1 to 5 date vectors -> 9 scores. Missing and black dates are masked.

**DINOv3 + DPT with dates.**
1. Each date goes through the frozen DINOv3 and through one DPT decoder with the same weights, up to its last feature map (128 channels).
2. The vector for the position in time is added. At each position of the map, a small attention layer gives each date a weight; the map is the weighted mean.
3. The present last layers turn that one map into crops.

**In training,** each step uses a random number of the place's dates, from 1 to all. So the models learn to work with few dates, and do not depend on the many
dates that valid and test places have.

**Why not all pixels of all dates in one transformer:** 5 x 256 = 1,280 tokens, about 25 times the attention cost of one date, for no clear gain at this size.

**Runs,** 3 seeds each, settings picked on a fifth of the train places:
| | One date | All dates |
|---|---|---|
| C, 2 layers | done (32.1 test mIoU) | new |
| DINOv3 + DPT | again, in the same code, 3 seeds (so far 1 seed, 37.2) | new |

**Scores:** all 1,000 valid and 1,000 test tiles, as before. Also by number of dates, and the differences with 95% intervals over places. Reference: averaging the
probabilities of the one-date models over the dates, without new training. The new models have to beat that, not only the one-date score.

## Presto and other pretrained time series models
| | Fits | Does not fit |
|---|---|---|
| [Presto](https://arxiv.org/abs/2304.14065) (0.4M weights, MIT) | Works per pixel like C; takes 10 of our 12 bands (not B1, B9), missing inputs allowed, 1 to 24 steps | Needs the **month** of each image; made for monthly series |
| [Galileo](https://arxiv.org/abs/2502.09356) (0.8M to 85M) | Reads space and time | Uses months too. Published on m-SA-crop-type, one date, linear head: 30.1 mIoU (Base); not the same protocol as ours |

- Worth testing: on S2-Agri100 (crop types) Presto reached 68.9% accuracy, against 46.0% for the same model without pretraining. No southern African test was found.
- **The month can probably be found:** the original files of the [South Africa crops competition](https://source.coop/radiantearth/south-africa-crops-competition) are named by tile number and date. Our tiles
  carry the same kind of number, so an image can be matched by its pixel values. Not tried; the download size is not known.
- So: first the two models above, which need only the order. Then, if the dates can be found, Presto in place of C's first step.

## Files to change
| File | Change | Why |
|---|---|---|
| `benchmarking/segment_data.py` | The same pixel positions of a segment on all dates of its place | Input of C |
| `benchmarking/segment_models.py` | C with dates; training with a random number of dates | Model C |
| `benchmarking/dpt.py` (new) | DPT decoder, with one or several dates; so far only a script outside git | Model DINOv3 + DPT |
| `benchmarking/scripts/name_crops_over_time.py` (new) | Trains, picks settings, scores whole images, saves models and maps after each model | Command line |
| `benchmarking/tests/`: `test_segment_data.py`, `test_segment_models.py`; `test_dpt.py`, `test_name_crops_over_time.py` (new) | Tests | TDD |
| `docs/results/segment-crop-naming.md` (new), `README.md` | Results, with those of the one-date models | Output |

## Phases
Full suite after each phase (three parts at once), then stop for review.

### Phase 1: C with dates
- [x] Tests first: each pixel has the same position on all dates; dates come in the order of the file number; a missing or black date does not change the answer; one date
  works; the order of the dates matters; same seed, same result; learns made-up segments that only differ over time.
- [x] Changes: `segment_data.py`, `segment_models.py`.
- [x] Verify: full suite; short training on 300 train tiles on the Mac.

### Phase 2: DINOv3 + DPT with dates
- [x] Tests first: output size; with one date it equals the plain DPT; the same checks of missing dates and order as for C.
- [x] Changes: `dpt.py`.
- [x] Verify: full suite; the saved one-date DPT weights give the saved maps again.

### Phase 3: Training and comparison
- [ ] Tests first: settings never come from valid or test; whole-image scores match a hand-made example; results are written after each model.
- [ ] Changes: `name_crops_over_time.py`.
- [ ] Commit and push (asked first), time one epoch on the server, then the runs. Results document and README lines.

## Risks
- **Few train places with many dates:** only 142 of 1,494 have 4 or 5. The reference (averaging) shows whether training together is worth it.
- **Outlines change little by dates here:** C still uses the outlines of one image, so 17% of the labelled ground stays without a name. Using other dates' outlines there is
  reported as an extra row for C, without new training.
- **Valid and test places are seen with more dates than real use may offer.** Hence the scores by number of dates.
- DINOv3's tokens for 5,000 tiles must be computed on the server again; the disk there was slow on 2026-12-31.

## Decisions (user, 2027-01-01)
Phase 1 started as recommended:
1. Presto is a second step with its own plan, after looking for the real dates.
2. Outlines come from each tile's own image; the filled-in version is an extra row.

## Progress log
- **Phase 1 (2027-01-01): done, not committed.** Full suite on the Mac: 581 passed, 7 skipped, 10 of them new.
  - The marker for the order in time first started 50 times smaller than the vectors it is added to. A made-up task that needs the order was then learned only after
    60 epochs instead of 15. It now starts at the same size. Found by the test.
  - Pixels without data are left out per pixel, not only whole black images (2.3% of the train pixels in the trial).
  - Short training on the Mac: 300 train tiles, scored on 3,336 segments of 154 valid tiles (whole places). One seed, 10 epochs, learning rate 1e-3, nothing tuned.
    **A check, not a result.**

  | C, 2 layers | Macro F1 per segment | Named right | Seconds per epoch |
  |---|---|---|---|
  | one date | 41.2 | 49.8% | 5.2 |
  | one date, probabilities averaged over the dates | 45.4 | 54.7% | |
  | **trained with all dates** | **48.9** | 56.5% | 11.5 |
  | trained with all dates, given one date | 38.5 | | |

  - 102,537 weights, against 68,553 for one date.
  - On the Mac's GPU, prediction needs small batches (128); with 1,024 it runs out of memory.
- **Phase 2, code (2027-01-01): done, not committed.** Full suite on the Mac: 589 passed, 7 skipped, 8 of them new.
  - With the weights of the earlier one-date run, the new code gives the same class as the saved maps for 99.95% of the pixels of 100 test tiles.
  - The dates are weighed by 8 groups of channels on their own, not by one weight per date.
  - Made-up crops that differ only in their course over time are named right for 100% of the pixels, given enough training (3 seeds).
  - Short training on the Mac, 300 train tiles, 296 steps, scored on 154 valid tiles, one seed, a check and not a result: one date 31.4 mIoU, its probabilities
    averaged over the dates 33.3. The run with all dates was stopped, because training moves to the server (user, 2027-01-01). To be repeated there.
  - On the server, DINOv3's tokens of all tiles are computed again with `predict_edges.py`'s extraction.
