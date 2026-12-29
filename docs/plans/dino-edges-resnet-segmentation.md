# Plan: DINOv3 edges from RGB, then a finetuned ResNet-50 that uses them for segmentation
- **Date:** 2026-12-29
- **Research:** [geobench2-s2-segmentation.md](../research/geobench2-s2-segmentation.md),
  [sa-crop-what-dino-misses.md](../research/sa-crop-what-dino-misses.md); continues
  [resnet50-stage-features.md](resnet50-stage-features.md)
- **Status:** In progress (approved 2026-12-29)

## Goal
Two answers, on `pastis` and `m-SA-crop-type`:
1. **How good are the class edges DINOv3 finds from RGB alone?** Scored against edges made from the true masks.
2. **Does a finetuned ResNet-50 on all bands segment crops better when it also gets those edges?**

## Out of scope
- Finetuning DINOv3. It stays frozen; only a small edge head on top is trained.
- Joining DINOv3's features with the ResNet's. Here only the edge map passes from one to the other.
- Panopticon, the other datasets, and more than one date per PASTIS patch.

## Approach

```
RGB ──> DINOv3 (frozen) ──> edge head (trained) ──> edge probability per pixel ─┐
                                                                               ├─> ResNet-50 + decoder (finetuned) ──> crop classes
all bands ─────────────────────────────────────────────────────────────────────┘
```

**Edge labels.** A pixel is an edge if one of its 4 neighbours has another class, so an edge is 2 px wide. The border between a
labelled field and unlabelled ground counts as an edge, as in `boundary_band`. Unlabelled pixels that are not on such a border
are not scored. The border of the tile is not an edge.

**DINOv3 input.** One token per 16 px is too coarse for edges, so tiles are enlarged to 512 px: one token covers 4 px on PASTIS
and 8 px on m-SA-crop-type. Tokens of blocks 6, 12, 18 and 24 are used, because position detail may be stronger in earlier
blocks. Satellite weights, as in the earlier comparison. The head is a few convolutions that upsample to the stored tile size,
trained with binary cross-entropy.

**Edges for the ResNet's training tiles come from heads that did not see them.** A head's edges are better on its own training
tiles than on new ones. The ResNet would learn to trust them too much and then do worse on test. So the train places are split
in 5 folds, and each fold gets its edges from a head trained on the other 4. Valid and test get theirs from a head trained on
all train places.

**ResNet.** *(Changed by the user on 2026-12-29: only the last stages are trained, and the edges go into the decoder.)* The Sentinel-2
ResNet-50 already in `weights/`, with a U-Net-like decoder. The first layer and stage 1 stay frozen; stages 2 to 4 and the decoder are
trained. Tiles go in at 256 px, bands a task lacks are 0, as before. The edge map does not enter the ResNet. The decoder has four steps
(16, 32, 64 and 128 cells per side); each gets the edge map as one more channel, shrunk to its size by the highest value per cell. The
weights of that channel start at 0, so every variant starts as the same model.

*Why the last three stages:*
- It is torchvision's default for a pretrained ResNet-50 in detection and instance segmentation (3 of 5 blocks trained; checked in its code).
- One segmentation study froze 5-block networks step by step (Cityscapes, 503 images, probably MobileNetV2, not a ResNet). mIoU with all blocks
  trained 43.2, last four 44.3, **last three 44.8**, last two 43.2, only the last 27.2 (https://arxiv.org/abs/2012.10017, table 2).
- No study was found that compares this for a ResNet-50 on Sentinel-2 segmentation, so the number is a convention, not a finding here.

**Four variants, identical except for the edge channel:**

| Variant | Edge channel | What it tells |
|---|---|---|
| A | all 0 | The baseline |
| B | DINOv3's edges | **B − A is the answer to question 2** |
| C | Sobel gradient of the RGB image | Whether DINOv3 is needed, or any edge filter does |
| D | true edges | The most that perfect edges could give; not a usable model |

The earlier mIoUs (test: DINOv3 14.4 / 31.9, DINOv3 + Panopticon 18.1 / 34.5 on PASTIS / m-SA-crop-type) are shown for context
only. They are linear heads on frozen tokens, so a finetuned ResNet with a decoder can beat them without any help from edges.

**Edge scores**
- Average precision (AP) per pixel, and F1 with a tolerance of 1 and 2 px after thinning, at a threshold picked on train places.
- Baselines: the Sobel gradient, and the share of edge pixels (the AP of guessing).
- AP on 4 × 4 px cells, next to the earlier linear probe on last-layer tokens (test: 59.5 PASTIS, 27.9 m-SA-crop-type). That script is
  not in the repository, so its exact edge rule cannot be checked; the comparison is approximate.
- Every score is given twice: for all edges, and only for edges between two labelled classes. For the second, pixels that touch
  unlabelled ground are not scored. The head is trained on all edges. *(Added 2026-12-29, approved.)*
- Example maps: RGB, true edges, predicted edges.

**Segmentation scores.** mIoU and per-class IoU on all, boundary and interior pixels, 3 seeds, with the existing paired bootstrap over
places. Settings are picked on 20% of the train places, with the same small grid for each variant and a fixed number of epochs.
Findings are read on valid and confirmed on test.

## Files to change
| File | Change | Why |
|---|---|---|
| `benchmarking/edges.py` (new) | Edge labels, edge scores, Sobel baseline | Step 1 |
| `benchmarking/edge_head.py` (new) | Multi-block tokens, edge head, training, 5-fold prediction | Step 1 |
| `benchmarking/resnet_segmentation.py` (new) | Tiles with 13 bands + edges, ResNet-50 with decoder, training | Step 2 |
| `benchmarking/scripts/predict_edges.py` (new) | Runs and scores step 1, stores the edge maps | Command line |
| `benchmarking/scripts/segment_with_edges.py` (new) | Trains and compares the variants | Command line |
| `benchmarking/tests/test_edges.py`, `test_edge_head.py`, `test_resnet_segmentation.py` (new) | Tests | TDD |
| `docs/results/dino-edges-resnet-segmentation.md` (new), `README.md` | Results; usage lines | Output |

Existing code is imported, not changed: `segmentation.py`, `dataset_specs.py`, `resnet.py`, `data_gb2.py`.

## Phases
Full suite after each phase: `.venv/bin/pytest -q`. I stop after each phase for your review.

### Phase 1: Edge labels and scores
- [x] Tests first: a two-class mask gives a 2 px edge in the right place; a one-class mask gives none; the tile border is no edge;
  field against unlabelled ground is an edge; other unlabelled pixels are not scored; perfect edges score 1; edges shifted by 1 px
  score 1 with tolerance 1 and less without; Sobel finds a step in brightness.
- [x] Changes: `edges.py`.
- [x] Verify: full suite. On m-SA-crop-type (on the Mac): share of edge pixels, Sobel baseline, a few edge labels drawn for you to check.

### Phase 2: DINOv3 edge head
- [x] Tests first, with an untrained small DINOv3: output has the mask's size; DINOv3's weights do not change; unscored pixels do not
  affect the loss; the head learns a simple synthetic edge; **no train tile gets edges from a head that saw its place**; the same seed
  gives the same maps.
- [x] Tests first, in `test_edges.py`: with only edges between classes, a border to unlabelled ground is neither an edge nor scored, and
  an edge between two classes stays. *(Added 2026-12-29.)*
- [x] Changes: `edge_head.py`, `predict_edges.py`; in `edges.py`, the labels for edges between classes only.
- [x] Verify: full suite; a short run on a few m-SA-crop-type tiles, with speed.

### Phase 2b: The same edge test for a ResNet-50 on all bands (added and approved 2026-12-29)
**Question:** who finds the class edges better, DINOv3 on RGB or the Sentinel-2 ResNet-50 on all bands?

| | DINOv3 | ResNet-50 |
|---|---|---|
| Pretraining | satellite RGB images | DINO on 13-band Sentinel-2 (`resnet50_sentinel2_all_dino`, already in `weights/`) |
| Input | RGB at 512 px | all bands of the task at 512 px; 12 on m-SA-crop-type, 10 on pastis, the missing ones are 0 |
| Features | blocks 6, 12, 18, 24 on a 32 x 32 grid, width 4096 | stages 1 to 4 on the same 32 x 32 grid, width 3840 |
| Frozen | yes | yes |
| Head, training, folds, learning rates, thresholds, scores | as in Phase 2 | identical |

Stages 1 and 2 have finer grids (128 x 128 and 64 x 64) and are averaged down to 32 x 32; stage 4 (16 x 16) is enlarged.

- [x] Tests first: the 13 bands are in the right channels for both tasks, as reflectance in 0..1, missing ones 0; the four stages have widths 256,
  512, 1024 and 2048, and stage 3, which needs no resizing, is unchanged; the ResNet stays frozen; the script stores ResNet edges in their own
  folder; the comparison refuses folders with different tiles; two equal edge maps differ by 0.
- [x] Changes:
  - `edge_head.py`: the ResNet's input and `resnet_tokens`; the head and the training stay as they are.
  - `predict_edges.py`: `--resnet50` in place of `--weights`; `--compare` puts DINOv3, ResNet-50 and Sobel in one table, with the F1
    difference and its 95% interval over places, and draws their maps side by side.
  - `test_edge_head.py`. `resnet.py` is imported, not changed.
- [x] Verify: full suite; short run on the same 60 tiles per split as DINOv3, with speed.

**How to read it**
- The two differ in bands, architecture, pretraining data and size at once. The result says which is the better edge finder here, not why.
- Averaging stages 1 and 2 down removes fine position, which is a strength of a ResNet. If it loses or is close, that may be the reason. A head
  that uses the fine stages directly would then be the next test.
- Disk: about 40 GB more for m-SA-crop-type and 19 GB for pastis, unless one model's tokens are deleted before the other's are made.

Phase 3 then runs both models on both tasks. Which edges go into the ResNet of step 2 is decided after that.

### Phase 3: Run step 1 and decide
- [ ] Commit and push from the Mac (after your OK), pull on the server, run the full suite there.
- [ ] Measure speed and disk on one split, report the expected total, then run both tasks.
- [ ] Write the edge results, with both rows: all edges, and only edges between two classes.
- [ ] **Stop here.** You decide on step 2. If DINOv3's edges are not better than Sobel's, step 2 has little chance as planned.

### Phase 4: ResNet with an edge channel
- [x] Tests first: bands land in the right channels for both tasks and missing ones are 0; flips and rotations move image, edges and
  mask together; at the start the output is the same with any edge map; after a training step the edge weights are no longer 0; all
  pretrained weights are loaded; frozen stages do not change, batch norms included; the encoder does not see the edges; thin edges survive the
  shrinking; it overfits a few synthetic tiles.
- [x] Changes: `resnet_segmentation.py`.
- [x] Verify: full suite.

### Phase 5: Training and comparison script
- [x] Tests first: each variant gets the right edge map; missing edge maps raise an error; settings are never picked on valid or test;
  a tiny run from start to finish writes scores and differences.
- [x] Changes: `segment_with_edges.py`.
- [x] Verify: full suite; short run on a few tiles.

### Phase 6: Run step 2 and write up
- [ ] Push (after your OK), pull on the server, measure one run and report the total time before starting the rest.
- [ ] **A and D first,** one seed. If even true edges do not help, report that before running B and C.
- [ ] All four variants, seeds 0, 1, 2, both tasks.
- [ ] Results document and README lines.
- [ ] Verify: full suite; tables match the stored JSON.

## Risks
- **Two neighbouring fields with the same crop have no edge in the labels.** DINOv3 may find that real border and be marked wrong. The
  precision is then too low, and training teaches the head to suppress such edges. The example maps will show how common it is.
- **Edges may not be what is missing.** On m-SA-crop-type the errors were whole fields with the wrong crop, not ragged borders. The gain
  may be small; variant D measures the ceiling early.
- **Edges of 10 m pixels are blurred,** and labels may be off by a pixel. Hence the tolerance of 1 and 2 px.
- **Disk:** tokens of four blocks take about 20 GB for PASTIS and 42 GB for m-SA-crop-type in float16. If the server lacks the room,
  DINOv3 runs again in each epoch instead: slower, same result.
- **Small train set:** PASTIS has 1,455 patches and a ResNet-50 can overfit. All variants share that, and flips and rotations reduce it.
- **PASTIS is not on the Mac** (53 GB), so its runs need the GPU server. Its availability was not checked for this plan.

## Open questions
1. **Is `m-SA-crop-type` the crop task you mean?** It is the crop task next to PASTIS in the earlier comparison. The other candidate is
   Fields of the World, which has field borders in its labels but no crop types.
2. **DINOv3 frozen, with only the edge head trained?** Recommended: it tests what DINOv3 already knows. Finetuning it could follow if the
   edges are weak.
3. **Edges as an extra input channel of the ResNet?** Recommended as the simplest form. The alternative is to add them in the decoder, close
   to the output, where fine position is less likely to get lost.

### Resolved at approval (2026-12-29; point 3 was changed later the same day: the edges go into the decoder)
Approved without changes, so the recommended options apply:
1. The crop task is `m-SA-crop-type`.
2. DINOv3 stays frozen; only the edge head is trained.
3. The edges are an extra input channel of the ResNet.

## Progress log
- **Phase 1 (2026-12-29): done.** 22 new tests; full suite 452 passed, 7 skipped (before: 430 passed, 7 skipped).
  - Thinning leaves a diagonal edge as a connected staircase of up to 2 px per row, not strictly 1 px.
  - m-SA-crop-type, Sobel baseline, valid / test, %. Thresholds picked on 20% of the train places:

    | Edges scored | Share of edge pixels | AP per pixel | AP on 4 x 4 cells | F1 at 1 px | F1 at 2 px |
    |---|---|---|---|---|---|
    | all (the plan's labels) | 12.0 / 11.3 | 33.1 / 32.2 | 60.3 / 58.9 | 54.2 / 53.8 | 64.3 / 63.3 |
    | only between two crops | 1.8 / 1.8 | 3.6 / 3.7 | 8.2 / 8.6 | | |

  - Calling every pixel an edge gives F1 31.7 / 30.3 at 1 px and 40.4 / 38.7 at 2 px.
  - **86% of the edge pixels border unlabelled ground.** The earlier DINOv3 probe (27.4 / 27.9 on cells) most likely scored only edges
    between two crops, so it belongs next to the second row, not the first.
  - Approved the same day: report both rows in Phase 3. The code for the second row is part of Phase 2.
  - Labels drawn on four valid tiles: `results/edges/m-SA-crop-type-labels.png` (not in git). The second row and the drawing came from
    one-off scripts, not in the repository.
- **Phase 2 (2026-12-29): done.** 15 new tests; full suite 467 passed, 7 skipped (before: 452 passed, 7 skipped).
  - The learning-rate heads are trained together in one pass over the tokens, and so are the 5 fold heads and the full head. Reading
    the tokens from disk is likely the slow part with the full data. A test checks that heads trained together do not affect each other.
  - Fixed on the way: scikit-learn counts pixels in the type of the scores, and float16 overflowed (51.1 instead of 58.5 in the test).
    `average_precision` now converts to float64. The Sobel scores of Phase 1 were computed again and are unchanged.
  - Short run, m-SA-crop-type, first 60 tiles of each split, on the Mac: DINOv3 2 tiles/s at 512 px, heads 36 s, scoring 9 s,
    8.5 MB per tile (42 GB for all 5,000).
  - Its scores are only a check that the code works. All edges, valid / test: AP 42.8 / 42.8 against Sobel's 34.8 / 32.0, but F1 within 2 px
    42.8 / 42.1 against 65.6 / 63.9. After about 40 training steps the head gives wide bands, and thinning puts a line through their middle.
    Without thinning the best F1 on valid would be about 72 (threshold picked on valid, so slightly too high).
  - **To check in Phase 3:** whether the bands get narrower with 3,000 tiles; whether 10 epochs are enough; and that the chosen threshold
    is not the lowest of the grid (0.05), as it was here.
- **Phase 2b (2026-12-29): done.** 6 new tests; full suite 473 passed, 7 skipped (before: 467 passed, 7 skipped).
  - Short run, m-SA-crop-type, first 60 tiles of each split, valid / test, %. Too few tiles for a conclusion:

    | | AP, all edges | F1 within 2 px, all edges | AP, between classes | F1 within 2 px, between classes |
    |---|---|---|---|---|
    | DINOv3 (RGB) | 42.8 / 42.8 | 42.8 / 42.1 | 4.0 / 3.5 | 29.4 / 25.9 |
    | ResNet-50 (all bands) | 37.4 / 37.7 | 40.6 / 40.4 | 3.0 / 3.0 | 21.9 / 21.1 |
    | Sobel | 34.8 / 32.0 | 65.6 / 63.9 | 4.1 / 3.7 | 20.4 / 19.5 |

  - F1 within 2 px, ResNet-50 minus DINOv3: all edges -2.2 [-4.4, +0.0] / -1.7 [-3.2, -0.3]; between classes -7.5 [-11.1, -4.6] /
    -4.9 [-6.3, -3.5].
  - The ResNet chose the highest learning rate of the grid (0.003). One-off check with 40 epochs instead of 10 and rates up to 0.01, on
    valid: best AP 56.1 for DINOv3 and 44.7 for the ResNet, best F1 within 2 px 56.6 and 48.9. The order stays; 0.01 is worse for both.
  - Speed on the Mac: ResNet about 4 tiles/s, DINOv3 2 tiles/s, both at 512 px. The DINOv3 scores of Phase 2 came out the same again.
  - **To check in Phase 3:** the same number of epochs for both, raised until the holdout AP stops rising.
  - Tables and maps: `results/edges/m-SA-crop-type-dino-vs-resnet50-first60*` (not in git).
- **Phase 4 (2026-12-29): done,** before Phase 3 at the user's request. Its code does not need the edge maps, but Phase 6 does, so Phase 3 (at
  least DINOv3's edges) must still run first. 19 new tests; full suite 492 passed, 7 skipped (before: 473 passed, 7 skipped).
  - Changed by the user: only the last stages are trained, and the edges go into the decoder. 32.4 of 32.6 million weights are trained, because
    the frozen first layer and stage 1 are small.
  - Speed on the Mac, m-SA-crop-type, batch 16: 36 tiles/s in training, so about 83 s per epoch of 3,000 tiles. Measured on 160 tiles;
    long runs may be slower.
  - Discussed, not planned: closed regions from the edge map (watershed) with a majority vote per region, as an extra comparison.
- **Phase 5 (2026-12-29): done.** 4 new tests; full suite 496 passed, 7 skipped (before: 492 passed, 7 skipped).
  - Finished runs are stored and skipped, so a stopped run continues, and variants or seeds can be added later. Stored runs with other
    settings are refused.
  - Short run on m-SA-crop-type, first 30 tiles per split, 4 epochs, all four variants: works from start to end in 64 s. The variants score
    the same to 0.1 point of mIoU, because 8 training steps hardly move the edge weights from 0. No conclusion.
  - One-off check, true edges, same 30 tiles, 50 epochs (100 steps): the edge weights reach 0.3 to 0.6 times the size of the others, so the
    decoder does learn to use them. But replacing the edges by zeros afterwards changes only 2.1% of the labelled valid pixels (4.6% near
    boundaries), and mIoU stays the same (19.7 with, 19.8 without). **Early sign that even perfect edges may help little;** too few tiles to
    conclude. It is a reason to keep "A and D first" in Phase 6.
