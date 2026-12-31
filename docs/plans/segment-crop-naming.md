# Plan: name the crop of SAM 3 segments from the 12 Sentinel-2 bands, three ways
- **Date:** 2026-12-31
- **Research:** literature search in chat on 2026-12-31 (sources at the end); [sa-crop-what-dino-misses.md](../research/sa-crop-what-dino-misses.md)
- **Status:** In progress (Phase 1: code done, run on the server open)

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
- [ ] Verify: full suite; 5 real tiles with time per tile, on the server, reported before the long run; then all 5,000 tiles there.

### Phase 2: Segments to inputs
- [ ] Tests first: the crop is the most common label; unlabelled pixels do not vote; the two rules for training and scoring; means and spread match a hand-made
  example; in a masked crop the outside is 0 and the mask channel marks it; a large segment is shrunk whole; pixel sets only hold pixels of the segment and
  mark the padding; scaling uses train tiles only.
- [ ] Changes: `segment_data.py`.
- [ ] Verify: full suite; number of segments and crops per split; six crops drawn for you to check.

### Phase 3: Models A, B and C
- [ ] Tests first: output has 9 scores; values outside the segment do not change B's or C's answer; the order of the pixels does not change C's answer; each model learns
  a few made-up segments by heart; same seed, same result.
- [ ] Changes: `segment_models.py`.
- [ ] Verify: full suite; one epoch of each on real data, time reported.

### Phase 4: Comparison
- [ ] Tests first: settings never come from valid or test; perfect names score 100; unnamed ground counts as wrong in mIoU; equal models differ by 0; a tiny run
  writes table and maps.
- [ ] Changes: `name_segments.py`.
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
- **Phase 1, code (2026-12-31): done, not committed.** Full suite on the Mac: 518 passed, 7 skipped.
  - Five random test tiles with the real SAM 3 on the Mac: 59 segments per tile, 76% of the ground, none under 64 px, 4.6 s per tile. Classes and places
    equal the ones stored for the edge maps.
  - Server checked: A100 80 GB, idle. The repo (at `82e599c`, clean but for four untracked files), the dataset and SAM 3's weights are there.
  - SAM 3 there: 0.63 s per tile with `OMP_NUM_THREADS=8`, so about 53 min for 5,000 tiles one after the other. The splits can run at the same time.
  - Half precision does not work on the A100 (torchvision's nms wants equal types), so full precision is used everywhere.
  - Open: commit and push, then the run on all 5,000 tiles.
