# Plan: SAM 3 on the two crop segmentation tasks, PASTIS and m-SA-crop-type
- **Date:** 2026-12-30
- **Research:** [geobench2-s2-segmentation.md](../research/geobench2-s2-segmentation.md); baselines from
  [dino-panopticon-all-datasets.md](../results/dino-panopticon-all-datasets.md)
- **Status:** Done (approved and finished 2026-12-30). Results: [sam3-semantic-segmentation.md](../results/sam3-semantic-segmentation.md)
- **Relation to [sam3-segment-comparison.md](sam3-segment-comparison.md):** separate. That draft scores segments without class names and
  leaves PASTIS out. This plan predicts the crop class of every pixel. That draft is not changed.

## Goal
SAM 3 gets an mIoU on `pastis` (19 classes) and `m-SA-crop-type` (9 classes), on the same tiles, labels, splits and scoring as DINOv3,
with a 95% interval on the difference.

## Out of scope
- Finetuning SAM 3's encoder (question 3).
- SAM 3's own masks and its text prompts. They give no crop classes: a prompt can ask for "field", not reliably for "winter triticale".
- Bands other than RGB, and more than one PASTIS date per patch.

## Approach
**Model.** SAM 3's frozen image encoder, then the linear head that the other models already use:

```
RGB tile -> enlarged to 1008 px -> SAM 3 encoder (frozen) -> 72 x 72 tokens -> averaged to DINOv3's grid -> linear head (trained) -> classes
```

- SAM 3 finds objects but does not know crop types, so a trained head is needed.
- The encoder's last hidden state is used (1024 numbers per token, as many as DINOv3 ViT-L has).
- Only the head differs per task. Its settings are picked on 20% of the train places, then 3 seeds, as for DINOv3.
- Same grid as DINOv3: 16 x 16 on m-SA-crop-type, 8 x 8 on PASTIS. So a gain cannot come from more tokens for the head.

**A second, finer comparison.** An 8 x 8 grid is coarse for PASTIS, and averaging hides SAM 3's fine tokens. `--scale 2` gives both models twice as
many tokens per side: SAM 3 is averaged less, DINOv3 gets the tile at twice the size.

**Which version.** SAM 3.1 (2026-03-27) is the newest release found. Its notes describe faster video tracking, and do not say whether the
image encoder changed. It has no `transformers` support, is gated, and Meta's code asks for a CUDA GPU. SAM 3 is already on the Mac and works in
the installed `transformers` 5.27. The plan uses SAM 3 (question 1), and results are labelled "SAM 3", not "3.1".

**Baselines for context** (mIoU, valid / test, same linear head):

| | m-SA-crop-type | PASTIS |
|---|---|---|
| DINOv3, RGB | 35.1 / 31.9 | 13.8 / 14.4 |
| Panopticon, all bands | 33.2 / 29.5 | 16.6 / 16.6 |
| DINOv3 + Panopticon | 37.4 / 34.5 | 18.4 / 18.1 |

DINOv3's tokens are not on the Mac, so they are extracted again. That also checks the setup: its mIoU has to match this table.

**Measured on the Mac (2026-12-30, five crop tiles):** the encoder has 454 M parameters, runs in float16 with finite outputs, and takes about 0.75 s
per tile after warm-up. That gives about 1 h for the 5,000 crop tiles and 30 min for the 2,433 PASTIS patches, without reading and saving.

## Files to change
| File | Change | Why |
|---|---|---|
| `benchmarking/sam3.py` (new) | Load the encoder; tokens on a chosen grid | SAM 3 |
| `benchmarking/scripts/diagnose_segmentation.py` | `--features sam3`; `--scale 1` or `2` for `dino` and `sam3`, in the folder name only if 2 | Extracts and caches the tokens |
| `benchmarking/tests/test_sam3.py` (new), `benchmarking/tests/test_segmentation.py` | Tests | TDD |
| `requirements.txt` | Comment: `transformers` is now used outside tests | Correct note |
| `docs/results/sam3-semantic-segmentation.md` (new), `README.md` | Results; usage lines | Output |

`compare_segmentation.py` already compares any token folders and needs no change.

## Phases
Full suite after each phase: `.venv/bin/pytest -q`. I stop after each phase for your review.

### Phase 1: SAM 3 tokens
- [x] Tests first, with a tiny randomly initialised encoder, no weights needed:
  - tokens have shape (B, grid, grid, D), row by row, and averaging matches a calculation by hand;
  - the input is 1008 px RGB, scaled from 0..1 to -1..1 as in SAM 3's processor file;
  - weights are frozen;
  - the script caches SAM 3 tokens, masks and places in a folder of its own;
  - `--scale 2` doubles the grid of both models; without it, DINOv3's folder name and input are unchanged;
  - wrong option combinations are refused.
- [x] Changes: `sam3.py`, `diagnose_segmentation.py`, `requirements.txt`. The averaging runs on the CPU, because 72 is not a multiple of 16.
- [x] Verify: full suite; real SAM 3 on a few crop tiles.

### Phase 2: m-SA-crop-type
*(Changed on 2026-12-30: the user started the GPU server for the experiments, so Phases 2 to 4 run there.)*
- [x] Tests first: none new; no code changes expected.
- [x] Run: extract DINOv3 and SAM 3 at scale 1, then compare.
- [x] Verify: full suite; DINOv3 is within 0.5 points of 35.1 / 31.9. If not, I stop and find out why before reading SAM 3's score.

### Phase 3: PASTIS
- [x] Get the data (question 2).
- [x] Tests first: none new. The existing test on the real PASTIS files then runs instead of being skipped.
- [x] Run: extract DINOv3 and SAM 3 at scales 1 and 2, then compare.
- [x] Verify: full suite; DINOv3 at scale 1 is within 0.5 points of 13.8 / 14.4.

### Phase 4: Write-up
- [x] m-SA-crop-type at scale 2, only on a machine with enough memory (see Risks).
- [x] Results document with mIoU, boundary and interior, IoU per class and intervals; README lines.
- [x] Verify: full suite; tables match the stored JSON.

## Risks
- **SAM 3 may lose, and that is a valid result.** It was trained to separate objects in ordinary photos, while crop types often differ in infrared
  bands that it does not see.
- **SAM 3 gets a larger input than DINOv3** (1008 px against 128 or 256 px). At equal grids it still uses far more compute. `--scale 2` narrows this but does not remove it.
- **Memory:** the crop train tokens take 1.6 GB at scale 1 and 6.3 GB at scale 2, and choosing the head's settings copies most of them. Scale 2
  on crops is therefore not safe on the Mac's 16 GB.
- **PASTIS scores are low for all models** (one date per patch), so differences may be too small to call.
- **License:** the SAM License has use restrictions, among them military use. Check it before using the model in a product.

## Open questions
1. **SAM 3 or SAM 3.1?** Recommended: SAM 3 now. For 3.1 you would accept Meta's terms on Hugging Face, and I would first compare its image
   encoder weights with SAM 3's. If they are equal, the results hold for both.
2. **Where does PASTIS run?** It is not on the Mac, and the GPU server refused connections on 2026-12-29. Recommended: the server, if it is back. Otherwise
   a 53.4 GB download from Hugging Face to the Mac (536 GB free).
3. **Is a frozen SAM 3 with a trained linear head what you want?** Recommended first, because it compares directly with the DINOv3 scores. Finetuning the
   encoder or adding a larger decoder would be a separate plan, and needs the GPU server.

## Progress log
Approved without changes on 2026-12-30, so the recommended options apply:
1. SAM 3, not 3.1.
2. PASTIS on the GPU server if it is reachable. Otherwise ask before the 53.4 GB download to the Mac.
3. Frozen encoder with a trained linear head. Finetuning would be a separate plan.

- **Phase 1 (2026-12-30): done.** Full suite on the Mac: 508 passed, 7 skipped.
  - Real SAM 3 on four crop tiles: finite tokens; one tile at a time and a batch of four give nearly the same tokens; blanking the top right
    quarter changes the tokens there most (29.6, against 3.4 to 6.1 in the other quarters), so rows and columns are in the right order.
  - No deviation in the code.
- **Server checked (2026-12-30), nothing changed on it:** A100 80 GB. Both datasets are there, and DINOv3's tokens at scale 1 for both tasks. Scale 2 on crops
  fits there. Missing: the new code (the server is at `8cf3342`) and SAM 3's weights, which are gated.
- **Phase 2 (2026-12-30): done, on the server at `82e599c`.** mIoU, valid / test, mean of 3 seeds:

  | | all pixels | boundary | interior |
  |---|---|---|---|
  | DINOv3 | 35.2 / 31.9 | 29.4 / 26.0 | 37.9 / 34.6 |
  | SAM 3 | 31.6 / 28.8 | 27.3 / 24.7 | 33.7 / 30.7 |
  | SAM 3 - DINOv3 | **-3.6 [-5.1, -2.2]** / **-3.2 [-4.6, -1.9]** | **-2.1 [-3.2, -1.1]** / **-1.4 [-2.5, -0.3]** | **-4.2 [-6.0, -2.5]** / **-3.9 [-5.6, -2.4]** |

  - The check holds: DINOv3 is within 0.1 points of the earlier 35.1 / 31.9.
  - Deviation: DINOv3's tokens were not extracted again, because the server still had those of the earlier run.
  - Both heads chose the highest learning rate tried (0.01). The settings differ by at most 0.6 points on the held-out train places, far less than the gap.
  - Times: extraction 8 min, comparison 5 min.
  - **One test fails on the server, not on the Mac:** `test_edges.py::test_thinning_a_diagonal_edge_leaves_a_connected_staircase` (3 pixels in a row instead
    of 2). Probably rounding on the other processor; not confirmed. The code it tests is not used here. All other tests pass (512 passed, 2 skipped).
  - Files, not in git: `results/sam3/m-SA-crop-type.{json,md}`, on the Mac and on the server. Tokens and logs are only on the server.
- **Phase 3 (2026-12-30): done, on the server at `82e599c`.** mIoU, valid / test, mean of 3 seeds:

  | | all pixels | boundary | interior |
  |---|---|---|---|
  | DINOv3, 8 x 8 | 13.8 / 14.4 | 11.0 / 11.3 | 18.0 / 19.0 |
  | SAM 3, 8 x 8 | 13.6 / 13.8 | 10.7 / 10.7 | 18.4 / 18.3 |
  | DINOv3, 16 x 16 | 18.4 / 18.6 | 14.8 / 14.7 | 24.5 / 24.7 |
  | SAM 3, 16 x 16 | 14.9 / 15.1 | 12.2 / 12.2 | 19.1 / 19.3 |
  | SAM 3 - DINOv3, 8 x 8 | -0.1 [-0.7, +0.4] / -0.6 [-1.3, +0.1] | -0.3 [-0.8, +0.2] / **-0.5 [-1.0, -0.0]** | +0.4 [-0.6, +1.2] / -0.7 [-1.7, +0.4] |
  | SAM 3 - DINOv3, 16 x 16 | **-3.5 [-4.2, -2.8]** / **-3.5 [-4.2, -2.8]** | **-2.5 [-3.0, -2.0]** / **-2.5 [-3.0, -1.9]** | **-5.4 [-6.6, -4.1]** / **-5.4 [-6.5, -4.2]** |

  - The check holds: DINOv3 at scale 1 gives the earlier 13.8 / 14.4.
  - The finer grid adds 4.6 / 4.2 points for DINOv3, but only 1.3 / 1.3 for SAM 3. DINOv3 also gets a larger input at scale 2; SAM 3's input stays the
    same and its tokens are only averaged less.
  - Deviation: DINOv3's tokens at scale 1 were reused from the earlier run, not extracted again.
  - The heads chose the highest learning rate tried (0.01), except DINOv3 at scale 1 (0.003).
  - Times: extraction 7 min, comparison 2 min. Full suite on the server: 512 passed, 2 skipped, 1 failed (the same edge test as in Phase 2).
  - Files, not in git: `results/sam3/pastis.{json,md}`, on the Mac and on the server. Tokens and logs are only on the server.
- **Phase 4 (2026-12-30): done.** m-SA-crop-type at scale 2, on the server at `82e599c`, mIoU valid / test: DINOv3 37.2 / 34.5, SAM 3 31.3 / 28.5;
  difference **-6.0 [-7.4, -4.6]** / **-6.0 [-7.5, -4.7]**. The finer grid adds 2.1 / 2.6 points for DINOv3 and nothing clear for SAM 3 (-0.3 / -0.3).
  - The comparison ran on all four token sets again and replaced Phase 2's result files. Its mIoU differs from Phase 2's by less than 0.05 points.
  - The results document's tables are made by a script from the stored results. README lines added.
  - Full suite on the Mac: 508 passed, 7 skipped. No code changed since `82e599c`.
  - Times: extraction 12 min, comparison 9 min.
