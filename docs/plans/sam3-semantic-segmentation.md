# Plan: SAM 3 on the two crop segmentation tasks, PASTIS and m-SA-crop-type
- **Date:** 2026-12-30
- **Research:** [geobench2-s2-segmentation.md](../research/geobench2-s2-segmentation.md); baselines from
  [dino-panopticon-all-datasets.md](../results/dino-panopticon-all-datasets.md)
- **Status:** In progress (approved 2026-12-30)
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
- [ ] Tests first: none new; no code changes expected.
- [ ] Run: extract DINOv3 and SAM 3 at scale 1, then compare.
- [ ] Verify: full suite; DINOv3 is within 0.5 points of 35.1 / 31.9. If not, I stop and find out why before reading SAM 3's score.

### Phase 3: PASTIS
- [ ] Get the data (question 2).
- [ ] Tests first: none new. The existing test on the real PASTIS files then runs instead of being skipped.
- [ ] Run: extract DINOv3 and SAM 3 at scales 1 and 2, then compare.
- [ ] Verify: full suite; DINOv3 at scale 1 is within 0.5 points of 13.8 / 14.4.

### Phase 4: Write-up
- [ ] m-SA-crop-type at scale 2, only on a machine with enough memory (see Risks).
- [ ] Results document with mIoU, boundary and interior, IoU per class and intervals; README lines.
- [ ] Verify: full suite; tables match the stored JSON.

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
