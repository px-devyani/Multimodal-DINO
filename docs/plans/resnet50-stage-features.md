# Plan: ResNet-50 alone on the Sentinel-2 classification tasks, last layer and stages 2 to 4
- **Date:** 2026-12-28
- **Research:** literature search in chat on 2026-12-28 (sources at the end); bands: [geobench-s2-bands.md](../research/geobench-s2-bands.md)
- **Status:** Done (2026-12-28), not committed

## Goal
- A table with the frozen ResNet-50's kNN and linear-probe scores on m-eurosat, m-brick-kiln, m-so2sat, m-bigearthnet and
  benv2, next to the existing DINOv3 and Panopticon scores.
- It answers: how good is a ResNet-50 alone, and are its middle stages better than its last layer?
- Its features are stored so that `evaluate.py --features-b` can join them to DINOv3's later without new code.

## Out of scope
- **Merging with DINOv3.** Decided after this table exists, in its own plan.
- The ViT-S/16 with the same pretraining (the control for "is it convolution?"), other ResNets, finetuning, segmentation.
- Running DINOv3 or Panopticon again, except the missing kNN runs on standardised features (Phase 3).

## Approach
**Weights.** ResNet-50 pretrained with DINO on SSL4EO-S12: Sentinel-2 L1C, 13 bands, 100 epochs. 94 MB, CC-BY-4.0, from
`torchgeo/resnet50_sentinel2_all_dino` on Hugging Face. DINO rather than MoCo because it is the closest to DINOv3's method.
The authors build the model from torchvision's `resnet50` with a 13-channel first layer. We do the same, so neither `timm` nor
`torchgeo` is needed.

**Which features.** The last layer *is* stage 4, so "last layer" and "stage 4" are one set. One forward pass gives every stage;
each is averaged over the image.

| Set | Folder ends in | Width |
|---|---|---|
| Stage 1 | `-stage1` | 256 |
| Stage 2 | `-stage2` | 512 |
| Stage 3 | `-stage3` | 1024 |
| Stage 4 = last layer | `-stage4` | 2048 |
| Stages 2, 3 and 4 side by side | `-stage234` | 3584 |

**Input.** As the weights expect:
- Band order B1 to B8, B8A, B9, B10, B11, B12; reflectance / 10,000, clipped to 0..1; no mean/std.
- A band the task lacks is 0: B10 everywhere but m-eurosat, B1 and B9 in m-so2sat, B6 and B9 in m-brick-kiln. This is what the
  authors' own BigEarthNet (B10) and So2Sat (B1, B9, B10) evaluation code does, so their scores were made the same way.
- The whole tile is resized to 224 px, as for DINOv3 and Panopticon.

**Storage.** A ResNet has no CLS token. Each folder therefore holds only `patch_mean` and `labels`, and `probe_input` uses `cls`
only when it is there. Copying the mean into `cls` would need no change, but would double the width with repeated numbers.

**Scoring.** `evaluate.py --standardise`, seeds 0, 1 and 2, like the DINOv3 numbers in
[panopticon-dinov3-fusion.md](../results/panopticon-dinov3-fusion.md). Standardising also stops one stage from dominating the
joined set. The best set per task is named on the valid split, never on test.

**How to read it.** The ResNet sees all bands and DINOv3 only RGB. A ResNet win over DINOv3 can therefore come from the bands.
Panopticon, a ViT on all bands, is the fairer neighbour, though its pretraining and size differ too.

## Files to change
| File | Change | Why |
|---|---|---|
| `benchmarking/resnet.py` (new) | Dataset with the 13 bands, `load_resnet50`, `resnet_extract` | The ResNet's input and features |
| `benchmarking/tests/test_resnet.py` (new) | Tests for it | TDD |
| `benchmarking/features.py` | `extract_split` collects whatever names `extract_fn` returns, not only `cls` and `patch_mean` | One pass gives several stages |
| `benchmarking/tests/test_features.py` | Tests for that and for `--resnet50` | TDD |
| `benchmarking/probes.py` | `probe_input` works without `cls` | ResNet features have none |
| `benchmarking/tests/test_probes.py` | Test for that | TDD |
| `benchmarking/scripts/extract_features.py` | `--resnet50` writes the five folders | Command line |
| `docs/results/resnet50-stage-features.md` (new), `README.md` | Results; usage lines | Phase 3 output |

`evaluate.py`, `data_s2.py` and `panopticon.py` do not change.

## Phases
The full suite (412 passed, 7 skipped, 82 s on 2026-12-28) is run after each phase as its three independent parts at the same time,
which runs every test and finishes sooner:

```bash
.venv/bin/pytest -q misc/tests & .venv/bin/pytest -q benchmarking/tests & .venv/bin/pytest -q finetuning/tests & wait
```

### Phase 1: Input and model (no real weights)
- [x] Tests first, in `test_resnet.py`, with the fake samples of `test_data_s2.py`:
  - the channels are the 13 bands in the order above, taken from the right storage index, for all five tasks;
  - values are reflectance / 10,000 (m-so2sat's 0..1 values come out unchanged) and are clipped to 0..1;
  - B10 is read from m-eurosat's index 9; every band a task lacks is 0;
  - integer and 0/1 vector labels pass through; an unknown task raises;
  - `resnet_extract` on a randomly initialised ResNet returns stages 1 to 4 with widths 256, 512, 1024 and 2048, and stage 4 equals the
    model's own pooled output;
  - loading a file with a missing or unknown name raises (only `fc.*` may be absent); the model is frozen and in eval mode.
- [x] Changes: `benchmarking/resnet.py`.
- [x] Verify: full suite, as above.

### Phase 2: Extraction and probe input
- [x] Tests first:
  - `extract_split` returns every name `extract_fn` gives; the existing tests stay as they are;
  - `probe_input` without `cls` is `patch_mean`; with `cls` it is unchanged;
  - `--resnet50` writes the five folders, `stage234` being stages 2 to 4 in order; a second run does not load the model; it is refused
    together with `--adapter`, `--fixed-rgb`, `--panopticon`, `--weights` or `--window`, and for a task without a Sentinel-2 layout;
  - a ResNet folder and a DINOv3-like folder can be joined by `fused_probe_input` (what merging will need).
- [x] Changes: `features.py`, `probes.py`, `extract_features.py`.
- [x] Verify: full suite. Then, **after your yes to the 94 MB download**: check the file's SHA-256 against the published one
  (`d6c330e9…`), extract m-eurosat and probe it with seed 0.
- [x] **Stop here.** Report tiles per second, the time left, and m-eurosat next to the paper's linear probe (97.2, on a larger train
  split, so only roughly comparable). Far below that means the input is wrong.

### Phase 3: Run and write up
- [x] Extract the other four tasks, one after another (they share one GPU).
- [x] Probe the five sets on the five tasks, seeds 0, 1 and 2; kNN with seed 0 only; `--multilabel` for m-bigearthnet and benv2. Two
  probes at a time at most, after checking that this really is faster than one.
- [x] kNN on standardised DINOv3 and Panopticon features, which was not run before.
- [x] Check that no chosen learning rate is at the end of the grid.
- [x] Write the results document and README lines. It ends with what the numbers say about merging, and stops there.
- [x] Verify: full suite; the table matches `results/summary.csv`.

## Risks
- **Wrong band order or scale** gives plausible but poor features. Covered by the Phase 1 tests and the m-eurosat check.
- **Processing level.** The weights saw L1C; m-so2sat, m-bigearthnet and benv2 are L2A. This may cost the ResNet some points. It is
  reported, not corrected.
- **Missing bands as 0** are values the model never saw for B1, B6 and B9, because the input is not z-scored. m-so2sat and
  m-brick-kiln may score lower for that reason alone.
- **Wider sets have more probe weights.** `stage234` can win partly by width (3584 against 2048), or overfit on small train splits.
- **Summary file.** Two probes that finish together both append to `results/summary.csv`. Parallel runs write to separate `--out`
  folders and are merged afterwards.

## Open questions
1. **Stage 1 as well?** It costs no extra pass. The satellite study that found middle layers better counts the stem as layer 1, so its
   "layers 2 to 4" are stages 1 to 3 here. I recommend also storing and scoring stage 1 alone, with `stage234` unchanged.
2. **Five tasks or three?** I recommend all five, because the DINOv3 and Panopticon numbers exist for all of them.
3. **Missing bands:** fill with 0 as the authors do (recommended), or copy the nearest band, which looks more like real data?

### Resolved at approval (2026-12-28)
Approved without changes, so the recommended options apply:
1. Stage 1 is stored and scored alone; `stage234` stays as it is.
2. All five tasks.
3. Missing bands are 0.

The 94 MB weights download is still confirmed with the user in Phase 2, before it starts.

## Sources
- SSL4EO-S12: https://arxiv.org/abs/2211.07044, https://github.com/zhu-xlab/SSL4EO-S12 (model, band order and scale read from
  `linear_BE_dino.py`, `eurosat_dataset.py`, `so2sat_lcz42_dataset.py` and the README)
- Weights: https://huggingface.co/torchgeo/resnet50_sentinel2_all_dino
- Middle layers on satellite tasks: https://arxiv.org/abs/2603.10658; DINOv3 + ResNet-50 (not satellite): https://arxiv.org/abs/2511.16991

## Progress log
- **Phases 1 to 3, 2026-12-28: done** in one go, without the stops, because the user asked to start the runs. 18 new tests.
  - Speed: m-eurosat 30 s; the other four tasks 520 s in two parallel lanes instead of one after another. Scoring: 85 runs in about 3 min.
  - The weights' SHA-256 matches the published one. m-eurosat, last layer: 94.6 (paper 97.2 with about ten times the train tiles).
  - Reruns of DINOv3 and Panopticon with seed 0 gave the stored linear scores exactly; only their kNN rows were added to `summary.csv`.
  - Added: a test of what missing bands cost (m-eurosat with bands set to 0), and learning rates above the grid.
  - Results: [resnet50-stage-features.md](../results/resnet50-stage-features.md).
- **Merge, 2026-12-28:** asked for after the results; run with the existing scripts, no code change. Same results document.
