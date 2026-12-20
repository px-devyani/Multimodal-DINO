# Plan: Pixel-scale sweep on the frozen backbone — does DINOv3-SAT want Sentinel-2 tiles enlarged?

- **Date:** 2026-12-18
- **Research:** none new. Related: [input-size-sweep.md](../research/input-size-sweep.md) (128 vs 224 px on
  m-bigearthnet), [sat-vs-web-backbone.md](../results/sat-vs-web-backbone.md) (names this sweep as the next
  step), [multispectral-gain-diagnosis-ablations.md](multispectral-gain-diagnosis-ablations.md) (H4)
- **Status:** Done (2026-12-20), stopped early on request: 448 px ran on two tasks only. Result:
  [pixel-scale-sweep.md](../results/pixel-scale-sweep.md)

## Goal

A results table that shows, for the frozen DINOv3-SAT ViT-L/16 on RGB Sentinel-2, how the probe scores change
when the same tile is shown at different pixel scales. From it we can say whether the model is held back at
10 m because objects are too small in pixels, and so whether a fix at the input (larger input, smaller
patch) is worth building.

Enlarging a tile adds no information. So a gain from enlargement is the model's preference for a pixel scale,
not extra content.

Two arms, because each alone has a confound:

| Arm | What is shown | Changes with enlargement | Stays fixed |
|---|---|---|---|
| A, whole tile | the tile resized to S px, one forward pass | pixel scale and token count together | information |
| B, windows | the tile resized to S px, cut into 112 px windows, one pass per window, features averaged | pixel scale, number of windows | information, tokens per pass (7 × 7) |

Decision rule, on the linear probe's main metric (mean of seeds 0, 1, 2), kNN as a second reading. A
single-task difference under about 1.5 points is noise (1,000 test tiles; benv2 4,000).

| Outcome | Reading |
|---|---|
| A and B both rise with enlargement on most tasks | Pixel scale is a real cost. Plan the input fix next (enlarged training input or a smaller patch). |
| A rises, B is flat or falls | The gain comes from more tokens attending to each other, not from pixel scale alone. The remedy is still more tokens per tile (smaller patch), but windowed inference would not work. |
| A and B are flat above 224 px (within noise) | The current 224 px enlargement already gives what there is. Resolution is not the bottleneck; look at sensor and objective instead. |
| Scores fall above 224 px | Over-enlargement hurts (blurred input is outside the pretraining data). 224 px stays. |

## Out of scope

- The degraded high-resolution test (m-pv4ger, m-neontree, m-chesapeake blurred and downsampled). It
  separates resolution from sensor; it gets its own plan if this sweep shows a scale effect.
- The finetuned (LoRA) checkpoints and the web weights. Frozen satellite model only.
- Any fix: a FlexiViT-style patch resize, scale augmentation, cross-scale distillation, changes to `finetuning/`.
- The extra bands. RGB only (`--fixed-rgb`), as in the baseline.
- A different resize method. The existing bilinear resize with antialiasing is used for every size.
- Paired bootstrap intervals.

## Approach

Settings. Native tile sides are 64 px (m-eurosat, m-brick-kiln), 32 px (m-so2sat) and 120 px
(m-bigearthnet, benv2). Enlargement is S divided by the native side, so it differs by task and the table
reports it per row.

| Arm | `--size` S | `--window` | Tasks |
|---|---|---|---|
| A | native side rounded up to a multiple of 16 (64, 32, 128) | none | all five |
| A | 224 | none | all five — **already cached**, the current baseline, not re-run |
| A | 448 | none | all five |
| A | 896 | none | m-eurosat only (4,000 tiles; 3,136 tokens per tile is too slow elsewhere) |
| B | 112 (1 window) | 112 | all five |
| B | 224 (4 windows) | 112 | all five |
| B | 448 (16 windows) | 112 | all five |
| B | 896 (64 windows) | 112 | m-eurosat only |

Two small code changes make this runnable:

1. **Size and window in the feature folder name.** Today the name does not include `--size`, so a second size
   silently returns the cached 224 px features unless `--out` is changed by hand (noted in
   input-size-sweep.md). The tag gets `-size<S>` when S is not 224 and `-win<W>` when a window is set. With
   the defaults the name is unchanged, so every cached folder and every row of `results/summary.csv` keeps its
   name. This is the same pattern as `-imagenetnorm`, and it is the "size in the folder name" item that Phase 3
   of the diagnosis plan listed and did not build.
2. **`--window W`.** `extract_split` gets `window=None`. With a window, each batch `(B, C, S, S)` is cut into
   `(S/W)²` non-overlapping windows, the model runs on the windows, and `cls` and `patch_mean` are averaged
   over the windows of each tile. `W` must be a multiple of 16 and divide `S`. It works on all three extraction
   paths, because it sits after the dataset.

Evaluation is unchanged: `evaluate.py` (kNN once, linear probe seeds 0, 1, 2, `--multilabel` for m-bigearthnet
and benv2, default learning-rate grid as in the current baseline), then `compare_results.py` with the 224 px
tag as `--baseline` and each variant as `--finetuned`. No new script.

Alternatives not chosen:
- **Centre crop instead of windows for arm B.** Simpler (a dataset option), but the crop throws away most of
  the tile. On the multi-label tasks the labels describe the whole tile, so the score would fall for a reason
  that has nothing to do with scale. Windows keep all the pixels.
- **224 px windows.** Matches the usual 14 × 14 grid, but then arm B only exists at 448 px and above: two
  points, both beyond the current baseline. 112 px windows give three points on every task.
- **A separate `--out` per size**, as the 128 px run did. No code, but easy to get wrong, and the summary rows
  of different sizes would carry the same tag.

What this sweep cannot do:
- Arm B's windows do not attend to each other and each sees a smaller area, and the tile feature is an average
  over windows. So A and B at the same S differ in more than token count. The decision rule only uses the
  trend within each arm.
- It does not separate resolution from sensor. That is the degraded high-resolution test.
- A flat result says enlargement at inference does not help the frozen model. It does not say that training
  at a larger size would not.

## Files to change

| File | Change | Why |
|---|---|---|
| `benchmarking/features.py` | `extract_split(..., window=None)`; a small helper that cuts a batch into windows and averages the features per tile | Arm B |
| `benchmarking/scripts/extract_features.py` | `--window`; checks (multiple of 16, divides `--size`); `-size<S>` / `-win<W>` tag suffix at the three places a tag is built, through one helper; pass `window` to `cached_extract` | Run both arms without cache collisions |
| `benchmarking/tests/test_features.py` | New tests (Phase 1) | TDD |
| `docs/results/pixel-scale-sweep.md` | New: tables, which row of the decision rule applies, limits, reproduce commands | Persist the result |
| `docs/plans/multispectral-gain-diagnosis-ablations.md` | One progress-log entry linking the result | Keep the diagnosis record complete |
| `README.md` | Two lines on `--window` and the size/window suffix | So the run can be repeated |

`benchmarking/data_s2.py`, `evaluate.py`, `compare_results.py` and everything under `finetuning/` are not touched.

## Phases

### Phase 1: `--window` and size/window in the tag (code, about 60 lines plus tests)
- [x] Tests first, in `test_features.py`:
  - `extract_split` with `window` equal to the image size gives the same features as without a window.
  - `extract_split` with a 2 × 2 window layout equals the mean of the features of the four quadrants,
    extracted one by one; labels and row count are unchanged.
  - `--fixed-rgb --size 64` writes to `<model>-<weights>-fixedrgb-size64`; with `--window 32` to
    `...-fixedrgb-size64-win32`; `--size 224` (and no `--size`) still writes to `...-fixedrgb`. The size 64 and
    size 64 + window features differ.
  - The suffix is also added on the `--adapter` path and the percentile-RGB path (name check only).
  - `parse_args` rejects a window that is not a multiple of 16 or does not divide `--size`.
- [x] Changes: the two code files in the table above.
- [x] Verify: `.venv/bin/pytest -q` (full suite; before: 216 passed, 1 skipped). Report pass/fail counts.

### Phase 2: Extraction and probes (runs only, no code)
- [x] Timing check first: m-eurosat at 448 px whole and at 896 px whole, a few batches. If any setting in the
      table would take more than about 3 hours for one task, stop and ask before running it.
- [x] Extract the settings in the table with `--fixed-rgb`, satellite weights, `--norm sat` (benv2 from
      `--gb2-dir`). Batch size lowered for 448 px and above.
- [x] Evaluate as the baseline was: kNN once, linear probe seeds 0, 1, 2; `--multilabel` for m-bigearthnet and
      benv2; default learning-rate grid. Note any run that picks the top of the grid.
- [x] Verify: the 224 px rows printed by `compare_results.py` match the Satellite column of
      `docs/results/sat-vs-web-backbone.md` to the digit (nothing was re-run or overwritten). The new
      m-bigearthnet 128 px row matches `docs/research/input-size-sweep.md` (Baseline 128) within seed noise.
      Logs in `results/logs/<task>-pixelscale.log`.
- Tests: none added; no code changes in this phase.

### Phase 3: Write up
- [x] `compare_results.py --baseline <224 tag> --finetuned <variant tag>` per variant. The column headers say
      "Baseline" and "Finetuned"; the write-up relabels them by size and arm.
- [x] Write `docs/results/pixel-scale-sweep.md`: one table per arm (task, S, enlargement, tokens per pass,
      kNN, linear), a chart of linear-probe score against enlargement, the row of the decision rule that
      applies, limits, reproduce commands.
- [x] Add the progress-log entry to the diagnosis plan and the two README lines.
- [x] Verify: `.venv/bin/pytest -q` once more (docs only, expected unchanged).
- Tests: none added.

## Risks

- **Existing results change by accident.** With the defaults the tag must stay as it is. Covered by the tag
  test (`--size 224` keeps the old name) and the digit-for-digit check in Phase 2.
- **Old features under a wrong name.** `features/size128/` holds 128 px features in a folder without a size
  suffix. This plan does not read it; the 128 px setting is extracted again under the new name.
- **Run time and memory.** 448 px is 784 tokens per tile, 896 px is 3,136. The timing check and the 3-hour
  rule cover this; 896 px is limited to m-eurosat for the same reason.
- **Window averaging is wrong.** A reshape that mixes tiles would still give plausible features. The quadrant
  test compares against windows extracted one by one.
- **Tiny grids.** At native size m-so2sat is a 2 × 2 patch grid and m-eurosat 4 × 4. These points are the
  "no enlargement" end of arm A and are expected to be poor; the write-up says how few tokens they have.
- **Over-reading.** One model, RGB only, small test sets, arms that differ in more than one thing. The
  write-up states these under "Limits".

## Open questions

Answered at approval (2026-12-18): the default in each question below was accepted — all five tasks at
448 px, 896 px on m-eurosat only, 112 px windows, the decision rule as written, the size suffix on all three
extraction paths.

1. **Tasks at 448 px.** All five (my default), or only m-eurosat, m-so2sat and m-bigearthnet (one per native
   size) to roughly halve the run time?
2. **896 px on m-eurosat only** — acceptable, or do you want it on m-bigearthnet too if the timing check
   allows?
3. **Windows of 112 px for arm B** (7 × 7 tokens per pass, three points per task), or 224 px windows (the
   usual 14 × 14 grid, but only two points, both above the current baseline)?
4. **Is the decision rule acceptable** (1.5 points as the noise floor, trend within each arm)?
5. **Size suffix on all three extraction paths** (my default, for consistency), or only on `--fixed-rgb`?

## Progress log

(Filled in during implementation: phase, date, result, notes.)

- **Phase 1, 2026-12-18:** `--window` and the `-size<S>` / `-win<W>` folder suffix added. `.venv/bin/pytest -q`
  → 219 passed, 1 skipped (baseline 216 passed, 1 skipped). Three tests added. Deviation, agreed before the
  change: four existing tests in `test_features.py` run with `--size 32`, so their expected folder names now
  end in `-size32`; no other assertion changed. Those four cover the suffix on the `--adapter` and
  percentile-RGB paths, so no separate name-only test was written. With `--norm imagenet` the size suffix
  comes last (`...-fixedrgb-imagenetnorm-size32`). Not yet run on real data.
- **Phase 2, started 2026-12-18 (running):** timing on MPS, images per second: 224 px 11.4, 448 px 3.0 (whole
  and windows), 896 px 0.6. The slowest single setting is benv2 at 448 px, about 2.6 hours, so the 3-hour rule
  is not triggered; the whole sweep is about 23 hours. First check on m-eurosat, seed 0, linear probe: 64 px
  92.20, 112 px 93.30 (224 px baseline: 95.23 mean of three seeds). The full sweep runs from a driver script
  that can be restarted (cached features and finished probe runs are skipped); order: m-eurosat up to 448 px,
  the small sizes of the other four tasks, 448 px per task, 896 px on m-eurosat last. Logs:
  `results/logs/<task>-pixelscale.log`.
- **Phase 2, change of scope, 2026-12-18 (decided by the user while the sweep was running):** benv2 at 448 px
  (both arms) and m-eurosat at 896 px (both arms) are dropped to save about 9 hours. Reasons: m-eurosat is
  already flat from 224 to 448 px, and benv2 has the same tile size and label type as m-bigearthnet. benv2
  keeps its three small settings. These two were the last items in the run order, so the sweep is stopped
  when it reaches them.
- **Phase 2, paused 2026-12-18 18:58 (on the user's request):** the sweep was stopped after m-bigearthnet at
  448 px whole tile finished (extraction and three probe runs). Done: every small setting on all five tasks,
  m-eurosat at 448 px (both arms), m-bigearthnet at 448 px whole. Not run yet: m-bigearthnet 448 px windows,
  m-so2sat 448 px (both arms), m-brick-kiln 448 px (both arms). No run failed. To resume, restart the driver;
  it skips what is cached.
- **Phase 2, closed 2026-12-20 (on the user's request, not resumed):** the 448 px settings of m-so2sat and
  m-brick-kiln and the 448 px windows of m-bigearthnet were not run. The boxes above are checked for what was
  run; the result document lists what was not. The 224 px rows match the Satellite column of
  sat-vs-web-backbone.md to the digit on all five tasks; the m-bigearthnet 128 px row matches
  input-size-sweep.md to the digit. Some runs pick the top of the learning-rate grid (listed in the result).
- **Phase 3, 2026-12-20:** `docs/results/pixel-scale-sweep.md` written. Reading: native size to 224 px helps
  by 1 to 3 points, 224 to 448 px is flat (two tasks), windows show no gain from pixel scale on three of five
  tasks; between the rows "A rises, B flat or falls" and "flat above 224 px" of the decision rule.
  Deviations: the tables were read from `results/summary.csv` directly, not through `compare_results.py` per
  variant; the chart is one extra file, `docs/results/pixel-scale-sweep.png`, drawn with a one-off script that
  is not in the repository. Progress-log entry added to the diagnosis plan, two README lines added.
