# Pixel-scale sweep on the frozen backbone: does DINOv3-SAT want Sentinel-2 tiles enlarged?

- **Date:** 2026-12-20 10:21 (code and runs on 2026-12-18)
- **Plan:** [pixel-scale-sweep-frozen-backbone.md](../plans/pixel-scale-sweep-frozen-backbone.md)
- **Status:** Partially done (stopped early on request: 448 px ran on two of five tasks)

## Goal
Find out whether the frozen DINOv3-SAT ViT-L/16 is held back on 10 m Sentinel-2 because objects are too small
in pixels, by showing the same RGB tile at different sizes: as a whole tile, and cut into 112 px windows whose
features are averaged.

## What changed
- `extract_features.py` has a `--window W` option: the resized image is cut into `W` px windows, the model
  runs on each, and the features are averaged per image.
- The feature folder name now ends in `-size<S>` when `--size` is not 224 and in `-win<W>` with a window, on
  all three extraction paths. At 224 px without a window the name is unchanged, so existing folders and
  result rows keep their names.
- The sweep was run on m-eurosat, m-brick-kiln, m-so2sat, m-bigearthnet and benv2 at native size, 112 px and
  224 px; at 448 px on m-eurosat (both arms) and m-bigearthnet (whole tile). Written up in
  `docs/results/pixel-scale-sweep.md` with a chart.
- Result: native size to 224 px gains 1 to 3 points on the linear probe (clear on m-eurosat, in mAP on
  m-bigearthnet and benv2, within noise on m-brick-kiln and m-so2sat). 224 to 448 px is flat on the two tasks
  run. With tokens per pass fixed, pixel scale gives no gain on three of five tasks. The 224 px input the
  baseline uses already captures what enlargement gives the frozen model; the cost at native size comes mostly
  from the coarse token grid.

## Important files edited
| File | What changed and why |
|---|---|
| `benchmarking/features.py` | new `extract_windows`; `extract_split` takes `window=None` |
| `benchmarking/scripts/extract_features.py` | `--window` with its check, `size_suffix` for the folder name, `window` passed to `cached_extract` |
| `benchmarking/tests/test_features.py` | three new tests; expected folder names updated in four existing tests |
| `docs/results/pixel-scale-sweep.md`, `.png` | new: result, tables, checks, what was not run, limits, reproduce commands; chart |
| `docs/plans/pixel-scale-sweep-frozen-backbone.md` | new: the plan, with its progress log; Status Done, stopped early |
| `docs/plans/multispectral-gain-diagnosis-ablations.md` | one progress-log entry linking the result |
| `README.md` | two lines on `--window` and the size/window suffix |

## Decisions and trade-offs
- Windows, not a centre crop, for the fixed-token arm: a crop discards most of the tile, and on the
  multi-label tasks the score would fall for a reason unrelated to scale.
- 112 px windows (7 × 7 tokens per pass), not 224 px: three points per task instead of two.
- Four existing tests run with `--size 32`, so their expected folder names now end in `-size32`. Agreed before
  the change; no other assertion in them changed.
- Scope cut while the sweep ran, decided by the user: benv2 at 448 px and m-eurosat at 896 px dropped, then
  the sweep paused after m-bigearthnet 448 px whole tile and not resumed. About 4 of the planned 23 hours ran.
- The tables were read from `results/summary.csv` directly, not through `compare_results.py` per variant.
- The chart is an extra file, drawn with a one-off script that is not in the repository.

## Tests
- Added in `test_features.py`: `test_extract_split_with_a_window_of_the_image_size_changes_nothing`,
  `test_extract_split_with_windows_averages_the_features_of_each_images_windows`,
  `test_size_and_window_are_in_the_feature_folder_name_except_at_the_default_size`, written before the code.
- Changed (expected folder names only): the end-to-end, `--adapter`, `--fixed-rgb` and `--norm imagenet` tests.
- `.venv/bin/pytest -q` → 219 passed, 1 skipped (before the session: 216 passed, 1 skipped).

## Follow-ups / open issues
- Not run: 448 px on m-so2sat and m-brick-kiln (both arms) and the 448 px windows on m-bigearthnet. "Flat
  above 224 px" rests on two tasks. The driver script was in the session scratchpad and is not kept; the
  commands are in the result document.
- Some m-bigearthnet and m-brick-kiln runs pick the top of the learning-rate grid; the window runs were not
  checked with a wider grid.
- Untested: whether finetuning with more tokens per tile (enlarged training input, or a smaller patch) helps.
  LoRA trains at 8 × 8 tokens per tile, the regime that costs 1 to 3 points here.
- The degraded high-resolution test, which separates resolution from sensor, is not planned.
- No paired intervals. Features, `results/summary.csv` and logs (`results/logs/<task>-pixelscale.log`) are not
  in git.
