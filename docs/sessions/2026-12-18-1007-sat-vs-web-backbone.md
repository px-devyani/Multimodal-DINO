# Satellite vs web DINOv3 backbone: is the 0.6 m pretraining a problem at 10 m?

- **Date:** 2026-12-18 10:07 (work done 2026-12-17)
- **Plan:** [backbone-resolution-mismatch-sat-vs-web.md](../plans/backbone-resolution-mismatch-sat-vs-web.md)
- **Status:** Done

## Goal
Find out whether DINOv3-SAT's pretraining on 0.6 m imagery still gives an advantage on 10 m Sentinel-2, by
running the frozen web ViT-L/16 (LVD-1689M) next to the frozen satellite ViT-L/16 on the five Sentinel-2
classification tasks, RGB only.

## What changed
- `extract_features.py` has a `--norm {sat,imagenet}` option for the `--fixed-rgb` path, so the web weights
  get the ImageNet mean/std they were trained with. The default is `sat`, and existing feature folders keep
  their names; `--norm imagenet` writes to a folder ending in `-imagenetnorm`.
- `GeoBenchS2` takes the RGB mean and std as arguments (default: the satellite values) instead of having the
  satellite values fixed.
- The web model was run on m-eurosat, m-brick-kiln, m-so2sat, m-bigearthnet and benv2 with the same probes
  and seeds as the satellite baseline. The result is written up in `docs/results/sat-vs-web-backbone.md`.
- Result: mixed. Web is ahead on m-so2sat (+5.95 linear, +6.69 kNN) and m-eurosat (+0.60 linear, +7.60 kNN).
  Satellite is ahead on m-brick-kiln, m-bigearthnet and benv2 by 1.2 to 1.7 points on the linear probe's main
  metric (3.9 on m-bigearthnet mAP). The 0.6 m pretraining gives at most a small advantage at 10 m; the test
  does not say whether resolution is the reason.

## Important files edited
| File | What changed and why |
|---|---|
| `benchmarking/scripts/extract_features.py` | `--norm` option, tag suffix when not the default, rejected without `--fixed-rgb` |
| `benchmarking/data_s2.py` | `GeoBenchS2` takes `rgb_mean` / `rgb_std`; default unchanged |
| `benchmarking/data.py` | `IMAGENET_MEAN`, `IMAGENET_STD` |
| `benchmarking/tests/test_data_s2.py`, `benchmarking/tests/test_features.py` | one new test each |
| `docs/results/sat-vs-web-backbone.md` | new: result, table, checks, limits, reproduce commands |
| `docs/plans/backbone-resolution-mismatch-sat-vs-web.md` | new: the plan, with its progress log; Status Done |
| `docs/plans/multispectral-gain-diagnosis-ablations.md` | one progress-log entry linking the result |
| `README.md` | two lines on the web checkpoint and `--norm imagenet` |

## Decisions and trade-offs
- An explicit `--norm` option, not a normalisation picked from the weights file name: it is visible, and it
  allows the check of the web model with satellite normalisation.
- Web weights from Meta's download form (the Hugging Face converter only handles the satellite variant).
- ViT-S/16 and ViT-S+/16 web weights were downloaded first by mistake and not used: a small web model against
  a large satellite model would mix model size with pretraining data.
- Deviation from the plan: the multi-label probes used the default learning-rate grid, not the wide one,
  because the current baseline uses the default grid with the summed loss (commit 9955777). A grid up to 20
  for the web model on m-bigearthnet picked the same values.
- The mean linear-probe difference (+0.5 for web) is carried by m-so2sat, so the result is reported as mixed,
  not as "level".

## Tests
- Added: `test_rgb_mean_and_std_can_be_replaced_and_the_extra_bands_do_not_change` (`test_data_s2.py`) and
  `test_norm_imagenet_gets_its_own_feature_folder_and_only_works_with_fixed_rgb` (`test_features.py`), both
  written before the code.
- `.venv/bin/pytest -q` → 216 passed, 1 skipped (before the session: 214 passed, 1 skipped).

## Follow-ups / open issues
- The resolution question is still open. The test that isolates it is the pixel-scale sweep: enlarge a fixed
  ground footprint 1× to 8× at a fixed patch grid, satellite model only. Not planned yet.
- An RGB-only LoRA finetune on 10 m data would test whether adapting the RGB path helps. Not planned yet.
- No paired intervals; test sets are about 1,000 tiles (benv2: 4,000).
- Not in git: features, `results/summary.csv`, logs (`results/logs/<task>-satvsweb.log`), and the weights.
  `weights/` also holds the two unused ViT-S files, and torch copied the web ViT-L file (1.1 GB) to
  `~/.cache/torch/hub/checkpoints/`.
