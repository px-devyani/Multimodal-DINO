# Patch-8, trainable-RGB, no-anchor finetuning run (P8)

- **Date:** 2026-12-21 15:56 (work from 2026-12-20 to 2026-12-21)
- **Plan:** [finetuning-patch8-rgb-unfrozen-noanchor.md](../plans/finetuning-patch8-rgb-unfrozen-noanchor.md)
- **Status:** Done

## Goal
Train a finetuned model with no anchor loss (and make that the default), the RGB patch embedding trainable and
patch size 8 for all bands, every other setting as run A9; then evaluate it as A9 was.

## What changed
- `train.py` trains without the anchor loss unless `--anchor-weight` is set; the anchor distance is still
  logged. The anchor code is kept.
- New `--patch-size` option: with 8, the RGB and extra-band patch embeddings use 8 px patches. The 8 px RGB
  kernel is the pretrained 16 px kernel with each 2 × 2 block of weights summed, so at step 0 the model equals
  plain DINOv3 on the RGB tile enlarged 2× by nearest neighbour.
- New `--micro-batch` option: a batch runs in passes of M tiles whose gradients are added before the one
  update. Needed because patch 8 with batch 16 in one pass needs about 19 GB and the machine has 16 GB.
- `--resume` now also checks the patch size, the anchor weight and the micro-batch.
- `extract_features.py --adapter` rebuilds a patch-8 run.
- Run P8 (`weights/finetuned/lora3-rgbtrain-patch8-nodrop-noanchor`) was trained for 2,000 steps and its
  teacher evaluated on m-eurosat, m-so2sat and m-bigearthnet.
- Result: P8 equals A9 on m-eurosat and is below A9 on m-so2sat (kNN −5.0, linear −1.9) and on all four
  m-bigearthnet numbers (−1.1 to −3.2). Written up in `docs/results/ablation-results.md`, section "Extra run
  P8".

## Important files edited
The code, tests, README and plan were committed during the session in `3b1f5ab`; the results section and the
last plan-log entry are in this session's commit.

| File | What changed and why |
|---|---|
| `finetuning/model.py` | `set_patch_size`; `build_model` takes `patch_size` |
| `finetuning/objective.py` | `anchor_weight` defaults to 0; the reference sees the tile enlarged when the student's patch size is smaller |
| `finetuning/scripts/train.py` | `--patch-size`, `--micro-batch`, `--anchor-weight` default 0, three more resume checks |
| `benchmarking/scripts/extract_features.py` | `load_adapted` passes the run's `patch_size` |
| `finetuning/tests/test_model.py`, `test_objective.py`, `test_train.py`, `benchmarking/tests/test_features.py` | new tests, see Tests |
| `README.md` | the new options and the new default |
| `docs/results/ablation-results.md` | A0 reproduce note; new section "Extra run P8" with the result table and limits |
| `docs/plans/finetuning-patch8-rgb-unfrozen-noanchor.md` | the plan and its progress log |

## Decisions and trade-offs
- 8 px kernel by summing 2 × 2 blocks, not bicubic resize or random init: step-0 equality with DINOv3 stays
  exact and testable. The patch-8 step-0 test uses a tolerance of 1e-4, not bit-equality.
- "Remove the anchor from the default" was done as default weight 0 with the flag kept, so A0 can be
  reproduced with `--anchor-weight 1`.
- Gradient accumulation was chosen over gradient checkpointing, a smaller batch or another machine. Only
  difference from one pass: KoLeo (weight 0.1) compares 4 tiles per pass, not 16.
- `--micro-batch` splits the batch of a step instead of multiplying it, so the tiles and masks per step are
  the same as without it.
- Deviation: a run without `--patch-size` saves `patch_size: null`, not 16, so resuming it with
  `--patch-size 16` is rejected although the model is the same.
- Deviation: no existing objective test had to be changed for the new default; the plan expected some.
- The code in `model.py` and `objective.py` was drafted in the scratchpad and approved in chat before writing.
- Evaluation at 224 px (28 × 28 tokens for P8), as for A9; P8 was trained at 16 × 16 tokens.
- P8 is an extra run, not one of the eleven planned ablation runs.

## Tests
- Added: 6 in `test_model.py` (10 cases), 2 in `test_objective.py`, 10 in `test_train.py`, 1 in
  `test_features.py`.
- Changed: `test_tracked_run_logs_settings_and_every_step_to_mlflow` expects `anchor_weight == "0.0"` (was
  `"1.0"`, agreed); the helper `make_run` in `test_features.py` got an optional `patch_size` argument.
- `.venv/bin/pytest -q --ignore benchmarking/tests/test_panopticon.py` → 242 passed, 1 skipped (start of the
  session: 219 passed, 1 skipped).
- Plain `.venv/bin/pytest -q` stops with a collection error in `benchmarking/tests/test_panopticon.py`, an
  untracked file from other work in the same checkout, not part of this session.

## Follow-ups / open issues
- P8 changes three things against A9 at once (patch size, trainable RGB, KoLeo over 4 tiles), so the cause of
  the lower scores is not known. Runs that would separate them: patch 16 with trainable RGB; P8 evaluated at
  112 px (the 196 tokens per tile the baseline and A9 see), which needs no retraining.
- The extra bands change P8's teacher features about a third as much as A9's (0.153 against 0.489); not
  investigated.
- One training seed; the m-bigearthnet linear probe picks the top of the learning-rate grid on all seeds.
- Batch 16 in one pass at patch 8 does not fit in 16 GB; feature extraction at patch 8 took 13, 126 and 78
  minutes for the three tasks.
- `caffeinate -i` does not stop lid-close sleep: the training paused for about 36 minutes.
- Not in git: the run folder, features, `results/summary.csv`, the logs
  (`results/logs/train-lora3-rgbtrain-patch8-nodrop-noanchor.log`, `results/logs/<task>-patch8.log`). The
  evaluation driver script was in the session scratchpad and is not kept; the commands are in the results
  document.
- Not committed here, from other work: `benchmarking/tests/test_panopticon.py`.
