# Plan: finetuning run with patch size 8, trainable RGB patch embedding, no anchor loss

- **Date:** 2026-12-20
- **Research:** none new. Background: [ablation-results.md](../results/ablation-results.md) (A9, no anchor),
  [pixel-scale-sweep.md](../results/pixel-scale-sweep.md) (more tokens per tile)
- **Status:** Done (run finished 2026-12-21; evaluation is a follow-up)

## Goal

- `train.py` trains without the anchor loss unless asked: `--anchor-weight` defaults to 0.
- `train.py` has a `--patch-size` option. With `--patch-size 8` the RGB patch embedding and the extra-band
  patch embedding both use 8 × 8 px patches, so a 128 px MMEarth tile gives 16 × 16 tokens instead of 8 × 8.
- A new run is training with: no anchor loss, RGB patch embedding trainable (`--train-rgb`), patch size 8,
  and every other setting as run A9 (SAT ViT-L weights, LoRA rank 16 in the first 3 blocks, no band dropout,
  KoLeo 0.1, 2,000 steps, warmup 200, batch 16, lr 2e-4, seed 0, MLflow experiment `ablations`).
- `extract_features.py --adapter` can rebuild a patch-8 run, so the run can be evaluated later.

## Out of scope

- Evaluating the new run on GEO-Bench (a follow-up; the input size for a patch-8 model is its own decision,
  224 px gives 28 × 28 tokens and about 4 times the extraction cost).
- Removing the anchor code. The flag and the measurement stay, so A0 can still be reproduced with
  `--anchor-weight 1`.
- Other ablation runs (A1 to A8, A10), a second seed.

## Approach

**Patch size 8 from a 16 px pretrained kernel.** The 8 px RGB kernel is the pretrained 16 px kernel with each
2 × 2 block of weights summed; the bias is copied. This is exact, not an approximation: a patch-8 model with
this kernel on a tile gives the same tokens as plain DINOv3 (patch 16) on the same tile enlarged 2× by
nearest neighbour. DINOv3's RoPE positions are normalised per axis to [−1, 1], so the 16 × 16 grid gets the
same positions in both cases. So step-0 equality with DINOv3 still holds and stays testable, now against the
enlarged tile. The extra-band kernel is a zero-initialised 8 × 8 conv, as today at 16 × 16.

Alternatives not chosen: bicubic resize of the kernel (no exact equality at step 0, nothing to test against);
enlarging the training tiles to 256 px with patch 16 (same token count, but the kernel cannot learn anything
finer than 2 × 2 px blocks, and the user asked for patch 8).

**Hold-out anchor distance.** With weight 0 the anchor distance is still measured without gradient, as in
A9. At patch 8 the reference (patch 16) must see the tile enlarged 2× by nearest neighbour, otherwise its
token grid (8 × 8) does not match the student's (16 × 16). `compute_loss` does this when the two models'
patch sizes differ. The distance is then exactly 0 at step 0, as today.

**Default.** `--anchor-weight` in `train.py` and `anchor_weight` in `compute_loss` both default to 0.

**Cost.** 4 times the tokens per tile. A9 took 50 minutes on MPS; expect roughly 3.5 to 4.5 hours. A 5-step
smoke run before the real run measures the time per step and checks memory.

## Files to change

| File | Change | Why |
|---|---|---|
| `finetuning/model.py` | `build_model(..., patch_size=None)`; a helper that swaps the RGB conv for the summed 8 px one and sets `patch_size` on the patch embedding and the backbone | patch size 8 for all bands |
| `finetuning/tests/test_model.py` | new tests (Phase 1) | |
| `finetuning/objective.py` | reference sees the tile enlarged when patch sizes differ; `anchor_weight` default 0 | anchor measurement at patch 8; new default |
| `finetuning/tests/test_objective.py` | new tests; existing tests that rely on the default 1.0 get `anchor_weight=1.0` written out | |
| `finetuning/scripts/train.py` | `--patch-size` (default: the backbone's), passed to `build_model`, added to `RESUME_KEYS` (old runs: default 16); `--anchor-weight` default 0; docstring | the run |
| `finetuning/tests/test_train.py` | new tests; three existing tests that rely on the default anchor weight get `--anchor-weight 1` or the new expected value | |
| `benchmarking/scripts/extract_features.py` | `load_adapted` passes `config.get("patch_size")` to `build_model` | later evaluation |
| `benchmarking/tests/test_features.py` | one new test | |
| `README.md` | the new option and default | |
| `docs/results/ablation-results.md` | reproduce command of A9 unchanged (it passes `--anchor-weight 0`); one note that A0 now needs `--anchor-weight 1` | default changed |

`finetuning/model.py`, `finetuning/objective.py` and their tests are under the line-by-line review rule: the
exact code is shown in chat and approved before it is written.

## Phases

### Phase 1: patch size in the model (`model.py`)
- [x] Tests first (`test_model.py`):
  - with `patch_size=8` the RGB and extra kernels are 8 × 8 with stride 8, and `model.patch_size == 8`
  - step 0: the patch-8 model on a 12-band tile equals the plain backbone on the RGB tile enlarged 2× by
    nearest neighbour (CLS and patch tokens)
  - `patch_size=None` and `patch_size=16` leave the model as today (existing tests unchanged)
  - a patch size that does not divide 16 (for example 6) raises `ValueError`
  - with `train_rgb=True` the 8 px RGB kernel is trainable and round-trips through
    `trainable_state_dict` / `load_trainable_state_dict`; loading it into a patch-16 model fails
- [ ] Changes: `build_model` and the helper, about 25 lines.
- [ ] Verify: `.venv/bin/pytest -q`

### Phase 2: objective (`objective.py`)
- [x] Tests first (`test_objective.py`):
  - `compute_loss` with a patch-8 student and a patch-16 reference runs, and the anchor part is 0 at step 0
  - with the default arguments the anchor part has no gradient and does not enter the loss
  - existing tests that use the default anchor weight of 1.0: pass `anchor_weight=1.0` explicitly, assertions
    unchanged (the list is shown before editing)
- [ ] Changes: enlarge the reference input when patch sizes differ (about 5 lines); default 0; docstring.
- [ ] Verify: `.venv/bin/pytest -q`

### Phase 3: training script and adapter loading
- [x] Tests first:
  - `test_train.py`: three steps with `--patch-size 8 --train-rgb` write a checkpoint whose RGB and extra
    kernels are 8 × 8, `config.json` holds `patch_size`, the first logged anchor is 0; resume with a different
    `--patch-size` is rejected; resume of a run saved without `patch_size` works at 16; the default
    `anchor_weight` in `config.json` is 0
  - existing: `test_three_steps_...` and `test_holdout_check_is_logged_...` assert anchor ≈ 0 at step 0 (still
    true, no change expected); `test_tracked_run_logs_settings...` expects `anchor_weight == "1.0"` → `"0.0"`
  - `test_features.py`: `load_adapted` rebuilds a patch-8 run
- [ ] Changes: `train.py`, `extract_features.py`, `README.md`, note in `ablation-results.md`.
- [ ] Verify: `.venv/bin/pytest -q`

### Phase 4: start the run
- [ ] Smoke: 5 steps with `--out` in the scratchpad, to read seconds per step and check memory on MPS.
- [ ] Start in the background, log to `results/logs/train-lora3-rgbtrain-patch8-nodrop-noanchor.log`:

```bash
python finetuning/scripts/train.py --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
    --out weights/finetuned/lora3-rgbtrain-patch8-nodrop-noanchor --device mps --lora-blocks 3 --train-rgb \
    --patch-size 8 --micro-batch 4 --steps 2000 --warmup 200 --eval-every 200 --save-every 200 \
    --mlflow-experiment ablations
```

(`--micro-batch 4` was added on 2026-12-21, see the progress log: batch 16 in one pass does not fit in 16 GB.)

- [ ] Verify: step 1 and the step-200 hold-out line are in the log; hold-out anchor distance at step 0 region
  is near 0; MLflow run exists.

## Risks

- **Step-0 equality broken by the kernel change.** Covered by the equality test against the enlarged tile.
- **Two changes in one run.** Patch 8 and trainable RGB change together, so a difference from A9 cannot be
  assigned to either one. Separating them needs one more run (patch 8 with RGB frozen, or patch 16 with RGB
  trainable).
- **Memory or time on MPS** at 256 tokens per tile with batch 16. Checked by the smoke run; if it does not
  fit, I stop and ask rather than change the batch size.
- **Default change affects old commands.** A command without `--anchor-weight` now trains without anchor.
  The A0 reproduce note is updated. A resumed run is not protected today, because `anchor_weight` is not
  checked on `--resume`: see open question 4.
- **Patch-16 runs unchanged.** `patch_size=None` takes today's code path; all existing tests stay.

## Open questions

None. Answered on 2026-12-20:

1. 8 px RGB kernel: summed 2 × 2 blocks of the pretrained 16 px kernel.
2. The anchor loss is not deleted: default weight 0, flag and no-gradient measurement kept.
3. Run name: `lora3-rgbtrain-patch8-nodrop-noanchor`.
4. `anchor_weight` is added to `RESUME_KEYS` (Phase 3). A run saved before this change has it in its
   `config.json` already, so no default is needed for old runs.
5. Existing tests that rely on the old default are changed only by writing `anchor_weight=1.0` /
   `--anchor-weight 1` out; the MLflow parameter test gets the new expected value `"0.0"`.

## Progress log

- **Phase 1, 2026-12-20: done.** `set_patch_size` and the `patch_size` argument of `build_model` in
  `finetuning/model.py`; six new tests (10 cases) in `test_model.py`, no existing test changed. The step-0
  test at patch 8 compares with a tolerance of 1e-4, not bit-equality: the 2 × 2 sums are added in a
  different order than inside the 16 px conv. `.venv/bin/pytest -q` → 229 passed, 1 skipped (before: 219
  passed, 1 skipped). The code was drafted and run in the scratchpad and approved in chat before writing.
- **Phase 2, 2026-12-21: done.** `finetuning/objective.py`: `anchor_weight` defaults to 0; when the student's
  patch size is smaller than the reference's, the reference sees the RGB tile enlarged by nearest neighbour.
  Two new tests in `test_objective.py`. Deviation from the plan: no existing test had to be changed, all 23
  pass with the new default (they pass the weight explicitly or check the anchor at step 0, where it is 0).
  `test_gradients_reach_only_the_student_adapters` and `test_a_few_steps_on_a_fixed_batch_lower_the_loss`
  use the default, so they now run without the anchor term. `.venv/bin/pytest -q` → 231 passed, 1 skipped.
  Drafted and run in the scratchpad and approved in chat before writing. `train.py` still passes its own
  default of 1.0 until Phase 3.
- **Phase 3, 2026-12-21: done.** `train.py`: `--patch-size` (default None = the backbone's own, saved as
  null), `--anchor-weight` default 0, both in `RESUME_KEYS`; `extract_features.py`: `load_adapted` passes the
  run's `patch_size`. Five new tests in `test_train.py`, one in `test_features.py`. Existing tests changed:
  the MLflow parameter test expects `anchor_weight == "0.0"` (was `"1.0"`, agreed); the helper `make_run` in
  `test_features.py` got an optional `patch_size` argument (default behaviour unchanged). README and the A0
  note in `ablation-results.md` updated. Deviation: a run without `--patch-size` saves `patch_size: null`,
  not 16, so `--resume` with `--patch-size 16` on such a run is rejected although the model is the same.
  `.venv/bin/pytest -q` → 237 passed, 1 skipped (after Phase 2: 231 passed, 1 skipped).
- **Phase 4 smoke run, 2026-12-21: batch 16 at patch 8 does not fit on this machine (16 GB, MPS).** Six steps
  ran correctly (anchor 2.7e-08 at step 1, hold-out check written) but took about 105 s per step, with the
  swap almost full. With `--batch-size 4` a step takes 1.3 s and the peak memory footprint is 7.4 GB, of
  which roughly 3.6 GB is the three models; so batch 16 needs about 19 GB. The cause is the 4 times larger
  token count: activations for the backward pass are kept for all 24 blocks, since LoRA sits in the first 3.
  The real run is not started. Waiting for a decision on how to fit it (see chat): gradient accumulation,
  gradient checkpointing, a smaller batch, or another machine.
- **Plan update, 2026-12-21: gradient accumulation (chosen in chat).** New option `--micro-batch M` in
  `train.py`: the batch of a step (still `--batch-size`, so the same tiles and masks per step as before) runs
  in passes of M tiles; each pass's loss is weighted by its share of the batch and its gradient added before
  the one update. In `RESUME_KEYS`; runs saved without it resume with the whole batch. Only difference from
  one pass: KoLeo (weight 0.1) compares the M tiles of a pass, not the whole batch. Five new tests in
  `test_train.py` (a micro-batch of the whole batch is bit-identical; without KoLeo micro-batches match the
  whole batch within 1e-4; a micro-batch that does not divide the batch; resume; old runs). README updated.
  `.venv/bin/pytest -q` → 242 passed, 1 skipped.
- **Smoke run with `--micro-batch 4`, 2026-12-21:** patch 8, batch 16, six steps on MPS: 5.2 s per step, peak
  memory footprint 7.6 GB, anchor 2.7e-08 at step 1. A hold-out check (8 batches) takes about 70 s. Estimate
  for 2,000 steps with 10 checks: about 3.1 hours. The real run is not started yet.
- **Phase 4, 2026-12-21 08:17: run started.** `weights/finetuned/lora3-rgbtrain-patch8-nodrop-noanchor`, with
  the command of Phase 4 (`--micro-batch 4`), in the background under `caffeinate -i`; log in
  `results/logs/train-lora3-rgbtrain-patch8-nodrop-noanchor.log`, MLflow experiment `ablations`. 1,082,368
  trainable values (LoRA 294,912, extra-band kernel 589,824, RGB kernel and bias 197,632). Step 1: anchor
  2.7e-08; step 10 after 54.7 s. Expected to finish about 3 hours after the start. Not yet verified: the
  step-200 hold-out line, and the finished run. If interrupted: the same command with `--resume`.
- **Phase 4, 2026-12-21 11:54: run finished.** 2,000 steps, checkpoint at step 2000 with 8 × 8 RGB and
  extra-band kernels, no error in the log. Logged duration 12,968 s (3 h 36 min), of which about 36 min was
  the Mac asleep with the lid closed (10:04 to 10:40, between steps 1190 and 1200); the process continued by
  itself. Hold-out at step 2000 (A9 at patch 16 in brackets; token grids differ, so not like for like): CLS
  0.034 (0.037), patch 0.164 (0.167), KoLeo 0.052 (0.103), anchor distance 0.276 (0.247), effect of the extra
  bands on the teacher 0.153 (0.489). The extra bands change the teacher's features about a third as much as
  in A9; not investigated. Not done: GEO-Bench evaluation, commit.
- **Evaluation, 2026-12-21 (follow-up, asked in chat): done.** Teacher at step 2000 on m-eurosat, m-so2sat
  and m-bigearthnet, as A9. Result in [ablation-results.md](../results/ablation-results.md), section "Extra
  run P8": equal to A9 on m-eurosat, below A9 on m-so2sat (kNN −5.0, linear −1.9) and on all four
  m-bigearthnet numbers (−1.1 to −3.2). No code changed. Not committed.
