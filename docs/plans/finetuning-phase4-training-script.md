# Plan: Finetuning Phase 4 in detail: the training script
- **Date:** 2026-12-15
- **Parent plan:** `docs/plans/finetuning-lora-zero-init-mmearth.md` (this file expands its "Phase 4")
- **Research:** `docs/research/finetuning-objective-hyperparameters.md` (optimiser row)
- **Status:** Done (2026-12-15)
- **Draft code for review:** `docs/plans/finetuning-phase4-code-draft.md` (run in the scratchpad; not in the project yet)

## Goal
- One command finetunes DINOv3 on MMEarth with the Phase 2 model and the Phase 3 loss, and writes a small
  checkpoint, the settings and a loss log to `weights/finetuned/<run>/`.
- A stopped run can be continued from its checkpoint and carries on as if it had not stopped.
- During training the script also reports the loss on the hold-out tiles and how much the extra bands change
  the features, so that overfitting and "extra bands ignored" are visible without extra tooling.
- The README explains how to run it and how to load the finetuned model.

## Out of scope
- The real smoke run and its numbers (parent Phase 5).
- Band dropout and a second view (later versions, user decisions of 2026-12-15).
- Mixed precision, gradient accumulation, multi-GPU, experiment trackers.
- Evaluating the finetuned model on GEO-Bench.
- Changes to `finetuning/lora.py`, `model.py`, `objective.py`, `data.py`, `benchmarking/`, `third_party/`.

## What exists already
- `finetuning.model.build_model`, `trainable_state_dict`, `load_trainable_state_dict` (Phase 2).
- `finetuning.objective.compute_loss`, `sample_patch_masks`, `ema_update` (Phase 3).
- `finetuning.data.MMEarthS2(root, split)` with `split="train"` (26,797 tiles) and `"holdout"` (1,911 tiles).
- A draft `train.py` in `docs/plans/finetuning-phase2-code-draft.md`. It ran on the real ViT-L, but it has its
  own inline loss with the old settings, no tests, no resume and no hold-out check. Phase 4 reuses its
  structure and replaces the loss with `compute_loss`.
- Script conventions from `benchmarking/scripts/`: scripts are run as files, put the repo root on `sys.path`,
  and expose `parse_args(argv)` and `main(argv)` so tests can call them.
- `weights/` is git-ignored, so run outputs are never committed.

## Approach
```
reference = load_backbone(model, weights)                 plain DINOv3, frozen
student   = build_model(copy of reference)                the only model whose adapters train
teacher   = copy of student                               follows the student by moving average

each step:
    x       = next batch from MMEarthS2(train)            (B, 12, 128, 128)
    masks   = sample_patch_masks(B, grid from x's size)
    parts   = compute_loss(student, teacher, reference, x, masks)
    set the learning rate for this step (warmup, then cosine)
    backward, clip gradients, optimiser step
    ema_update(teacher, student, 0.994)
    append one line to log.jsonl
    every --eval-every steps:  hold-out check, appended to log.jsonl
    every --save-every steps and at the end:  write checkpoint.pt
```

- **Learning rate without a scheduler object.** The rate is computed from the step number and written into the
  optimiser each step. Nothing extra has to be saved for resume, and the function is trivial to test.
- **One checkpoint file**, `checkpoint.pt`: the student's and the teacher's adapter tensors, the optimiser
  state and the step number. For ViT-L this is about 75 MB (4.7M values × student, teacher and two optimiser
  moments). It never contains original DINOv3 weights. Written to a temporary file and renamed, so a crash
  while saving cannot leave a broken checkpoint.
- **Resume** (`--resume`): rebuild the three models from the DINOv3 weights, load the checkpoint, continue
  from its step. The settings in `config.json` are compared with the command line; a difference in the model,
  rank, alpha or step count stops the run with a clear message.
- **Hold-out check.** On a fixed set of hold-out batches with fixed masks (same tiles and masks every time,
  so the numbers are comparable across steps): the four loss parts, and `extra_band_effect` = the cosine
  distance between the teacher's CLS features with the extra bands and with the extra bands zeroed. That
  number is exactly 0 at step 0 and shows whether the new bands are used.
- **Which adapter is the result?** Both are saved. The README recommends the teacher, as DINO does.

### Settings and where they come from
| Option | Default | Source |
|---|---|---|
| `--batch-size` | 16 | What fits comfortably on this Mac (about 2.3 s per step measured) |
| `--steps` | 300 | Smoke-run length from the parent plan; a full pass over the train tiles is about 1,675 steps |
| Optimiser | AdamW, betas 0.9 / 0.999 | Every paper checked; DINOv3 config |
| `--lr` | 2e-4 | ExPLoRA's 2e-3 at batch 1024, scaled by DINO's square-root rule to batch 16 gives 2.5e-4; rounded down |
| `--weight-decay` | 0.04 | DINOv3. (ExPLoRA uses none; see open question 1) |
| `--warmup` | 10% of the steps | DINOv3 warms up for 10% of its default schedule |
| Schedule | linear warmup, then cosine to 0 | ExPLoRA, DINOv2 |
| `--clip-grad` | 3.0 | DINOv3 default config |
| `--ema` | 0.994 | User decision, 2026-12-15 |
| Loss weights | 1, 1, 0.1 (KoLeo), 1 (anchor) | Phase 3 |
| Mask settings | 0.5 of images, 0.1–0.5 of patches | Phase 3 |
| `--rank`, `--alpha` | 16, 16 | Parent plan, decision 6 |
| `--eval-every`, `--eval-batches` | 100, 8 | My choice: 128 hold-out tiles, about 20 s per check on this Mac |
| `--save-every` | 100 | My choice |
| `--workers` | 4 | My choice |

## Files to change
| File | Change | Why |
|---|---|---|
| `finetuning/scripts/train.py` | New (about 190 lines): arguments, `lr_at`, `evaluate`, `save_checkpoint`, `main` | The script |
| `finetuning/tests/test_train.py` | New (about 150 lines): tests below, with a small synthetic MMEarth folder built in the test file | Tests |
| `README.md` | "Finetuning" section: the command, what trains, outputs, resume, loading the adapter; fix the line that says finetuning is only a download script | Docs |
| `docs/plans/finetuning-lora-zero-init-mmearth.md`, this file | Progress log | Bookkeeping |

No existing test or fixture is changed. The synthetic-data helper in `test_data.py` is not reused, to avoid
touching that file; `test_train.py` builds its own folder (16 tiles of 32×32, two 10° cells so that both the
train and the hold-out split are non-empty).

## Phases
### Phase 4a: training loop and outputs
- [x] Tests first (`test_train.py`; tiny random ViT-S, CPU, synthetic folder, `--workers 0`):
  - `train.py --help` runs as a script and lists the main options;
  - `lr_at(step, ...)`: rises linearly during warmup, equals the base rate at the end of warmup, falls to 0
    at the last step, never negative;
  - `main([...])` for 3 steps writes `config.json`, `log.jsonl` (3 lines with `step`, `loss`, `cls`, `patch`,
    `koleo`, `anchor`, `lr`) and `checkpoint.pt`;
  - the checkpoint's `student` and `teacher` hold exactly the adapter keys, `step` is 3, and it loads onto a
    freshly built model with `load_trainable_state_dict`;
  - the student's adapters differ from their initial values after training, and the teacher's differ from the
    student's (the moving average lags);
  - a run with the same seed twice gives the same losses.
- [x] Changes: `finetuning/scripts/train.py` without resume and without the hold-out check.
- [x] Verify: `.venv/bin/pytest -q` (baseline 100 passed, 1 skipped).

### Phase 4b: resume and hold-out check
- [x] Tests first:
  - `evaluate(...)` returns the four loss parts and `extra_band_effect`; at step 0 the anchor and
    `extra_band_effect` are exactly 0; calling it twice gives identical numbers (fixed tiles and masks) and
    leaves the models unchanged;
  - with `--eval-every 2`, `log.jsonl` gets hold-out lines at steps 2 and 4;
  - **resume equals an uninterrupted run:** 4 steps in one go, versus 2 steps, then `--resume` to 4 with the
    same seed, give checkpoints whose adapter tensors match (`allclose`), and the log continues at step 3;
  - `--resume` with a different `--rank` stops with a clear error; `--resume` without a checkpoint also does.
- [x] Changes: `evaluate`, `--resume`, and the config check in `train.py`.
- [x] Verify: full suite.

### Phase 4c: README
- [x] Changes: the "Finetuning" section in `README.md` (command, outputs, resume, loading the adapter, what
  is and is not trained, the first-version limits: one view, no band dropout).
- [x] Verify: full suite; run the documented command for 5 steps on the real data and weights (MPS) and check
  that the three output files appear. This is a check that the command works, not the smoke run.

## Risks
- **Resume is not exactly reproducible.** The data order and the masks come from random generators. The plan
  reseeds them from `seed + step` at the start of each run segment, so a resumed run sees the same batches as
  an uninterrupted one only if the uninterrupted run is segmented the same way. The test is written for what
  is actually guaranteed; if exact equality turns out not to be achievable simply, I will stop and report
  instead of weakening the test silently.
- **Slow tests.** Each end-to-end test runs a few ViT-S steps on the CPU (about 0.25 s per step measured). The
  five or so such tests should add under 20 s to the suite.
- **DataLoader workers on macOS** start fresh Python processes; the script's `sys.path` setup and the dataset's
  lazy h5 handle already handle this (the draft ran with 2 workers).
- **Memory on MPS.** Three ViT-L models (about 3.6 GB of weights) plus activations for batch 16 ran in the dry
  runs; larger batches are untested.
- **Settings are untuned.** The learning rate, weight decay and anchor weight are literature-based guesses for
  a setup no paper matches exactly. The smoke run (Phase 5) is where they are checked.
- **KoLeo with duplicate tiles.** Two identical tiles in a batch give a very large KoLeo value. Gradient
  clipping limits the damage; the log will show it.

## Open questions
1. **Weight decay.** 0.04 as in DINOv3 (in the plan, following your "same as DINO" preference), or 0 as in
   ExPLoRA, the only LoRA paper? With LoRA, weight decay pulls the adapters back towards "no change".
2. **Learning rate for the new extra-band kernel.** DINO trains its patch embedding at 0.2× the base rate. Ours
   starts at zero and has to learn from scratch, so the plan uses the full rate. OK?
3. **Hold-out check inside the script.** Included as described (every 100 steps, 128 tiles). Keep it, or leave
   it for Phase 5 to keep the script smaller?
4. **Review rule.** Phases 2 and 3 had line-by-line approval. For Phase 4, do you want the same (I draft, run
   it outside the project, show it, you approve), or the normal flow (approve this plan, I implement one
   sub-phase at a time and report)?

## Progress log
(Filled in during implementation: phase, date, result, notes.)
- **Phases 4a + 4b (2026-12-15): done.** The user approved `finetuning/scripts/train.py` and its tests as
  drafted in `docs/plans/finetuning-phase4-code-draft.md`; both files were written unchanged from the draft
  (237 and 172 lines). Test-first: `test_train.py` failed before `train.py` existed. `.venv/bin/pytest -q` →
  109 passed, 1 skipped (was 100 passed, 1 skipped; 9 new tests, about 7 s). Deviations from this plan, all
  listed in the code-draft file and shown to the user before approval: 4a and 4b written together; new
  `--stop-at` option; batches and masks derived from (seed, step) so that resume is exact; numpy is seeded
  too; the extra-band effect is logged for student and teacher on CLS + patch features; the learning rate
  reaches 0 only after the last step. Real ViT-L check on the draft (MPS, batch 16): 10 steps, stop, resume
  to 20; about 2 s per step; checkpoint 75.6 MB. Observation for Phase 5: the student picked up the extra
  bands very fast (effect 0.35 at step 10) while the training `cls` distance rose from 0.07 to 0.31; see the
  code-draft file. Not committed. Next: 4c (README).
- **Phase 4c (2026-12-15): done.** `README.md`: layout line updated and a "Finetuning on MMEarth" section added
  (commands, what trains, loss in one paragraph, outputs, resume, loading the adapter, first-version limits);
  the user approved the outline first. `.venv/bin/pytest -q` → 109 passed, 1 skipped. Real check from the
  project path: the documented command for 5 steps (ViT-L, MPS, real MMEarth) wrote `checkpoint.pt` (75.6 MB),
  `config.json` and `log.jsonl`, and the README's loading snippet loaded the teacher adapter and produced
  features of shape (2, 1024) and (2, 64, 1024). The check's output folder was deleted afterwards. Phase 4 is
  complete; not committed. Next: parent plan Phase 5 (smoke run).
