# Plan: Why the 12-band finetuned model does not beat RGB DINOv3, and how to fix it
- **Date:** 2026-12-17
- **Research:** [s2-baseline-vs-finetuned.md](../results/s2-baseline-vs-finetuned.md) (the result to explain),
  [geobench-s2-bands.md](../research/geobench-s2-bands.md),
  [geobench2-s2-classification.md](../research/geobench2-s2-classification.md),
  [finetuning-objective-hyperparameters.md](../research/finetuning-objective-hyperparameters.md)
- **Related plans:** [ablations-mlflow-tracking.md](ablations-mlflow-tracking.md) (its Phase 7, the ablation
  runner, and Phase 8, the runs, were deferred; they are picked up here as Phases 4 and 5)
- **Status:** Draft

## Goal
Three things are true when this is done:

1. For each Sentinel-2 task there is a written, measured answer to "can bands beyond RGB help here, on which
   classes, and by how much at most under our probes".
2. Each candidate reason for the flat result has a verdict (confirmed, ruled out, or not testable) backed by
   an experiment on the existing checkpoint.
3. An ablation table (LoRA blocks, LoRA rank, RGB patch embedding trainable, band dropout, anchor) shows which
   settings move the probe scores, read against a known headroom and a known noise level.

## Starting point (read from the code and the log, 2026-12-17)
The run that was evaluated, `lora3-rgbfrozen-nodrop-anchor`:

| Setting | Value | Where |
|---|---|---|
| Trainable | extra-band kernel + LoRA rank 16 in blocks 0–2 of 24 | `config.json`, `finetuning/model.py` |
| Training size | 2,000 steps × batch 16 = 32,000 tiles, about 1.2 passes over 26,797 tiles | `config.json` |
| Input | one view, 128 × 128 px at 10 m, no crop, no resize, no augmentation (8 × 8 patch grid) | `finetuning/data.py:166` |
| Target | the student's own moving-average teacher on the same tile with the same bands | `finetuning/objective.py:117-129` |
| Loss | cosine distance on CLS + masked patches, KoLeo 0.1, RGB anchor 1.0; no projection head | `finetuning/objective.py:139` |
| Band dropout | 0 | `config.json` |

Hold-out numbers from `log.jsonl`, step 200 → 2000:

| Number | Step 200 | Step 2000 | Reading |
|---|---|---|---|
| CLS distance student–teacher | 0.151 | 0.041 | the two agree more and more |
| Extra-band effect, teacher | 0.053 | 0.492 | the extra bands change the features a lot |
| KoLeo | 0.013 | 0.104 | nearest neighbours in a batch get closer |
| Anchor (RGB only vs plain DINOv3) | 0.002 | 0.004 | the RGB-only path stays on DINOv3 |

So the features move far (CLS cosine to the baseline is 0.44–0.67 on the tasks) but the probes do not improve.

## Hypotheses for the flat result, in the order I would bet on them
| # | Hypothesis | Evidence so far | Tested in |
|---|---|---|---|
| H1 | **The objective gives no reason to encode spectral information.** Student and teacher see the same tile and the same bands, the target starts as RGB DINOv3 features, and nothing rewards information that is in the extra bands but not in RGB. The features drift with the extra bands, but not in a useful direction. | The log table above; large feature movement with no probe gain | Phase 3 (D1, D4, D5) |
| H2 | **Too little training.** 32,000 tiles seen. ExPLoRA uses 200k iterations at batch 1024 and reports modest gains below about 50k images. | `config.json`; research note | Phase 5 (steps) |
| H3 | **Too little capacity, in the wrong place.** LoRA rank 16 in the first 3 blocks only; the 21 frozen blocks receive shifted tokens they were not trained on. | `config.json` | Phase 5 (blocks, rank, RGB kernel) |
| H4 | **Scale mismatch between training and evaluation.** Training tiles are 128 px shown as they are; evaluation tiles are 32–120 px enlarged to 224 (1.9× to 7×). The 16 × 16 extra-band kernel learned at one pixel scale is applied at another. | `finetuning/data.py`, `benchmarking/data_s2.py:101` | Phase 3 (D3) |
| H5 | **Input mismatches at evaluation.** Missing bands fed as zero to a model that never saw a missing band (m-so2sat, m-brick-kiln); m-eurosat is L1C. | m-so2sat kNN −4.3 | Phase 3 (D2) |
| H6 | **Little headroom, or noise hides it.** m-eurosat and m-brick-kiln are at 95–98%; the bands are correlated with RGB; test sets are 1,000 tiles; the multi-label probe is under-trained. | Results note | Phases 1 and 2 |

H2 and H3 are what the planned ablation tests. If H1 holds, more LoRA capacity under the same objective is
unlikely to help, which is why the diagnosis (Phase 3) comes before the ablation runs (Phase 5).

## Prior expectations per task (to be checked in Phase 2)
| Task | Classes | Where extra bands should help | Expected headroom |
|---|---|---|---|
| m-bigearthnet / benv2 | 43 / 19 land-cover classes, multi-label | broad-leaved vs coniferous vs mixed forest (red edge, NIR); wetlands, peat bogs, moors (SWIR, moisture); crop types, rice, irrigated land; inland vs marine water | largest; closest to the training data (L2A, all bands) |
| m-so2sat | 17 local climate zones, 32 px | the natural-cover zones (dense trees, scattered trees, bush, low plants, bare rock, bare soil, water); built zones differ by height and density, which is texture | large in principle (55% today), but B1 and B9 are missing and tiles are enlarged 7× |
| m-eurosat | 10 land-use classes | annual crop vs permanent crop vs pasture vs herbaceous vegetation | small: 95% today, L1C |
| m-brick-kiln | kiln or not | little; the cue is the kiln's shape | near zero: 97.7% today |

## Out of scope
- Changing the training objective (new loss terms, two views, a projection head). Phase 3 decides whether that
  is needed; if so it gets its own plan (see Phase 6).
- Segmentation, regression and non-Sentinel-2 tasks; Sentinel-1 channels; TreeSatAI.
- The web DINOv3 weights ablation (still waits for the weights file).
- Full finetuning of the backbone, and end-to-end finetuning on the downstream tasks.

## Approach
- **Measure before training anything.** Phases 1–3 need no new training run. They use the existing features,
  the raw tiles and the one existing checkpoint.
- **Headroom by concatenation.** For each task, compute per-tile band statistics (mean and std of the 12
  bands, plus NDVI, NDWI, NDBI and NBR) and run the linear probe on (a) baseline DINOv3 features and
  (b) baseline features with the band statistics appended. The gain of (b) over (a) is a lower bound on what
  spectral information can add under our probe. A task with no gain here cannot show one after finetuning
  either. Chosen over reading papers for numbers because it uses our splits, our probe and our preprocessing.
- **Paired comparison.** Both models are scored on the same test tiles, so the difference is judged with a
  paired bootstrap over tiles instead of two separate standard errors. This needs per-tile predictions saved.
- **One factor at a time** around the current run for the ablation, not a grid (as decided on 2026-12-15).
- **Reduced task set for ablation runs** (m-bigearthnet, m-so2sat, m-eurosat) to keep each run near two hours;
  benv2 and m-brick-kiln only for the final candidates.

## Files to change
| File | Change | Why |
|---|---|---|
| `benchmarking/probes.py` | Optional return of per-tile test scores; wider multi-label LR grid (if approved) | Phase 1 |
| `benchmarking/scripts/evaluate.py` | `--save-predictions`; per-class accuracy / AP in the JSON | Phase 1 |
| `benchmarking/scripts/compare_results.py` | Paired bootstrap interval for the delta; per-class delta table | Phase 1 |
| `benchmarking/tests/test_probes.py`, `test_compare_results.py` | Tests for the above (additions only) | Phase 1 |
| `benchmarking/spectral_stats.py` (new) | Per-tile band statistics and indices in MMEarth band order | Phase 2 |
| `benchmarking/scripts/spectral_headroom.py` (new) | Band-statistics probe, concatenation probe, per-class spectra | Phase 2 |
| `benchmarking/tests/test_spectral_stats.py` (new) | Tests | Phase 2 |
| `docs/research/s2-tasks-spectral-headroom.md` (new) | Dataset study and headroom per task and class | Phase 2 |
| `benchmarking/data_s2.py` | `drop_bands` argument: named extra bands (or all) are fed as zero | Phase 3 |
| `benchmarking/scripts/extract_features.py` | `--drop-bands`; size and dropped bands in the feature folder name | Phase 3 |
| `benchmarking/scripts/diagnose_features.py` (new) | Spectral-content probe, effective rank, extra-kernel norms | Phase 3 |
| `benchmarking/tests/test_data_s2.py`, `test_diagnose_features.py` (new) | Tests | Phase 3 |
| `docs/research/finetuning-diagnosis.md` (new) | Verdict per hypothesis | Phase 3 |
| `finetuning/scripts/train.py` | `--keep-checkpoints` (a copy at each hold-out check) | Phase 4 |
| `finetuning/scripts/run_ablations.py` (new), `finetuning/ablations/runs.json` (new) | Runner and run list (design from the earlier plan's Phase 7) | Phase 4 |
| `finetuning/tests/test_train.py`, `test_run_ablations.py` (new) | Tests | Phase 4 |
| `docs/results/ablation-results.md` (new) | Ablation table and reading | Phase 5 |

`finetuning/model.py`, `lora.py` and `objective.py` are not touched by this plan. The memory rule for the
LoRA / zero-init code (show line by line, get permission) applies if that changes.

## Phases
### Phase 0: Commit the pending work (no code change)
- [ ] The multi-label probes, the benv2 reader and the updated report are uncommitted. Run the suite, then
      commit via `/wrapup` or as you prefer, so the new results are tied to a commit.
- [ ] Verify: `.venv/bin/pytest -q` (last recorded: 201 passed, 1 skipped)

### Phase 1: Make the measurement trustworthy
- [ ] Tests first:
  - `evaluate.py --save-predictions` writes test scores and labels per tile, in dataset order;
  - per-class accuracy (single-label) and per-class AP (multi-label) on hand-computed toy cases;
  - the paired bootstrap gives an interval that contains 0 for two identical prediction sets and excludes 0
    for a clear difference; the same seed gives the same interval;
  - existing single-label and multi-label results are unchanged when the new options are off.
- [ ] Changes: the options above. For the multi-label probe, extend the LR grid above 1.0 and/or the
      iterations until the chosen LR is no longer the top of the grid (open question 4); re-run both models
      on m-bigearthnet and benv2 and update the results note.
- [ ] Verify: `.venv/bin/pytest -q`; the regenerated table with intervals.

### Phase 2: Dataset study and headroom
- [ ] Tests first (`test_spectral_stats.py`): band statistics of a synthetic tile; index formulas; a band the
      task does not have gives no column instead of a zero column; output order is the MMEarth band order.
- [ ] Changes: `spectral_stats.py`, `spectral_headroom.py`. No model is run; baseline features are read from
      `features/`.
- [ ] Runs, per task (m-eurosat, m-brick-kiln, m-so2sat, m-bigearthnet, benv2):
  - mean spectrum per class;
  - linear probe on RGB-band statistics against all-band statistics (does the spectrum separate classes that
    RGB does not?);
  - linear probe on baseline features against baseline features + band statistics (the headroom);
  - per-class scores of both, and the class pairs the baseline confuses most.
- [ ] Write `docs/research/s2-tasks-spectral-headroom.md`: the table of expectations above with a measured
      column next to each, and the classes to watch in later phases.
- [ ] Verify: `.venv/bin/pytest -q`

### Phase 3: Diagnose the existing checkpoint (no training)
- [ ] Tests first: `drop_bands` zeroes exactly the named channels and never RGB; the feature folder name
      carries size and dropped bands, so runs cannot overwrite each other; effective rank on a toy matrix;
      the spectral-content probe recovers a target that is a linear function of the features.
- [ ] Changes: `data_s2.py`, `extract_features.py`, `diagnose_features.py`.
- [ ] Experiments (m-bigearthnet first, then m-so2sat and m-eurosat where it applies):

  | # | Experiment | Tests | What each outcome means |
  |---|---|---|---|
  | D1 | Finetuned model with all extra bands zeroed, against baseline and against finetuned with all bands | H1 | Equal to baseline: the LoRA is harmless and the loss comes from the band path. Below baseline: the LoRA itself hurts |
  | D2 | Finetuned model with B1 and B9 zeroed on m-bigearthnet (what m-so2sat lacks), and B6 and B9 (m-brick-kiln) | H5 | A drop like m-so2sat's −4.3 kNN means missing bands explain it, and band dropout is needed |
  | D3 | Both models at 128 px and at 224 px input | H4 | If the finetuned model gains on the baseline at 128 px, the kernel is tied to the training scale |
  | D4 | Predict per-tile band statistics (Phase 2) from the features with ridge regression; R² for baseline, finetuned, finetuned with bands zeroed | H1, H6 | Baseline R² already high: RGB features carry the spectrum and headroom is small. Finetuned not above baseline: the objective did not put spectral information into the features |
  | D5 | Effective rank and mean pairwise cosine of the two feature sets | H1 | Lower rank after finetuning supports undirected drift or partial collapse (and the kNN loss) |
  | D6 | Norm of the extra-band kernel per band against the RGB kernel; size of the extra tokens against the RGB tokens on MMEarth hold-out | H1, H3 | Which bands the model uses at all, and whether the extra tokens swamp the RGB tokens |

- [ ] Write `docs/research/finetuning-diagnosis.md` with a verdict per hypothesis. **Stop here for a
      decision:** run the capacity ablation as planned, or change the objective first (Phase 6).
- [ ] Verify: `.venv/bin/pytest -q`

### Phase 4: Ablation runner
- [ ] Tests first: `--keep-checkpoints` leaves `checkpoint-step<N>.pt` at each hold-out check and resume still
      works; the runner skips a finished run, resumes a partial one, goes on after a failed one, and logs
      probe results into the run's MLflow run (all on a tiny random model, as in `test_train.py`).
- [ ] Changes: `train.py`, `run_ablations.py`, `runs.json`.
- [ ] Verify: `.venv/bin/pytest -q`; a 20-step dry run of two list entries.

### Phase 5: Ablation runs (no code change)
- [ ] Proposed list, one factor changed from the current run (LoRA in 3 blocks, rank 16, RGB frozen, no band
      dropout, anchor 1.0, 2,000 steps):

  | Run | Change | Tests |
  |---|---|---|
  | A0 | none (the existing run, re-evaluated under Phase 1) | reference |
  | A1 | LoRA blocks 0 (kernel only) | H3 |
  | A2 | LoRA blocks 12 | H3 |
  | A3 | LoRA blocks 24 | H3 |
  | A4 | rank 64 | H3 |
  | A5 | RGB patch embedding trainable | H3 |
  | A6 | A3 + A5 (all blocks, RGB trainable) | H3 |
  | A7 | band dropout 0.25 | H1, H5 |
  | A8 | band dropout 0.5 | H1, H5 |
  | A9 | anchor 0 | H1 |
  | A10 | 6,000 steps on the best of A1–A9 | H2 |

- [ ] Each run: train, extract and probe on m-bigearthnet, m-so2sat, m-eurosat; kept checkpoints of the best
      two runs are also probed at steps 400 and 1000 to see the trajectory.
- [ ] Rough cost: the existing run trained at about 1,900 s per 1,000 steps on MPS, so about 1 hour per
      2,000-step run, plus about 1 hour of extraction and probing. About 20–25 hours for the list, in the
      background with `caffeinate`. Runs with LoRA in more blocks may be slower; not measured.
- [ ] Write `docs/results/ablation-results.md`: each delta with its paired interval, next to the Phase 2
      headroom for that task.
- [ ] Verify: `.venv/bin/pytest -q`

### Phase 6: Decision point, objective change (not planned in detail here)
If Phase 3 confirms H1, the candidates are, in order of effort: band dropout (already implemented, covered by
A7 and A8); an added term that makes the student reconstruct masked extra-band pixels, which forces spectral
information into the tokens; two views with random crops and scale changes, which would also address H4. This
would be a separate plan, and the LoRA / zero-init line-review rule applies.

## Risks
- **Ablation differences below the noise.** Covered by the paired intervals (Phase 1) and by using
  m-bigearthnet, the task with the most headroom, as the main readout. One training seed per run remains a
  limit; a repeat of A0 with another seed would show the run-to-run spread (not in the list; say if wanted).
- **Headroom probe understates the headroom.** Tile-level band statistics ignore spatial detail, so a zero
  gain there is strong evidence only for tile-level spectral cues. Stated in the research note.
- **Probe change alters earlier numbers.** A wider multi-label grid changes the m-bigearthnet and benv2 rows
  for both models. The results note is regenerated and says so; no existing test is weakened.
- **Feature folders overwritten.** New extraction variants (size, dropped bands) get their own folder names;
  tested in Phase 3.
- **Long runs on a laptop.** Runs resume from checkpoints; the runner goes on after a failure.

## Open questions
1. "Increasing the number of LoRA bands": do you mean more blocks with LoRA (A2, A3), a higher rank (A4), or
   both? The list has both.
2. LoRA placement stays "first N blocks" (decision of 2026-12-15). ExPLoRA adapts all blocks and unfreezes
   the last one. Is a "last N" or "unfreeze last block" run wanted? It needs a `train.py` flag and a small
   change to `finetuning/model.py`.
3. Is changing the objective allowed if Phase 3 points to it (Phase 6), or is this work limited to the
   current objective?
4. Multi-label probe: approve extending the LR grid and/or iterations for both models, which changes the
   m-bigearthnet and benv2 numbers already reported?
5. Compute: is everything still on the Mac (MPS), or is a GPU machine available? This sets the step count
   and whether A10 can be longer than 6,000 steps.
6. Ablation task set: m-bigearthnet, m-so2sat, m-eurosat for every run, benv2 and m-brick-kiln for final
   candidates only. Agreed?
7. Phase order: I put the measurement fix (Phase 1) before the dataset study (Phase 2) because the headroom
   probe on the two multi-label tasks depends on it. Fine, or dataset study first?

## Progress log
(Filled in during implementation: phase, date, result, notes.)

- **Phase 3, experiment D4 only, 2026-12-17 (done ahead of plan approval, on request):** spectral-content
  probe on m-bigearthnet, [spectral-content-probe.md](../research/spectral-content-probe.md). New files only:
  `benchmarking/spectral_probe.py`, `benchmarking/scripts/spectral_probe.py`,
  `benchmarking/tests/test_spectral_probe.py` (11 tests). `.venv/bin/pytest -q` → 212 passed, 1 skipped.
  Result: H1 as stated is not supported. Mean residual R², baseline → finetuned: 0.755 → 0.819 per tile,
  0.614 → 0.721 per patch; finetuned with bands zeroed equals the baseline. The baseline already reaches
  0.924 raw R² per tile, which supports H6. Deviation from this plan's file table: the band zeroing is done
  inside the new script, so `data_s2.py` and `extract_features.py` were not touched.
- **Phase 3, experiment D3 only, 2026-12-17 (on request, no code change):** input-size sweep on
  m-bigearthnet, [input-size-sweep.md](../research/input-size-sweep.md). H4 is not supported: at 128 px,
  the training scale and patch grid, the delta is −2.0 linear micro-F1 (−1.95 at 224 px) and −2.65 kNN
  micro-F1 (−1.69 at 224 px); kNN mAP goes from +2.6 to −4.0. Both models score lower at 128 px.
- **Phase 1, learning-rate part only, 2026-12-17 (on request, no code change):** the multi-label linear
  probe picked LR 1.0, the top of the grid, because the loss is averaged over classes. Re-run for both
  models with `--lrs` up to 200 on m-bigearthnet (224 and 128 px) and benv2; the chosen LR is now inside
  the grid (5 to 50). New deltas: m-bigearthnet −1.20 micro-F1, −2.40 mAP; benv2 −0.26, −0.03; at 128 px
  −1.50, −3.03. Answers open question 4.
- **Phase 1, loss fix, 2026-12-17 (approved in chat):** `benchmarking/probes.py: multilabel_loss` sums the
  binary cross-entropy over classes instead of averaging, so the default grid fits multi-label tasks; 2 new
  tests in `test_probes.py`, written first. `.venv/bin/pytest -q` → 214 passed, 1 skipped. Re-run on the
  default grid: m-bigearthnet −1.26 micro-F1, −2.48 mAP; benv2 −0.19, −0.15; at 128 px −1.54, −3.08, all
  within 0.15 points of the wide-grid numbers. Chosen LR 0.2 to 1.0; it is 1.0 in 6 of 18 runs (5 of them
  at 128 px), where the curve is flat. The results notes now hold the default-grid numbers.
- **Related test, 2026-12-17 (own plan, [backbone-resolution-mismatch-sat-vs-web.md](backbone-resolution-mismatch-sat-vs-web.md)):**
  frozen web ViT-L/16 (LVD-1689M) against the satellite baseline, RGB only,
  [sat-vs-web-backbone.md](../results/sat-vs-web-backbone.md). Mixed: web is ahead on m-so2sat (+6.0 linear)
  and m-eurosat (+0.6 linear, +7.6 kNN); satellite is ahead on m-brick-kiln, m-bigearthnet and benv2 (1.2 to
  1.7 points linear). The 0.6 m pretraining gives at most a small advantage at 10 m; the test does not
  separate resolution from the other differences in the pretraining data.
- **Phase 5, run A9 only, 2026-12-18 (on request, no code change):** anchor weight 0, otherwise as A0,
  [ablation-results.md](../results/ablation-results.md). Trained by hand with `train.py` (the Phase 4 runner
  is not built), 50 minutes on MPS, tracked in MLflow experiment `ablations`. A9 is above A0 on all eight
  numbers of m-eurosat, m-so2sat and m-bigearthnet: m-so2sat +5.7 kNN and +2.9 linear, m-bigearthnet +0.6 to
  +1.4, m-eurosat unchanged. Against the original weights A9 is +2.5 linear on m-so2sat and still −0.7
  micro-F1 / −1.7 mAP linear on m-bigearthnet. The hold-out anchor distance ends at 0.247 (A0: 0.004). One
  training seed, no paired intervals.
- **Pixel-scale sweep, 2026-12-18 (its own plan, frozen backbone only):**
  [pixel-scale-sweep.md](../results/pixel-scale-sweep.md). Enlarging a tile from native size to 224 px gains
  1 to 3 points on the linear probe (clear on m-eurosat, in mAP on m-bigearthnet and benv2); 224 to 448 px is
  flat on the two tasks run; with tokens per pass fixed (112 px windows) pixel scale gives no gain on three of
  five tasks. So the 224 px input already captures what enlargement gives the frozen model, and the cost at
  native size comes mostly from the coarse token grid. Stopped early: 448 px ran on two tasks only. It also
  added the size to the feature folder name, the item Phase 3 listed.
