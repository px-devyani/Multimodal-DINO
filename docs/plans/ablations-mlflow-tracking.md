# Plan: Ablation study with MLflow tracking for the MMEarth finetuning

- **Date:** 2026-12-15
- **Research:** none new. Related: `docs/research/finetuning-objective-hyperparameters.md` (channel dropout row),
  `docs/plans/finetuning-lora-zero-init-mmearth.md` (parent plan), `docs/plans/finetuning-phase4-training-script.md`.
- **Status:** In progress (approved 2026-12-15; Phases 1–4 and 6 done, Phase 5 skipped)

## Goal

One command trains a list of ablation runs, evaluates each finetuned model on GEO-Bench Sentinel-2 tasks with
all bands, and records everything in a local MLflow store, so that runs can be compared side by side in
`mlflow ui`.

The five ablation parameters, each a `train.py` flag:

| Parameter | Values | Today |
|---|---|---|
| Number of blocks with LoRA | 0, 1, 2, 3, counted from the first block | all 24 blocks, no flag |
| RGB patch embedding frozen | yes, no | always frozen |
| DINOv3 version | SAT-493M, web LVD-1689M | SAT only; RGB normalisation is hard-coded to SAT |
| Band dropout | none, or x % | not implemented (deferred in Phase 3) |
| Anchor loss | yes, no | `--anchor-weight` exists; 0 turns it off |

Per run, MLflow holds: all settings, git commit, per-step loss parts and learning rate, hold-out checks
(including the extra-band effect), GEO-Bench kNN and linear accuracy per task, and `config.json` as an artifact.

## Decisions already made (user, 2026-12-15)

1. "Number of LoRA layers 0–3" means the number of transformer blocks that get LoRA; the other blocks stay
   fully frozen.
2. No full grid. The user gives the list of runs.
3. Each run is judged on GEO-Bench probes (kNN and linear) with the finetuned multispectral model, in addition
   to the training and hold-out numbers.
4. Tracker: MLflow, local. ~~File store in `mlruns/`.~~ **Changed 2026-12-15 (user):** MLflow 3.18 refuses the
   plain file store, so runs go to a SQLite file `mlflow.db` and attached files to `mlartifacts/`, both in the
   repo root and git-ignored. Viewed with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Out of scope

- Changing the objective beyond band dropout (two views, DINO/iBOT heads, momentum schedule).
- Hyperparameter search (learning rate, rank, weight decay). The runner can take such runs, but none are planned.
- GEO-Bench tasks that are not Sentinel-2 (m-forestnet is Landsat, m-pv4ger is aerial RGB) and multi-label or
  segmentation tasks.
- A remote MLflow server, model registry, or uploading checkpoints as artifacts (checkpoints stay in
  `weights/finetuned/<run>/`; MLflow stores the path).
- The Phase 5 smoke-run question from the parent plan (lower learning rate for the zero-initialised kernel).
  It may change the baseline; see Risks.

## Approach

**Tracking.** A small module `finetuning/tracking.py` wraps the few MLflow calls that are needed (start or resume
a run, log settings, log numbers at a step, attach a file). `train.py` gets `--mlflow-experiment NAME`; without it
nothing is tracked and MLflow is not imported, so existing tests and runs behave as before. The MLflow run id is
saved in `<out>/mlflow_run_id.txt`, so `--resume` continues the same MLflow run instead of opening a second one.
`log.jsonl` stays as it is: it is the source of truth and MLflow is a view on it. Chosen over calling MLflow
directly in `train.py` because the evaluation step must log into the same run from another script.

**LoRA block count.** `add_lora` gets a `blocks` argument (list of block indices; default all). `train.py` gets
`--lora-blocks N` and turns N into the indices of the first N blocks (answer 1). N = 0 means no
LoRA at all: only the extra-band kernel trains (plus the RGB kernel if it is unfrozen).

**RGB not frozen.** `--train-rgb` makes the original RGB patch-embedding kernel and bias trainable in the student.
They are saved in the checkpoint and follow into the teacher by the moving average, like the other trainable
tensors. The reference model is a separate copy and stays frozen, so the anchor still compares against plain
DINOv3. Step-0 equality with plain DINOv3 still holds.

**Band dropout.** `--band-dropout P` (default 0). For the student's input only, each extra band of each image is
set to zero with probability P; zero is the band mean after z-scoring. The teacher always sees all bands, which
is what makes dropout useful: the student must predict the all-band features from fewer bands. RGB is never
dropped (answer 3). The draw uses the per-step seed, so resume stays exact.

**DINOv3 version.** The web ViT-L weights (`dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`) load through the same
`load_backbone`; upstream picks the variant from the file name. What changes is the RGB normalisation: the web
model expects ImageNet mean/std, the SAT model the SAT values. A helper in `misc/backbone.py` returns the right
mean/std for a weights file name, and `MMEarthS2` and the GEO-Bench datasets take mean/std as arguments instead
of importing `SAT_MEAN`/`SAT_STD`. The weights file must be downloaded by the user (Meta's licence form).

**Anchor loss.** Already a flag. With `--anchor-weight 0` the anchor distance is still computed (without
gradient) and logged, so drift from plain DINOv3 is visible in exactly the runs that do not constrain it.

**GEO-Bench evaluation of a finetuned model.** New dataset `GeoBenchS2` gives the 12 channels in MMEarth's order
(R, G, B, then the 9 extra bands) with the same preprocessing as training: fixed-scale RGB and z-scored extra
bands with MMEarth's band statistics. A band the task does not have is filled with zero. `extract_features.py`
gets `--adapter <run folder>`: it rebuilds the model from the run's `config.json` and loads the adapter tensors
from `checkpoint.pt`. `evaluate.py` is unchanged. This is the largest unknown in the plan (band names, units,
L1C against L2A), so it starts with a short research step on the real GEO-Bench files.

**Runner.** `finetuning/scripts/run_ablations.py` reads a JSON file with the list of runs (name plus the flags
that differ from the defaults) and, for each run: train (skipped if finished, resumed if partly done), extract
features per task, evaluate, and log the probe results into the run's MLflow run. One failed run does not stop
the others.

## Files to change

| File | Change | Why |
|---|---|---|
| `requirements.txt` | add `mlflow` | tracker |
| `.gitignore` | add `mlflow.db`, `mlartifacts/` | local store is not source |
| `finetuning/tracking.py` | new: start/resume run, log settings, log numbers, attach file | one place for MLflow calls |
| `finetuning/tests/test_tracking.py` | new | Phase 1 |
| `finetuning/scripts/train.py` | flags `--mlflow-experiment`, `--mlflow-uri`, `--run-name`, `--lora-blocks`, `--train-rgb`, `--band-dropout`; new settings in `RESUME_KEYS`; RGB mean/std from the weights | Phases 1–5 |
| `finetuning/tests/test_train.py` | tests for each new flag and for resume with tracking | Phases 1–5 |
| `finetuning/lora.py` | `add_lora(..., blocks=None)` | Phase 2 |
| `finetuning/model.py` | `build_model(..., lora_blocks=None, train_rgb=False)`; `_is_adapter` knows the RGB kernel | Phases 2–3 |
| `finetuning/tests/test_lora.py`, `test_model.py` | tests for block choice and trainable RGB | Phases 2–3 |
| `finetuning/objective.py` | `drop_extra_bands`; `compute_loss(..., band_dropout=0.0)`; anchor without gradient at weight 0 | Phase 4 |
| `finetuning/tests/test_objective.py` | tests for band dropout | Phase 4 |
| `misc/backbone.py` | `rgb_stats(weights)` → mean/std for SAT or web | Phase 5 |
| `finetuning/data.py`, `benchmarking/data.py` | mean/std as arguments (default SAT, so nothing else changes) | Phase 5 |
| `misc/tests/test_backbone.py`, `finetuning/tests/test_data.py`, `benchmarking/tests/test_data.py` | tests for the above | Phase 5 |
| `docs/research/geobench-s2-bands.md` | new: band names, units and missing bands per task | Phase 6 |
| `benchmarking/data.py` | new `GeoBenchS2` | Phase 6 |
| `benchmarking/scripts/extract_features.py` | `--adapter` | Phase 6 |
| `benchmarking/tests/test_data.py`, `test_features.py` | tests for `GeoBenchS2` and adapter loading | Phase 6 |
| `finetuning/scripts/run_ablations.py` | new runner | Phase 7 |
| `finetuning/ablations/runs.json` | new: the user's run list | Phase 7 |
| `finetuning/tests/test_run_ablations.py` | new | Phase 7 |
| `README.md` | section "Ablations and MLflow" | Phase 7 |

## Phases

Standing rule from earlier phases: changes to the LoRA and zero-init code (`lora.py`, `model.py`) are shown line
by line and approved before they are written.

### Phase 1: MLflow tracking in `train.py`
- [x] Tests first (`test_tracking.py`, `test_train.py`), all against a store in `tmp_path`:
  a tracked 3-step run creates one MLflow run with all settings as params and `loss`, `cls`, `patch`, `koleo`,
  `anchor`, `lr` at steps 1–3; hold-out numbers are logged as `holdout/<name>`; stopping at step 2 and resuming
  gives one run, not two, with steps 1–3; without `--mlflow-experiment` no `mlruns` folder appears and `mlflow`
  is not imported.
- [x] Changes: `tracking.py`; `--mlflow-experiment`, `--run-name` (default: name of `--out`); git commit and
  output folder as tags; `config.json` as artifact; `mlflow` in `requirements.txt`; `mlruns/` in `.gitignore`.
- [x] Verify: `.venv/bin/pytest -q`; manual: 20 real steps, then `mlflow ui` shows the curves.

### Phase 2: Number of LoRA blocks
- [x] Tests first: `add_lora(blocks=[22, 23])` wraps only those blocks; `blocks=[]` wraps none; an index out of
  range raises; `build_model(lora_blocks=[])` has the extra-band kernel as its only trainable tensor; step-0
  equality holds for 0, 1, 3 and all blocks; `--lora-blocks 2` gives the expected trainable names; `--resume`
  with a different `--lora-blocks` is refused; a `config.json` from before this change still resumes.
- [x] Changes: `lora.py`, `model.py`, `train.py` as in the table.
- [x] Verify: `.venv/bin/pytest -q`.

### Phase 3: Trainable RGB patch embedding
- [x] Tests first: with `train_rgb=True` the RGB kernel and bias are trainable and appear in
  `trainable_state_dict`; step-0 equality holds; after one optimiser step the student's RGB kernel differs from
  the reference's and the reference's is unchanged; the teacher's RGB kernel moves by the moving average;
  checkpoint save and load round-trips; default behaviour (frozen) is unchanged.
- [x] Changes: `model.py`, `train.py` (`--train-rgb`, in `RESUME_KEYS`).
- [x] Verify: `.venv/bin/pytest -q`.

### Phase 4: Band dropout
- [x] Tests first: `drop_extra_bands` never changes channels 0–2; zeroes whole bands only; P = 0 returns the
  input; P = 1 zeroes all extra bands; over many draws the dropped share is close to P; the same seed gives the
  same draw. `compute_loss` with dropout: the teacher receives the full input and the student the dropped one
  (checked with recording stand-in models); with weight 0 the anchor part has no gradient but is still returned.
  `train.py`: a run with `--band-dropout 0.5` resumed from step 2 equals an uninterrupted one.
- [x] Changes: `objective.py`, `train.py` (`--band-dropout`, in `RESUME_KEYS`).
- [x] Verify: `.venv/bin/pytest -q`.

### Phase 5: Web DINOv3 weights
**Skipped for now (user, 2026-12-15).** Until it is done, a run with the web weights would normalise RGB with the
SAT mean/std, so the "DINOv3 version" ablation must not be run.
- [ ] Tests first: `rgb_stats` returns SAT values for `...-eadcf0ff.pth`, ImageNet values for `...-8aa4cbdd.pth`,
  SAT for `None`; `MMEarthS2(mean=, std=)` and `GeoBenchRGB(mean=, std=)` normalise with the given values and
  default to SAT; `train.py` passes the values that belong to `--weights`.
- [ ] Changes: `misc/backbone.py`, `finetuning/data.py`, `benchmarking/data.py`, `train.py`,
  `extract_features.py` (same helper, so the plain web baseline is also evaluated correctly).
- [ ] Verify: `.venv/bin/pytest -q`; manual, once the file is in `weights/`: step-0 equality on 4 real tiles
  with the web weights, and the plain web model on m-eurosat RGB compared with the paper's number.

### Phase 6: GEO-Bench evaluation of a finetuned model
- [x] Research first (result in `docs/research/geobench-s2-bands.md`): for m-eurosat, m-brick-kiln,
  m-so2sat (and m-bigearthnet, to confirm it is multi-label): band names as geobench reports them, value range
  and unit of each band, which of MMEarth's 12 bands are missing, processing level. Stop and report before
  writing code if the units cannot be mapped to MMEarth's.
- [x] Tests first: `GeoBenchS2` returns (12, size, size) in MMEarth's channel order for a fake sample with known
  per-band values; a missing band is zero; RGB matches `finetuning.data.rgb_to_unit` plus normalisation; extra
  bands are z-scored with the given statistics. Adapter loading: a model rebuilt from a saved run folder gives
  the same features as the in-memory model that was saved; a run folder whose `config.json` does not match the
  checkpoint raises.
- [x] Changes: `benchmarking/data.py` (`GeoBenchS2`), `extract_features.py` (`--adapter`, `--which
  teacher|student`, default teacher; feature folder named after the run).
- [x] Verify: `.venv/bin/pytest -q`; manual: the existing smoke run on m-eurosat, compared with plain SAT RGB
  (94.3 val / 93.9 test, linear).

### Phase 7: Ablation runner
**Deferred (user, 2026-12-15):** no runner for now; runs are launched one at a time with `train.py`.
- [ ] Tests first (tiny random model, fake task): two runs from a JSON file give two MLflow runs in one
  experiment, each with its settings and with `geobench/<task>/knn_test` and `geobench/<task>/linear_test`
  (and the `_val` pair); a second call skips finished runs; a run that raises is marked failed and the next
  one still runs; an unknown flag in the file is an error before anything trains.
- [ ] Changes: `run_ablations.py`, `finetuning/ablations/runs.json` (the user's list), README section.
- [ ] Verify: `.venv/bin/pytest -q`; manual: `--dry-run` prints the commands for every run.

### Phase 8: Run the ablations
- [ ] Run the list (in the background, with `caffeinate`), then write the table of results and what it shows to
  `docs/research/ablation-results.md`. No code changes.

## Risks

- **GEO-Bench bands do not match MMEarth's.** MMEarth is L2A reflectance × 10,000; m-eurosat and m-brick-kiln
  are L1C, m-so2sat has 10 bands in another scale. A silent mismatch would make every finetuned model look bad
  for a reason unrelated to the ablation. Covered by the research step and by the manual check against plain
  SAT RGB in Phase 6. The plain RGB baseline in the comparison must use the same RGB preprocessing as the
  finetuned models, otherwise percentile scaling against fixed scaling is confounded with finetuning.
- **Differences smaller than the noise.** With 300 steps and one seed, runs may differ by less than the
  seed-to-seed spread. Open question 5 (steps) and 6 (seeds).
- **The baseline is not settled.** The 20-step check in Phase 4 of the parent plan saw the CLS distance to the
  teacher rise; if the fix (lower rate for the kernel) lands later, the ablations need a re-run. Cheap with the
  runner, but better decided first.
- **Unfrozen RGB with no anchor** can drift far from DINOv3; that is a result, not a bug, and the logged anchor
  distance shows it.
- **Resume of old runs.** New settings enter `RESUME_KEYS`; a `config.json` written before this plan lacks them.
  Missing keys are read as the old defaults (tested in Phase 2).
- **MLflow adds a dependency and import time.** It is imported only when tracking is on.

## Answers to the open questions (user, 2026-12-15)

1. **LoRA goes on the first N blocks** (nearest the input). No `--lora-from` flag.
2. **No run with LoRA in all 24 blocks.** The ablation list covers N = 0–3 only.
3. **Band dropout rates 0.25 and 0.5** per extra band; RGB is never dropped.
4. **"RGB frozen" is about the patch embedding only**: frozen = the RGB kernel and bias do not train (today);
   not frozen = they train. Nothing else of the original weights is ever unfrozen.
5. **Steps per run**: decided after one longer baseline run (about 2,000 steps). The user starts the runs later.
6. **One seed per run.**
7. **GEO-Bench tasks**: every task that uses only Sentinel-2 data and fits the single-label probes; the Phase 6
   research step produces the final list (candidates: m-eurosat, m-brick-kiln, m-so2sat).
8. **Web weights**: the user downloads `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` later. Phase 5 code and
   tests do not need the file; its manual check and the web runs wait for it.
9. **The teacher is evaluated**, as in DINO.

10. **`--lora-blocks` in `train.py` defaults to 0** (no LoRA; only the extra-band kernel trains).
    ~~It accepts 0–3 only.~~ **Changed 2026-12-15 (user):** it accepts any number from 0 to the number of blocks
    of the model (24 for ViT-L), so LoRA in every block is reachable as `--lora-blocks 24`. Whether such a run
    is in the ablation list is decided with the run list. `add_lora` and `build_model` keep "all blocks" as
    their own default. A `config.json` from before this change has no `lora_blocks` key and is read as "all
    blocks", so the old smoke run still resumes.

## Open questions

1. **The run list itself**: which combinations of the five parameters, and which row is the baseline. Needed
   before Phase 7.

## Progress log

- **Phase 1 (2026-12-15): done, not committed.** New: `finetuning/tracking.py`, `finetuning/tests/test_tracking.py`
  (6 tests); 4 tests added to `test_train.py`; `train.py` flags `--mlflow-experiment`, `--mlflow-uri`,
  `--run-name`; `mlflow` in `requirements.txt`; `mlflow.db` and `mlartifacts/` in `.gitignore`.
  `.venv/bin/pytest -q` → 119 passed, 1 skipped (baseline 109 passed, 1 skipped). **Deviations:** SQLite store
  instead of `mlruns/` (decision 4, approved by the user); the three MLflow flags are left out of `config.json`
  and of the logged settings, so the saved settings do not depend on whether a run is tracked; a run stopped
  with `--stop-at` is marked FINISHED in MLflow until it is resumed; an error marks it FAILED. Manual check:
  20 real steps on ViT-L SAT (MPS, 43 s) into a scratch store; read back with the MLflow client: 21 settings,
  6 step curves plus `seconds` at steps 1–20, 7 `holdout/*` curves at steps 10 and 20. Not looked at in the
  `mlflow ui` browser page.
- **Phase 2 (2026-12-15): done, not committed.** Code shown to the user and approved before writing.
  `add_lora(..., blocks=None)`, `build_model(..., lora_blocks=None)`, `train.py --lora-blocks N` (first N
  blocks, default 0, `lora_blocks` in `RESUME_KEYS`); the resume check in `train.py` moved before the models are
  built. 12 new tests (3 in `test_lora.py`, 5 in `test_model.py`, 4 in `test_train.py`). Existing tests changed,
  as shown to the user: `run_args` in `test_train.py` passes `--lora-blocks 2` so the older tests still train LoRA
  matrices, and the three-step test compares against a model with LoRA in blocks 0 and 1. `.venv/bin/pytest -q`
  → 131 passed, 1 skipped (baseline 119 passed, 1 skipped). **Deviation:** no upper limit of 3 (answer 10).
  **Left for Phase 7:** the README's finetuning section still describes LoRA as on by default.
- **Phase 3 (2026-12-15): done, not committed.** Code shown to the user and approved before writing.
  `build_model(..., train_rgb=False)` (constant `RGB_PATCH_EMBED`), `train.py --train-rgb` (`train_rgb` in
  `RESUME_KEYS`; a saved config without the key is read as frozen). 5 new tests (3 in `test_model.py`, 2 in
  `test_train.py`); the Phase 2 legacy-resume test now also leaves `train_rgb` out of its old config.
  `.venv/bin/pytest -q` → 136 passed, 1 skipped (baseline 131 passed, 1 skipped). **Deviations:** none.
  **Decision (user):** AdamW's weight decay also applies to the RGB kernel and bias when they train; no
  exclusion. Watch the anchor distance for drift.
- **Phase 4 (2026-12-15): done, not committed.** Code shown to the user and approved before writing.
  `drop_extra_bands` and `compute_loss(..., band_dropout=0.0)` in `objective.py`; the anchor is computed
  without gradient at weight 0; `train.py --band-dropout P` (`band_dropout` in `RESUME_KEYS`; a saved config
  without the key is read as 0). The hold-out check never drops bands. 10 new tests (8 in `test_objective.py`,
  2 in `test_train.py`); the legacy-resume test also leaves `band_dropout` out of its old config.
  `.venv/bin/pytest -q` → 146 passed, 1 skipped (baseline 136 passed, 1 skipped). **Deviations:** none.
  Not run on real data with dropout yet.
- **Phase 5 (2026-12-15): skipped on the user's instruction.** Nothing changed. The web-weights ablation waits
  for it (and for the weights file).
- **Phase 6, research step (2026-12-15): done.** `docs/research/geobench-s2-bands.md`. Units map for m-eurosat,
  m-brick-kiln and m-so2sat (so2sat × 10,000). Stored band names are wrong in eurosat and brick-kiln, so bands
  are picked by stored index. Missing: brick-kiln B6 and B9, so2sat B1 and B9. m-eurosat is L1C. m-bigearthnet
  matches best but is multi-label. **Waiting for the user** on the L1C choice before code is drafted. No code
  changed.
- **Phase 6 (2026-12-15): done, not committed.** Draft shown to the user and approved before writing. User
  decision: m-eurosat (L1C) is z-scored with the same L2A statistics as training. New:
  `benchmarking/data_s2.py` (`S2_LAYOUTS`, `GeoBenchS2`, `RGBOnly`), `benchmarking/tests/test_data_s2.py`;
  `extract_features.py --adapter <run> [--which teacher|student]`, `--fixed-rgb`, `--mmearth`;
  `finetuning/data.py: extra_band_stats`. 18 new tests, three of them on the real downloads.
  `.venv/bin/pytest -q` → 164 passed, 1 skipped (baseline 146 passed, 1 skipped). **Deviations (approved):**
  `GeoBenchS2` is in its own file, because `finetuning/data.py` imports `benchmarking/data.py` and the reverse
  import would be circular; `extra_band_stats` added to `finetuning/data.py`; the flags `--fixed-rgb` and
  `--mmearth` for the same-scaling RGB baseline. Feature folders are named `<run>-<which>-step<N>`.
  **Manual check on real m-eurosat** (ViT-L SAT, MPS, about 6 min per extraction, output in scratch):
  plain `--fixed-rgb` kNN 87.8/87.4, linear 93.9/95.3 (val/test); old smoke run, teacher at step 100, all bands:
  kNN 89.2/88.2, linear 94.6/95.2; for reference the existing percentile-RGB result is kNN 89.4/88.8, linear
  94.3/93.9. Differences under about 1.5 points are noise at 1,000 test images. m-brick-kiln and m-so2sat were
  checked through the band-value tests only, not through a full extraction.
- **Phase 7 (2026-12-15): deferred on the user's instruction.** Nothing changed.
- **First tracked run launched (2026-12-15):** `weights/finetuned/lora3-rgbfrozen-nodrop-anchor`, MLflow
  experiment `ablations`: `--lora-blocks 3`, RGB patch embedding frozen, no band dropout, anchor weight 1,
  2,000 steps (the longer baseline length agreed in answer 5), SAT weights, MPS.
