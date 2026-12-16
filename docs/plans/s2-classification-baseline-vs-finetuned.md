# Plan: Original DINOv3-SAT vs finetuned weights on Sentinel-2 classification (GEO-Bench and GEO-Bench-2)
- **Date:** 2026-12-16
- **Research:** [geobench-s2-bands.md](../research/geobench-s2-bands.md), [dinov3-geobench-protocol.md](../research/dinov3-geobench-protocol.md)
- **Related plans:** [dinov3-geobench-inference.md](dinov3-geobench-inference.md) (probes; its Phase 6 is the
  multi-label probe, awaiting approval), [ablations-mlflow-tracking.md](ablations-mlflow-tracking.md) (its
  Phase 6, adapter evaluation, is done but not committed)
- **Status:** In progress

## Goal
One table that, for every Sentinel-2 classification task in GEO-Bench and GEO-Bench-2, shows kNN and linear-probe
test scores for (a) the original DINOv3-SAT ViT-L weights and (b) the finetuned weights, with the difference.
Both sides use the same data loading, the same RGB scaling and the same probe settings, so the only thing that
differs is the adapter (LoRA + extra-band patch embedding) and the 9 extra bands it reads.

## Tasks in scope
| Task | Benchmark | Label | Status of the pipeline today |
|---|---|---|---|
| m-eurosat | GEO-Bench | single | ready (`GeoBenchS2` layout exists) |
| m-brick-kiln | GEO-Bench | single | ready (B6, B9 zero-filled) |
| m-so2sat | GEO-Bench | single | ready (B1, B9 zero-filled) |
| So2Sat | GEO-Bench-2 | single | same data as m-so2sat ("no modifications" per the GEO-Bench-2 appendix); reported once, labelled for both |
| m-bigearthnet | GEO-Bench | multi-label | data on disk; no band layout, no multi-label probe |
| BigEarthNet V2 | GEO-Bench-2 | multi-label | not downloaded; no loader |
| TreeSatAI | GEO-Bench-2 | multi-label | not downloaded; no loader; source S2 patches are 6×6 px (60 m) or 20×20 px (200 m), GEO-Bench-2's variant not documented (see Decisions) |

## Out of scope
- Segmentation, regression, detection and time-series tasks.
- Non-Sentinel-2 tasks (m-forestnet, m-pv4ger).
- Sentinel-1 channels (ignored, as today).
- Training new adapter runs, and logging probe results to MLflow (deferred Phase 7 of the ablations plan).
- Re-tuning probe settings: kNN k ∈ {5,10,20,50}, linear probe 2400 iterations, 16-value LR grid, CLS + mean
  patch token, resize to 224, selection on valid, report on test, seed 0.

## Approach
The single-label half needs no new model or data code: `extract_features.py --fixed-rgb` gives the baseline on
the fixed RGB scaling, `--adapter RUN_DIR` gives the finetuned model on all 12 bands, and `evaluate.py` runs both
probes. What is missing is the comparison itself, so Phase 1 adds a small script that reads
`results/summary.csv` and prints baseline, finetuned and delta per task and method. Phase 2 is the runs.

- **Baseline is `--fixed-rgb`, not the existing percentile-RGB numbers.** Otherwise the RGB scaling is
  confounded with finetuning (research note, point 5). The percentile-RGB numbers already in
  `results/summary.csv` are shown as a third reference column, not as the baseline.
- **Finetuned = EMA teacher** of the chosen run, since that is the model the objective is built to produce;
  the student can be added with one more extraction if wanted.
- **Three seeds for the linear probe** (0, 1, 2), reported as mean ± std. kNN is deterministic and is run
  once. The seed only changes the probe's initialisation and batch order, not the features or the splits, so
  the std understates the uncertainty from the small test sets (about 1,000 samples per m- task, roughly ±1.5
  points at 90% accuracy). `summary.csv` has no seed column today, so `evaluate.py` gains one in Phase 1.
- **Multi-label (Phases 3–5)** reuses the feature pipeline and adds a multi-label path to the probes: linear
  probe with BCE, kNN with similarity-weighted per-class votes, metric micro-F1 at threshold 0.5 plus mAP.
  This is the same design as the pending Phase 6 of the inference plan; if approved here, that phase is closed
  there with a pointer to this plan.
- **GEO-Bench-2 (Phase 5)** depends on downloading data and installing `geobench_v2`, so it is last and gated
  on the open questions.

## Files to change
| File | Change | Why |
|---|---|---|
| `benchmarking/scripts/compare_results.py` (new) | Read `summary.csv`, pair baseline and finetuned rows per task and method, aggregate seeds, write a markdown table | The comparison deliverable |
| `benchmarking/tests/test_compare_results.py` (new) | Tests for pairing, delta, seed mean ± std, missing rows, duplicate rows | TDD for the above |
| `benchmarking/scripts/evaluate.py` | Phase 1: `seed` column in `summary.csv`, seed in the JSON file name so seeds do not overwrite each other | Three-seed linear probe |
| `docs/results/s2-baseline-vs-finetuned.md` (new) | The generated table plus the caveats | Persist the result |
| `benchmarking/probes.py` | Phase 3: multi-label kNN and linear probe, micro-F1 and mAP | m-bigearthnet, BigEarthNet V2, TreeSatAI |
| `benchmarking/tests/test_probes.py` | Phase 3: multi-label probe tests (existing tests untouched) | TDD |
| `benchmarking/scripts/evaluate.py` | Phase 3: `--multilabel` switch, metric name in the output | Run the new probes |
| `benchmarking/data_s2.py` | Phase 4: m-bigearthnet band layout, multi-hot labels allowed | Load the task with 12 bands |
| `benchmarking/tests/test_data_s2.py` | Phase 4: layout and multi-hot label tests | TDD |
| `benchmarking/data_gb2.py` (new), `benchmarking/tests/test_data_gb2.py` (new), `requirements.txt` | Phase 5: GEO-Bench-2 loaders for BigEarthNet V2 and TreeSatAI | GEO-Bench-2 tasks |

`benchmarking/scripts/extract_features.py` should not need changes for Phases 1–4; if Phase 4 or 5 shows it
does, I stop and ask.

## Phases
### Phase 0: Commit the pending work (no code change)
- [x] The evaluation path this plan relies on (`benchmarking/data_s2.py`, the `--adapter` / `--fixed-rgb`
      modes, `finetuning/tracking.py`) is uncommitted. Run the full suite, then commit it via `/wrapup` or as
      you prefer, so the results are tied to a commit.
- [x] Verify: `.venv/bin/pytest -q`

### Phase 1: Comparison script
- [x] Tests first (`benchmarking/tests/test_compare_results.py`):
  - pairs the baseline and finetuned rows of a task and method and computes the delta in points;
  - a task with only one side appears with the other side empty, not dropped;
  - linear-probe rows with different seeds are aggregated to mean ± std (sample std); the delta is the
    difference of means;
  - when a (task, features, method, seed) row appears more than once in `summary.csv` (it is append-only), the
    last one is used; old rows without a seed column read as seed 0;
  - the optional reference column (percentile RGB) is filled when present;
  - output is a markdown table with one row per task × method.
- [x] Changes: `benchmarking/scripts/compare_results.py` with args `--summary`, `--baseline TAG`,
      `--finetuned TAG`, `--reference TAG` (optional), `--tasks`, `--out`. In `evaluate.py`: write `seed` to
      `summary.csv` (migrating the header of the existing file) and to the per-run JSON name; `--skip-knn` so
      seeds 1 and 2 do not repeat the kNN.
- [x] Verify: `.venv/bin/pytest -q`

### Phase 2: Single-label runs and report (no code change)
- [x] For m-eurosat, m-brick-kiln, m-so2sat: extract baseline features (`--fixed-rgb`), extract finetuned
      features (`--adapter weights/finetuned/lora3-rgbfrozen-nodrop-anchor --which teacher`), run
      `evaluate.py` on both with seeds 0, 1, 2. Long runs go in the background, logs to `results/logs/`.
- [x] Sanity checks before trusting the numbers:
  - baseline `--fixed-rgb` on m-eurosat reproduces the earlier manual check (kNN 87.4, linear 95.3 on test);
  - finetuned features differ from baseline features (the adapter is actually loaded);
  - RGB channels fed to both models are identical.
- [x] Generate `docs/results/s2-baseline-vs-finetuned.md` with `compare_results.py`; add the caveats (missing
      bands per task, m-eurosat L1C, what the seed std does and does not cover) and label the m-so2sat row as also being GEO-Bench-2 So2Sat.
- [x] Verify: `.venv/bin/pytest -q`; table reviewed by you.

### Phase 3: Multi-label probes
- [ ] Tests first (`benchmarking/tests/test_probes.py`, additions only):
  - micro-F1 and mAP on hand-computed toy cases;
  - multi-label kNN on separable synthetic features recovers the labels;
  - multi-label linear probe (BCE) on separable synthetic features reaches near-perfect micro-F1;
  - single-label functions give the same results as before (existing tests stay as they are).
- [ ] Changes: multi-label kNN and linear probe in `probes.py`; `--multilabel` in `evaluate.py`; `summary.csv`
      gets a `metric` column (existing rows read as accuracy).
- [ ] Verify: `.venv/bin/pytest -q`

### Phase 4: m-bigearthnet, 12 bands
- [ ] Tests first (`benchmarking/tests/test_data_s2.py`, additions only): the m-bigearthnet layout maps stored
      indices to the 12 training bands; multi-hot labels pass through; value scale is reflectance × 10,000.
- [ ] Before coding: check the stored band order against per-band medians, as was done for eurosat and
      brick-kiln, and add the finding to the research note.
- [ ] Changes: `S2_LAYOUTS["m-bigearthnet"]` and multi-hot label handling in `data_s2.py`.
- [ ] Run baseline and finetuned, both probes; regenerate the report.
- [ ] Verify: `.venv/bin/pytest -q`

### Phase 5: GEO-Bench-2 (BigEarthNet V2, TreeSatAI)
- [ ] Short research step first (written to `docs/research/geobench2-s2-classification.md`): download size,
      split sizes, value scale, band order and processing level of both datasets. Report sizes before
      downloading. For TreeSatAI, read the Sentinel-2 patch size from the downloaded file (1.77 GB per the HF
      card) and stop for a decision: evaluate, or drop. Stop and report before writing loaders.
- [ ] Tests first (`benchmarking/tests/test_data_gb2.py`): each loader returns 12 channels in training order,
      correct units, multi-hot labels, on a tiny synthetic sample.
- [ ] Changes: `benchmarking/data_gb2.py`; dependency in `requirements.txt`.
- [ ] Run baseline and finetuned, both probes; regenerate the report.
- [ ] Verify: `.venv/bin/pytest -q`

## Risks
- **Unfair baseline.** Using the percentile-RGB results as the baseline would mix two changes. Covered by using
  `--fixed-rgb` and the m-eurosat reproduction check in Phase 2.
- **Adapter silently not applied.** Covered by the feature-difference check in Phase 2.
- **Noise read as signal.** Three probe seeds give a std for the linear probe, but the test sets are small
  (about 1,000 samples per m- task, so roughly ±1.5 points at 90% accuracy) and the seed std does not cover
  that. The report states both next to the table.
- **Missing bands and L1C.** Zero-filled bands on brick-kiln and so2sat, and the L1C shift on m-eurosat, can
  hide or distort a gain. The report lists them per task; no correction is applied (your earlier decision for
  m-eurosat).
- **Wrong band order in a new task.** Phases 4 and 5 check medians before any layout is trusted.
- **BigEarthNet V2 size.** The full dataset is large; a subset may be needed for kNN and probe to be practical
  on this machine. Decided after the Phase 5 research step.
- **Changing `summary.csv` columns** (Phase 3) could break readers of the file. Covered by a test that old rows
  still load in `compare_results.py`.

## Decisions (answered 2026-12-16)
1. **Finetuned run:** `weights/finetuned/lora3-rgbfrozen-nodrop-anchor` (2000 steps, 3 LoRA blocks, RGB frozen,
   anchor 1.0). The answer to "teacher only, or student as well" was "yes"; I read that as confirming the run
   and use the EMA teacher only. Say so if you also want the student.
2. **Multi-label:** in scope, Phases 3–5 included.
3. **GEO-Bench-2 downloads:** allowed (BigEarthNet V2 and TreeSatAI from Hugging Face, `geobench_v2`
   installed); sizes are reported before each download starts.
4. **TreeSatAI patch size, from the documentation:**
   - Zenodo record 6780578 (source archive): Sentinel-2 patches are "60 x 60 m (6 x 6 pixels) and 200 x 200 m
     (20 x 20 pixels)" at 10 m, 12 bands (no B10); aerial patches are 304 × 304 px at 0.2 m.
   - IGNF/TreeSatAI-Time-Series: 6×6 px, Level-2 reflectance, 10 bands.
   - GEO-Bench-2 (`aialliance/treesatai`, 1.77 GB): ships aerial, S1 and S2, 15 classes in the loader; neither
     the card nor the loader says which Sentinel-2 variant it uses. To be read from the file in Phase 5.
   - Consequence: at 6×6 px a tile resized to 224 gives the model about one real pixel per 2×2 patches; at
     20×20 px it is still below m-so2sat's 32 px. Decision deferred to the Phase 5 research step.
   - Not stated in any source read: the processing level of the single-image Sentinel-2 patches.
5. **Seeds:** linear probe over 3 seeds, mean ± std.
6. **Phase 0:** commit the pending work before the runs.

## Open questions
- TreeSatAI: evaluate or drop, once its Sentinel-2 patch size in GEO-Bench-2 is known (Phase 5).
- BigEarthNet V2: full dataset or a subset, once its size is known (Phase 5).

## Progress log
(Filled in during implementation: phase, date, result, notes.)

- **Phase 0, 2026-12-16:** pending work committed on `main` (ablation options, MLflow tracking, 12-band
  GEO-Bench evaluation path, plans and research notes). Tests: 164 passed, 1 skipped. No code change.
- **Phase 1, 2026-12-16:** `compare_results.py` and the seed column in `evaluate.py`. Tests: 175 passed,
  1 skipped (11 new). Notes: the tests for the `evaluate.py` changes are in `test_compare_results.py`, since
  `evaluate.py` had no test file; seed 0 keeps the old JSON name (`<tag>.json`), other seeds write
  `<tag>-seed<N>.json`; `compare_results.py` also takes `--reference-name` for the extra column's title.
  Checked by hand on a scratch copy of `summary.csv` with three seeds; `results/` itself is untouched.
- **Phase 2, 2026-12-16:** runs on m-eurosat, m-brick-kiln, m-so2sat; report in
  `docs/results/s2-baseline-vs-finetuned.md`. Tests: 175 passed, 1 skipped. No code change. Result: the
  finetuned teacher is not better than the original weights. Linear probe within noise on all three
  (-0.2, -0.7, -0.4 points); kNN +1.0 (eurosat), +1.5 (brick-kiln), -4.3 (so2sat). Baseline reproduces the
  earlier m-eurosat check (kNN 87.4, linear 95.3). CLS cosine similarity between the two models is 0.44-0.67,
  so the adapter is loaded and moves the features far. "Same RGB for both models" holds by construction and
  was not measured separately. `results/summary.csv` now has the `seed` column.
