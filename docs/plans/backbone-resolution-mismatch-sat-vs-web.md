# Plan: Satellite vs web DINOv3 backbone on Sentinel-2 — is the 0.6 m pretraining a problem at 10 m?

- **Date:** 2026-12-17
- **Research:** none new. Related: [input-size-sweep.md](../research/input-size-sweep.md) (a different
  mismatch: finetuning size vs evaluation size), [pretraining-data-strategy.md](../research/pretraining-data-strategy.md),
  [multispectral-gain-diagnosis-ablations.md](multispectral-gain-diagnosis-ablations.md)
- **Status:** Done (2026-12-17). Result: [sat-vs-web-backbone.md](../results/sat-vs-web-backbone.md)

## Goal

A results table that puts the frozen DINOv3 ViT-L/16 **web** weights (LVD-1689M) next to the frozen
**satellite** weights (SAT-493M, 0.6 m Maxar) on the five Sentinel-2 classification tasks we already use
(m-eurosat, m-brick-kiln, m-so2sat, m-bigearthnet, benv2), RGB only, same probes, same seeds. From it we can
say whether pretraining on 0.6 m satellite imagery gives any advantage on 10 m imagery.

Decision rule, on the linear probe (mean of seeds 0, 1, 2), with kNN as a second reading:

| Outcome | Reading |
|---|---|
| Web is level with or ahead of satellite on most tasks (mean delta ≥ −0.5 points) | The satellite pretraining does not transfer its advantage to 10 m. The mismatch is a real cost; run the pixel-scale sweep next to confirm it is scale and not sensor. |
| Satellite is ahead by more than about 2 points on most tasks | The satellite features transfer despite the resolution gap. Resolution is not the bottleneck. |
| In between, or mixed signs across tasks | Not decided by this test. Say so; the pixel-scale sweep is the next step. |

The test sets have 1,000 tiles (benv2 more), so a single-task difference under about 1.5 points is noise.

## Out of scope

- The pixel-scale sweep (enlarge a fixed footprint 1× to 8× at a fixed patch grid) and the RGB-only LoRA
  finetune. Each gets its own plan if this test points to a mismatch.
- Any finetuning, and any change to the finetuned checkpoint or to `finetuning/`.
- Other model sizes (ViT-7B) and non-Sentinel-2 tasks.
- Paired bootstrap intervals.

## Approach

Both checkpoints are ViT-L/16 distilled from a ViT-7B teacher with the same method, so the architecture and
recipe are matched and the pretraining data is the main difference. We reuse the existing `--fixed-rgb` path
(`extract_features.py` → `evaluate.py` → `compare_results.py`), so the satellite column is the baseline already
in `results/summary.csv` and nothing is re-run for it.

One code change is needed. `GeoBenchS2` normalises RGB with the satellite mean/std, hard-coded
(`benchmarking/data_s2.py:69-70`). The web weights expect the ImageNet mean/std (DINOv3 README). Feeding
them satellite-normalised input would handicap the web model and bias the test toward "satellite is better".
So: add a `--norm {sat,imagenet}` option to `extract_features.py`, default `sat`, used by the `--fixed-rgb`
path only. The feature tag gets a `-imagenetnorm` suffix only when the option is not the default, so every
existing cached feature folder and results row keeps its name.

As a check that the conclusion is not a normalisation artefact, the web weights are also run once with `sat`
normalisation on m-bigearthnet.

Alternatives not chosen:
- **Pick the normalisation from the weights file name.** Less typing, but hidden behaviour, and it blocks the
  normalisation check above.
- **Use the percentile-scaled RGB path instead of `--fixed-rgb`.** It is also satellite-normalised, has no
  benv2 support, and would not line up with the baseline numbers already reported.

What this test cannot do: it does not separate resolution from sensor (Maxar pansharpened RGB vs Sentinel-2
radiometry) or from the size and variety of the pretraining data. A web win says "0.6 m satellite pretraining
does not help here"; the pixel-scale sweep is what isolates resolution.

## Files to change

| File | Change | Why |
|---|---|---|
| `benchmarking/data.py` | Add `IMAGENET_MEAN`, `IMAGENET_STD` next to `SAT_MEAN`, `SAT_STD` | One place for normalisation constants |
| `benchmarking/data_s2.py` | `GeoBenchS2.__init__` takes `rgb_mean=SAT_MEAN, rgb_std=SAT_STD` and uses them at line 89 | Web weights need ImageNet normalisation; default keeps current behaviour |
| `benchmarking/scripts/extract_features.py` | `--norm {sat,imagenet}` (default `sat`); passed to `GeoBenchS2` in `extract_all_bands`; tag suffix when not default; error if combined with `--adapter` or used without `--fixed-rgb` | Select the normalisation; keep existing tags stable |
| `benchmarking/tests/test_data_s2.py` | New tests (Phase 1) | TDD |
| `benchmarking/tests/test_features.py` | New tests (Phase 1) | TDD |
| `docs/results/sat-vs-web-backbone.md` | New: table, reading, limits, reproduce commands | Persist the result |
| `docs/plans/multispectral-gain-diagnosis-ablations.md` | One progress-log entry linking the result | Keep the diagnosis record complete |
| `README.md` | Two lines in "Weights": where the web checkpoint comes from, and `--norm imagenet` | So the run can be repeated |

`misc/convert_hf.py` and `misc/scripts/convert_hf_weights.py` change only if the answer to open question 1 is
"convert from Hugging Face"; that would be an extra phase, planned then.

## Phases

### Phase 1: Normalisation option (code, about 40 lines)
- [x] Tests first:
  - `test_data_s2.py`: with `rgb_mean`/`rgb_std` set to the ImageNet values, the RGB channels equal
    `(rgb_to_unit(raw) − IMAGENET_MEAN) / IMAGENET_STD`; the extra-band channels are unchanged.
  - `test_data_s2.py`: with no arguments the output is identical to today's (existing tests stay as they are).
  - `test_features.py`: `--fixed-rgb --norm imagenet` writes to `<model>-<weights>-fixedrgb-imagenetnorm`;
    `--fixed-rgb` alone still writes to `<model>-<weights>-fixedrgb`.
  - `test_features.py`: `--norm imagenet` with `--adapter`, or without `--fixed-rgb`, is rejected by `parse_args`.
- [x] Changes: the three code files in the table above.
- [x] Verify: `.venv/bin/pytest -q` (full suite). Report pass/fail counts.

### Phase 2: Web weights, features, probes (runs only, no code)
- [x] Get `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` into `weights/` (see open question 1). `weights/` is
      not committed.
- [x] Sanity check before the long runs: load with `load_backbone`, extract m-eurosat, confirm kNN is far
      above chance. Catches a wrong file or a wrong architecture variant early.
- [x] Extract with `--fixed-rgb --norm imagenet` for the five tasks (benv2 from `--gb2-dir`).
- [x] Evaluate exactly as the baseline was: kNN once, linear probe seeds 0, 1, 2; `--multilabel` and the wide
      `--lrs` grid from `docs/results/s2-baseline-vs-finetuned.md` for m-bigearthnet and benv2.
- [x] Normalisation check: web weights with `--norm sat` on m-bigearthnet, same evaluation.
- [x] Verify: the satellite rows printed by `compare_results.py` match the baseline column of
      `docs/results/s2-baseline-vs-finetuned.md` to the digit (proves nothing was re-run or overwritten).
      Logs in `results/logs/`.
- Tests: none added; no code changes in this phase.

### Phase 3: Write up
- [x] `compare_results.py --baseline <sat tag> --finetuned <web tag>` for the five tasks. The script's column
      headers say "Baseline" and "Finetuned"; the write-up relabels them "Satellite" and "Web" by hand.
- [x] Write `docs/results/sat-vs-web-backbone.md`: table, which row of the decision rule applies, the
      normalisation check, limits, reproduce commands.
- [x] Add the progress-log entry to the diagnosis plan and the two README lines.
- [x] Verify: `.venv/bin/pytest -q` once more (docs only, expected unchanged).
- Tests: none added.

## Risks

- **Existing results change by accident.** The default must stay `sat` with unchanged tags. Covered by the
  "no arguments" test, the tag test, and the digit-for-digit check in Phase 2.
- **Wrong normalisation decides the result.** Covered by the normalisation check on m-bigearthnet. If the two
  web runs differ by more than the satellite–web gap, the result is reported as not decided.
- **Wrong weights file or variant.** `load_backbone` already refuses ViT-L files not ending in `-8aa4cbdd.pth`
  or `-eadcf0ff.pth`; the m-eurosat sanity check covers a corrupt or mismatched file.
- **Over-reading.** One model size, five tasks, small test sets, resolution not separated from sensor. The
  write-up states these under "Limits".
- **Uncommitted work.** `benchmarking/probes.py` and `benchmarking/tests/test_probes.py` are modified in the
  working tree. This plan does not touch them, but the probes will run with those changes (see open question 3).

## Open questions

Defaults assumed at approval, not yet confirmed: (1) option a, Meta's `.pth`; (2) the decision rule as
written; (3) unresolved — check before Phase 2; (4) m-bigearthnet only. Phase 1 depends on none of them.

1. **How do we get the web weights?** The converter in `misc/convert_hf.py` is written for the satellite
   variant only. Options: (a) you request Meta's original `.pth` through their download form and put it in
   `weights/` — no code, my recommendation; (b) download from Hugging Face
   (`facebook/dinov3-vitl16-pretrain-lvd1689m`, gated, needs your access request) and extend the converter,
   which adds a phase with its own tests. Either way the download is yours to approve.
2. **Is the decision rule acceptable** (level means mean linear-probe delta ≥ −0.5 points; clearly ahead means
   more than about 2 points on most tasks)?
3. **The uncommitted changes in `probes.py`**: are they the wide learning-rate grid already behind the
   reported baseline numbers? If not, the baseline may need re-running so both columns use the same probe.
4. **Is the normalisation check on m-bigearthnet alone enough**, or do you want it on all five tasks?

## Progress log

(Filled in during implementation: phase, date, result, notes.)

- **Phase 1, 2026-12-17:** `--norm {sat,imagenet}` added. `.venv/bin/pytest -q` → 216 passed, 1 skipped
  (baseline 214 passed, 1 skipped). Two tests added, one in each test file; each covers two of the four
  planned checks. No deviation. Not yet run with real web weights.
- **Phase 2, 2026-12-17:** web ViT-L/16 (Meta's `.pth`) run on the five tasks with `--norm imagenet`; no code
  change. Linear probe, web minus satellite: m-eurosat +0.60, m-brick-kiln -1.30, m-so2sat +5.95,
  m-bigearthnet -1.16 micro-F1 / -3.93 mAP, benv2 -1.66 micro-F1 / -0.39 mAP. kNN: m-eurosat +7.60,
  m-so2sat +6.69, the other three -0.6 to -3.2. Mixed signs, so the third row of the decision rule applies
  (not decided); "satellite clearly ahead on most tasks" is ruled out. Satellite rows match
  `docs/results/s2-baseline-vs-finetuned.md` to the digit. Normalisation check (web, `--norm sat`,
  m-bigearthnet): linear -0.36 micro-F1 / +0.08 mAP, kNN -1.6 / -2.1, so normalisation does not drive the
  linear result. **Deviation:** default learning-rate grid, not the wide one, because the current baseline
  uses the default grid with the summed loss (commit 9955777). The web model picked 1.0, the top, in 2 of 3
  m-bigearthnet seeds; a grid up to 20 (`results/satvsweb-lrcheck`) picked the same values, so it is not
  grid-limited. Logs: `results/logs/<task>-satvsweb.log`. Run script was a scratch file; the commands go in
  the Phase 3 write-up.
- **Phase 3, 2026-12-17:** wrote `docs/results/sat-vs-web-backbone.md`, one log entry in the diagnosis plan,
  two README lines. `.venv/bin/pytest -q` → 216 passed, 1 skipped. No deviation. Open questions closed:
  (1) Meta's `.pth`; (2) rule used as written; (3) the probe changes were committed as 9955777 and are behind
  the baseline; (4) normalisation check on m-bigearthnet only.
