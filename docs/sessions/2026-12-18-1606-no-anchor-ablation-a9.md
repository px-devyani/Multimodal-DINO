# No-anchor ablation run (A9)

- **Date:** 2026-12-18 16:06
- **Plan:** [multispectral-gain-diagnosis-ablations.md](../plans/multispectral-gain-diagnosis-ablations.md) (Phase 5, run A9)
- **Status:** Done

## Goal
Retrain the finetuned model without the anchor loss, everything else as in the existing run, and add it to
the ablation.

## What changed
- No code change. A new run, `weights/finetuned/lora3-rgbfrozen-nodrop-noanchor`, was trained from the SAT
  weights with `--anchor-weight 0` (2,000 steps, 50 minutes on MPS), tracked in MLflow experiment `ablations`.
- Its EMA teacher at step 2000 was evaluated on m-eurosat, m-so2sat and m-bigearthnet with the same probes
  and seeds as the existing run.
- `docs/results/ablation-results.md` is new: the ablation table with A0 (anchor 1.0) and A9 (anchor 0).
- Result: A9 is above A0 on all eight numbers. m-so2sat +5.7 kNN and +2.9 linear; m-bigearthnet +0.6 to +1.4;
  m-eurosat unchanged. Against the original weights A9 is +2.5 linear on m-so2sat and still −0.7 micro-F1 /
  −1.7 mAP linear on m-bigearthnet. The hold-out anchor distance ends at 0.247 (A0: 0.004).

## Important files edited
| File | What changed and why |
|---|---|
| `docs/results/ablation-results.md` | new: result, runs, table, limits, reproduce commands |
| `docs/plans/multispectral-gain-diagnosis-ablations.md` | one progress-log entry for run A9 |

## Decisions and trade-offs
- Trained by hand with `train.py`; the Phase 4 ablation runner is not built.
- Three tasks (the plan's ablation set), not five: m-brick-kiln and benv2 were not run for A9.
- The baseline and A0 numbers were taken from `results/summary.csv`, not re-run.
- The default of `--weights` in `train.py` was left as it is (asked and declined in chat).
- The A9 features were extracted while `extract_features.py` and `features.py` had uncommitted changes from
  other work (a `--window` option). At the default size without a window those changes do not alter the
  extraction path; this was read from the diff, not checked by re-extracting.

## Tests
- None added or changed (no code change).
- `.venv/bin/pytest -q` → 219 passed, 1 skipped. This is 3 more than the 216 of the last session; the extra
  tests are in the uncommitted `benchmarking/tests/test_features.py` of the other work.

## Follow-ups / open issues
- One training seed per run: a repeat of A0 or A9 with another seed is needed before the m-bigearthnet
  differences (0.6 to 1.4 points) can be trusted. No paired intervals.
- A9 on m-brick-kiln and benv2 is not run.
- Whether the anchor made A0 sensitive to the bands m-so2sat lacks (H5, experiment D2) is not tested.
- Runs A1 to A8 and A10 are not trained.
- Not committed here, from other work in the same checkout: `benchmarking/features.py`,
  `benchmarking/scripts/extract_features.py`, `benchmarking/tests/test_features.py`,
  `docs/plans/pixel-scale-sweep-frozen-backbone.md`.
- Not in git: the run folder, features, `results/summary.csv`, and the logs
  (`results/logs/train-lora3-rgbfrozen-nodrop-noanchor.log`, `results/logs/<task>-noanchor.log`).
