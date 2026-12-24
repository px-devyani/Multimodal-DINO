# Plan: Move the evaluation code to `main`, without Panopticon
- **Date:** 2026-12-24
- **Research:** none; based on `git diff origin/main panopticon-fusion`
- **Status:** Done (approved 2026-12-24)

## Goal
`main` has the finetuning monitor and everything needed to evaluate DINOv3 and finetuned models on the classification
tasks, on the Mac and on a CUDA GPU, and does not contain or need any Panopticon code. `panopticon-fusion` keeps working
and shares that code with `main`.

## Out of scope
- **Segmentation** (`segmentation.py`, `dataset_specs.py`): moves after Phase 4 of
  [finetuned-vs-dino-sentinel-tasks.md](finetuned-vs-dino-sentinel-tasks.md), when a script without Panopticon runs it.
- Removing Panopticon from the documents that are already on `main`.
- Rewriting history or deleting `panopticon-fusion`.

## Approach
A new branch `evaluation-to-main` starts from `origin/main`, in a separate worktree, so the current checkout is not
disturbed. Files without Panopticon are taken over as they are. Mixed files get only the non-Panopticon changes.

After the merge, `main` is merged back into `panopticon-fusion`. That branch already holds all of this code, so its files
must not change. This is checked, and it proves that nothing was lost or altered on the way.

Not chosen: cherry-picking the commits. `37d5d46` and `63dc271` mix both parts, so they would bring Panopticon along.

## Files to change on `main`

| File | Change | How |
|---|---|---|
| `finetuning/monitor.py`, `finetuning/tests/test_monitor.py` | new: effective rank and kNN | as is |
| `finetuning/scripts/train.py`, `finetuning/tests/test_train.py` | `--monitor-every` and the `--knn-*` options | as is |
| `misc/backbone.py`, `misc/tests/test_backbone.py` | CUDA by default, full-precision convolutions | as is |
| `benchmarking/scripts/spectral_probe.py` | the same two | as is |
| `benchmarking/data_s2.py` | `ZeroExtraBands` | as is |
| `benchmarking/features.py` | `extract_fn` argument | as is |
| `benchmarking/probes.py`, `benchmarking/tests/test_probes.py` | z-scoring, two feature sets side by side | as is |
| `benchmarking/scripts/evaluate.py`, `benchmarking/tests/test_evaluate.py` | `--features-b`, `--standardise` | as is, but the docstring example names no Panopticon folder |
| `benchmarking/scripts/extract_features.py` | CUDA, full precision, `--adapter-bands` | split: no `--panopticon` options or imports |
| `benchmarking/tests/test_features.py` | tests of `--adapter-bands` and `extract_fn` | split: two Panopticon tests stay behind |
| `README.md` | the new options | split |
| `docs/plans/finetuning-erank-knn-monitor.md`, `docs/plans/finetuned-vs-dino-sentinel-tasks.md`, `docs/results/finetuned-10ep-vs-dino.md`, this plan | new | as is |

**Stays on `panopticon-fusion`:** `panopticon.py`, `complementarity.py`, `diagnose_features.py`,
`diagnose_segmentation.py`, `segmentation.py`, `dataset_specs.py`, their tests, and the Panopticon plans, research and
results.

## Phases
### Phase 1: Build the branch
- [x] Before: Phase 2 of the evaluation plan is committed on `panopticon-fusion` and pushed.
- [x] Tests first: the existing tests move with their code; no new behaviour, so no new tests.
- [x] Changes: the table above, in four commits: CUDA and precision, monitor, probes and RGB-only option, documents.
- [x] Verify:
  - no Panopticon import or option in any Python file of the branch;
  - full suite on the Mac and on the server;
  - features of m-eurosat for the baseline and the finetuned model equal those made on `panopticon-fusion`.
- [x] Stop for review.

### Phase 2: Merge
- [x] Changes: merge into `main` and push, after an explicit go; then merge `main` into `panopticon-fusion` and push.
- [x] Verify: `panopticon-fusion` has the same files before and after, except for conflicts listed in the report; full
  suite on `main` and on `panopticon-fusion`; Mac, GitHub and server on the same commits.

## Risks
- **The two versions of `extract_features.py` drift apart.** Both branches will edit it. New evaluation code goes to
  `main` first and is merged into `panopticon-fusion` from there.
- **Merging back conflicts** in the three split files. The `panopticon-fusion` version is kept, as it contains both parts.
- **Documents on `main` link to Panopticon results** that are only on the other branch. Links in moved files are checked.

## Open questions
1. After the review, merge into `main` directly, or open a pull request on GitHub? Recommended: directly, since you review
   the branch before the merge.

## Progress log
- **Phase 1 (2026-12-24): done, waiting for review.** Branch `evaluation-to-main`, three code commits and one for the
  documents. No Python file on it mentions Panopticon. Full suite: 281 passed, 1 skipped, on the Mac and on the server.
  The skipped test needs the network.
  - m-eurosat features: the finetuned model's are bit-identical to the stored ones, with all bands and with RGB only.
    The baseline's are bit-identical to those of `panopticon-fusion` with the same command. They differ from the stored
    ones by up to 0.003 because those were made with batch size 64 and the default is 32.
  - Deviation: one link in `finetuned-vs-dino-sentinel-tasks.md` pointed to a Panopticon plan that is not on `main`; it
    is now plain text.
- **Phase 2 (2026-12-24): done.** Merged into `main` directly, without a pull request, then `main` into
  `panopticon-fusion`. Conflicts in the four files that had been split (`README.md`, `extract_features.py`,
  `evaluate.py`, `test_features.py`); the `panopticon-fusion` version was kept, as it contains both parts. Its files are
  the same as before, apart from this log. Full suite, Mac and server: `main` 281 passed, 1 skipped;
  `panopticon-fusion` 367 passed, 2 skipped. The skipped tests need the network.
