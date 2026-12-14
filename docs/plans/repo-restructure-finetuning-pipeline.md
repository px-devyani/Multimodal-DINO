# Plan: Restructure the repo into benchmarking and finetuning pipelines
- **Date:** 2026-12-14
- **Research:** none for the restructure (code read directly). Background for the finetuning pipeline:
  `docs/research/pretraining-data-strategy.md`
- **Status:** In progress (approved 2026-12-14, open questions resolved with the proposed defaults)

## Goal
- All GEO-Bench benchmark code (library, scripts, tests) lives under `benchmarking/`.
- A new `finetuning/` folder exists for the DINOv3 finetuning pipeline (dataset download, finetune code), set up
  so it can load the same backbone as the benchmark without copying code.
- `third_party/dinov3` is untouched.
- Behaviour is unchanged: the same 43 tests pass, and the README commands work from the new paths against the
  existing `weights/`, `features/` and `results/` folders.

## Out of scope
- The finetuning method itself (LoRA / hypernetwork, loss, training loop) and its dataset downloaders. They need
  their own research and plan; this plan only creates the folder they go into (Phase 4).
- Phase 6 (m-bigearthnet multi-label) and Phase 7 (segmentation) of `dinov3-geobench-inference.md`.
- Any change inside `third_party/dinov3`.
- Moving or regenerating the local data folders `weights/`, `features/`, `results/` (gitignored).
- Turning the repo into an installable package (`pyproject.toml`).

## Approach
Target layout:

```
misc/                      shared by both pipelines
  backbone.py              (from dgb/backbone.py)
  convert_hf.py            (from dgb/convert_hf.py)
  scripts/convert_hf_weights.py
  tests/test_backbone.py, test_convert.py
benchmarking/
  data.py, features.py, probes.py, paper_results.py   (from dgb/)
  scripts/download_task.py, extract_features.py, evaluate.py
  tests/test_data.py, test_download.py, test_features.py, test_probes.py, test_real_eurosat.py
finetuning/                new (Phase 4: scaffold only)
  README.md
  scripts/
  tests/test_scaffold.py
conftest.py                (from tests/conftest.py; its fixture is used by misc and benchmarking tests)
third_party/dinov3/        unchanged
weights/ features/ results/   unchanged, at the repo root, gitignored
docs/ README.md requirements.txt pytest.ini
```

Why this shape:
- **`misc/` for the backbone loader and weight converter.** Finetuning needs both. The alternatives are
  `finetuning` importing from `benchmarking` (couples the two pipelines) or copying the files (two loaders to keep
  in sync).
- **`dgb` is dropped as a package name.** Imports become `from benchmarking.features import ...` and
  `from misc.backbone import ...`. Keeping `benchmarking/dgb/` would leave the imports alone but adds a nesting
  level that means nothing.
- **Tests sit inside each folder**, so "all benchmark code" really is in one place. `pytest.ini` lists the three
  test folders, and `pytest -q` from the root still runs everything.
- **Data folders stay at the root.** `weights/` is shared by both pipelines. Moving `features/` and `results/`
  would need a manual move of local data for no gain. Scripts keep their defaults by resolving the repo root one
  level higher (`parents[2]`).
- **Files are moved with `git mv`** so history follows them.

## Files to change
| File | Change | Why |
|---|---|---|
| `dgb/backbone.py`, `dgb/convert_hf.py` | `git mv` to `misc/`; `convert_hf.py` imports `misc.backbone` | Shared code |
| `scripts/convert_hf_weights.py` | `git mv` to `misc/scripts/`; `ROOT = parents[2]`; import `misc.convert_hf` | Shared weights step |
| `tests/test_backbone.py`, `tests/test_convert.py` | `git mv` to `misc/tests/`; imports; `ROOT = parents[2]` | Follow the code |
| `tests/conftest.py` | `git mv` to `conftest.py` (root); import `misc.backbone` | Fixture is used by both test folders |
| `misc/__init__.py`, `misc/tests/__init__.py` | New, empty | Packages |
| `dgb/data.py`, `dgb/features.py`, `dgb/probes.py`, `dgb/paper_results.py`, `dgb/__init__.py` | `git mv` to `benchmarking/`; `features.py` imports `misc.backbone` and `benchmarking.data`; fix the `third_party` path in the `probes.py` docstring only if it changes (it does not) | Benchmark library |
| `scripts/download_task.py`, `scripts/extract_features.py`, `scripts/evaluate.py` | `git mv` to `benchmarking/scripts/`; `ROOT = parents[2]`; imports; usage lines in docstrings | Benchmark scripts |
| `tests/test_data.py`, `test_download.py`, `test_features.py`, `test_probes.py`, `test_real_eurosat.py`, `tests/__init__.py` | `git mv` to `benchmarking/tests/`; imports; `ROOT = parents[2]`; script paths `benchmarking/scripts/...` | Follow the code |
| `pytest.ini` | `testpaths = misc/tests benchmarking/tests finetuning/tests` | Find the moved tests |
| `README.md` | New layout section; command paths | Docs match the code |
| `docs/plans/dinov3-geobench-inference.md` | One note at the top: paths moved, link to this plan. Phase 6/7 file paths updated. | The open phases name old paths |
| `finetuning/__init__.py`, `finetuning/README.md`, `finetuning/scripts/.gitkeep`, `finetuning/tests/__init__.py`, `finetuning/tests/test_scaffold.py` | New | Phase 4 scaffold |

No assertion in any existing test is changed, only import lines and paths.

## Phases
### Phase 1: Shared code → `misc/`
- [x] Tests first: move `test_backbone.py` and `test_convert.py` to `misc/tests/`, and `conftest.py` to the root,
  with imports changed to `misc.*`. Update `pytest.ini`. They fail with `ModuleNotFoundError: misc`.
- [x] Changes: `git mv` `backbone.py`, `convert_hf.py` and `convert_hf_weights.py`; fix their imports and `ROOT`.
  Point the remaining `dgb` code and tests at `misc.backbone` (`dgb/features.py`, and any test that imports it).
- [x] Verify: `.venv/bin/pytest -q` → 43 passed. `.venv/bin/python misc/scripts/convert_hf_weights.py --help`.

### Phase 2: Benchmark library and tests → `benchmarking/`
- [x] Tests first: move the five benchmark test files to `benchmarking/tests/` with imports changed to
  `benchmarking.*` (script paths stay `scripts/...` in this phase, with `ROOT = parents[2]`). They fail on import.
- [x] Changes: `git mv` the four library modules and `__init__.py`; fix imports in them and in the three scripts
  still under `scripts/`. `dgb/` and `tests/` are now empty and gone.
- [x] Verify: `.venv/bin/pytest -q` → 43 passed.

### Phase 3: Benchmark scripts → `benchmarking/scripts/`, docs
- [x] Tests first: change the script paths in `test_download.py`, `test_features.py` and `test_probes.py` to
  `benchmarking/scripts/...`. They fail (file not found).
- [x] Changes: `git mv` the three scripts; `ROOT = parents[2]`; docstring usage lines. Update `README.md` and add
  the note to `dinov3-geobench-inference.md`.
- [x] Verify: `.venv/bin/pytest -q` → 43 passed. Manual check that the defaults still point at the root data:
  `.venv/bin/python benchmarking/scripts/evaluate.py --task m-eurosat --features features/m-eurosat/dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff`
  reproduces 93.9 linear / 88.8 kNN and writes to `results/` at the root.

### Phase 4: `finetuning/` scaffold
- [ ] Tests first: `finetuning/tests/test_scaffold.py`: `finetuning` imports, and `misc.backbone.load_backbone`
  is usable from it (random-init ViT-S forward, as the existing fixture does). Fails until the package exists.
- [ ] Changes: `finetuning/__init__.py`, `finetuning/scripts/.gitkeep`, and `finetuning/README.md` listing the
  planned parts (dataset download scripts, dataset classes, model adaptation, training loop, configs) and where
  outputs go (`weights/finetuned/`, gitignored already via `weights/`). README gets a "Finetuning" section
  pointing there.
- [ ] Verify: `.venv/bin/pytest -q` → 44 passed.
- Next: `/research` and `/plan` for the finetuning pipeline itself (see open questions 4–5).

## Risks
- **Scripts silently write to a new place.** `ROOT` is derived from the script's location; after the move
  `parents[1]` would be `benchmarking/`, so features and results would go to `benchmarking/features`. Covered by
  the Phase 3 manual run and by the existing `--help` subprocess tests (they run with `cwd=ROOT`).
- **`DEFAULT_DINOV3_REPO` breaks.** `misc/backbone.py` is at the same depth as `dgb/backbone.py`, so
  `parents[1] / "third_party"` still holds. `test_backbone.py` already asserts it.
- **Test-module name clashes** across the three `tests/` folders. Each has an `__init__.py`, so modules are
  `misc.tests.*`, `benchmarking.tests.*`, `finetuning.tests.*`.
- **Uncommitted work.** `docs/plans/dinov3-geobench-inference.md` has uncommitted edits (Phase 6 update and
  results), and two research files are untracked. This plan edits the first file in Phase 3; the existing edits
  are kept and should be committed before Phase 1 so the restructure diff is clean.
- **`.gitignore`** patterns (`features/`, `results/`, `weights/`) have no leading slash, so they would also
  ignore `benchmarking/features/` etc. No module has those names, so nothing is hidden.

## Open questions
1. **Shared code location:** `misc/` as proposed, or keep `backbone.py` and `convert_hf.py` inside
   `benchmarking/` and let `finetuning` import from there?
2. **Package name:** drop `dgb` (imports become `benchmarking.*`), as proposed?
3. **Tests:** inside each folder (`benchmarking/tests/`), as proposed, or one root `tests/` with subfolders?
4. **Phase 4 depth:** scaffold only, as proposed, with the finetuning pipeline in its own plan? If you want real
   code in this plan, I need: the method (Option (a) from the adaptation PDF: band hypernetwork + LoRA?), the
   first dataset (NAIP pilot?), and where training runs (this Mac on MPS, or a GPU machine).
5. **Order relative to Phase 6 (m-bigearthnet):** restructure first and then do Phase 6 on the new paths
   (proposed), or finish Phase 6 first?

### Decisions (approved 2026-12-14)
1. Shared code goes to `misc/`.
2. `dgb` is dropped; imports are `benchmarking.*` and `misc.*`.
3. Tests sit inside each folder.
4. Phase 4 is a scaffold only; the finetuning pipeline gets its own research and plan.
5. The restructure comes before Phase 6 (m-bigearthnet), which then uses the new paths.

## Progress log
- **Phase 1 (2026-12-14): done.** `.venv/bin/pytest -q` → 43 passed (baseline 43).
  `misc/scripts/convert_hf_weights.py --help` exits 0. Notes: `pytest.ini` is `testpaths = misc/tests tests`
  for now (the final three-folder value lands as `benchmarking/tests` and `finetuning/tests` appear in Phases 2
  and 4). `README.md` still names `scripts/convert_hf_weights.py` and `tests/test_convert.py` until Phase 3.
  The pre-existing uncommitted doc edits were not committed first (see Risks); nothing is committed yet.
- **Phase 2 (2026-12-14): done.** `.venv/bin/pytest -q` → 43 passed. `dgb/` and `tests/` are gone. Notes:
  `test_features.py` imported helpers via `from tests.test_data import ...`; changed to
  `benchmarking.tests.test_data` (import path only). `pytest.ini` is now
  `testpaths = misc/tests benchmarking/tests`. Nothing is committed yet.
- **Phase 3 (2026-12-14): done.** `.venv/bin/pytest -q` → 43 passed. `scripts/` is gone. Manual check:
  `benchmarking/scripts/evaluate.py --task m-eurosat` reproduces 93.9 linear / 88.8 kNN. Deviation: the run used
  `--out <scratch dir>` so `results/summary.csv` did not gain duplicate rows; the default was checked instead by
  loading the scripts and confirming `ROOT` is the repo root (`evaluate.py` and `extract_features.py`), so the
  defaults are still `results/` and `features/` at the root. README has a Layout section and the new command
  paths; `dinov3-geobench-inference.md` has the "Paths moved" note and Phase 6 uses the new paths (Phase 7 names
  no files). Nothing is committed yet.
- **Rename (2026-12-14, user request): `common/` → `misc/`.** Imports are now `misc.*`; `pytest.ini` is
  `testpaths = misc/tests benchmarking/tests`. This plan, README and the inference plan note were updated to the
  new name throughout (including the Phase 1–3 text above). `.venv/bin/pytest -q` → 43 passed;
  `misc/scripts/convert_hf_weights.py --help` exits 0. Nothing is committed yet.
- **`finetuning/` created outside Phase 4 (2026-12-14, user request).** Added
  `finetuning/scripts/download_mmearth.py` (MMEarth100k, resumable, standard library only) and
  `finetuning/tests/test_download_mmearth.py` (8 offline tests, 1 opt-in real-server test), with
  `finetuning/__init__.py` and `finetuning/tests/__init__.py`. `pytest.ini` now lists all three test folders;
  `.gitignore` gained `data/`; README has a "Finetuning data" section. Phase 4's own items (scaffold test,
  `finetuning/README.md`, `.gitkeep`) are still open. `.venv/bin/pytest -q` → 51 passed, 1 skipped.
