# Plan: Frozen DINOv3 ViT-L/16 SAT-493M (RGB) inference on GEO-Bench
- **Date:** 2026-12-10
- **Research:** none (findings from the chat are summarized under "Background" below)
- **Status:** Approved (2026-12-10, open questions resolved with the defaults below); Phase 5b approved 2026-12-10

> **Paths moved (2026-12-14).** The repo was restructured, see `repo-restructure-finetuning-pipeline.md`:
> `dgb/` → `benchmarking/` (backbone and converter → `misc/`), `scripts/` → `benchmarking/scripts/`
> (`convert_hf_weights.py` → `misc/scripts/`), `tests/` → `benchmarking/tests/` and `misc/tests/`.
> Phases 1–5b below keep the old paths as a record; the open Phases 6–7 use the new ones.

## Goal
From a new project at `~/Documents/dinov3-geobench`, one command produces GEO-Bench scores for a frozen
DINOv3 backbone using RGB bands only:

- `extract_features.py --task m-eurosat --weights <path-or-url>` loads the task with the official
  ServiceNow `geobench` loader, runs the frozen backbone, and caches train/val/test features to disk.
- `evaluate.py --task m-eurosat` scores those cached features with kNN and a linear probe (hyperparameters
  picked on val, reported on test) and writes a results JSON/CSV next to the paper's number.

The first target is m-eurosat (paper: 94.1 top-1 for ViT-L/16 SAT). The same code is then extended to all
12 GEO-Bench v1 tasks in later phases. The DINOv3 repo at `~/Documents/DINOv3` is not modified; it is
imported with `torch.hub.load(..., source="local")`.

## Background (from research in chat)
- **Backbone:** `dinov3_vitl16(weights=<path or URL>)` in `DINOv3/dinov3/hub/backbones.py:316` accepts a local
  path or URL string. `forward_features` returns `x_norm_clstoken` and `x_norm_patchtokens`
  (`dinov3/models/vision_transformer.py:254`). `dinov3_vits16(pretrained=False)` gives a small randomly
  initialized model, which the tests use.
- **SAT normalization:** mean `(0.430, 0.411, 0.296)`, std `(0.213, 0.156, 0.143)` (`DINOv3/README.md` ~line 270).
- **Loader:** `pip install geobench` (Python ≥ 3.12). `geobench.task_iterator(benchmark_name="classification_v1.0")`,
  `task.get_dataset(split=..., band_names=("red","green","blue"))`, `sample.pack_to_3d(band_names)` →
  `(H, W, C)` numpy. Data dir from `$GEO_BENCH_DIR` (default `~/dataset/geobench`). Full download ~57 GB.
- **Known loader bug:** m-eurosat and m-brick-kiln in `classification_v1.0` have wrong Sentinel-2 band names, so
  selecting `red/green/blue` by name returns the wrong channels. The geo-bench README gives the corrected order.
- **Paper targets** (`DINOv3/MODEL_CARD.md` from line 302): ViT-L SAT classification mean 79.6, segmentation mean 74.5.
  The paper's exact GEO-Bench protocol (Appendix D.13) has not been read yet, so numbers may differ.
- **Machine:** Apple M5, 16 GB RAM, MPS available, no CUDA. ViT-L fits; ViT-7B does not.

## Out of scope
- Any change inside `~/Documents/DINOv3`.
- Fine-tuning the backbone; ViT-7B; multispectral (non-RGB) inputs.
- Segmentation and the other 5 classification tasks are outlined (Phases 6–7) but get detailed in a plan
  update after m-eurosat works.
- Downloading the weights (gated; the user requests access and supplies the path).

## Approach
Frozen-feature evaluation with features cached to disk:

1. A small `GeoBenchRGB` torch `Dataset` wraps `task.get_dataset(...)`. It selects R,G,B (with the eurosat /
   brick-kiln band fix), scales raw values to [0,1], resizes to 224×224 (multiple of 16), and applies the SAT
   mean/std.
2. Features (CLS token, plus mean of patch tokens) are extracted once per split on MPS and saved as `.npz`.
3. Classifiers run on CPU over the cached features: kNN (cosine) and a logistic-regression linear probe, with
   `k` / `C` chosen on val.

Why: caching means the expensive backbone pass runs once, and kNN / probe sweeps take seconds. It also keeps
backbone code apart from scoring code, so each can be tested on its own. Alternatives: a Lightning loop via
`get_pytorch_data_module` (heavier, and harder to fit the band fix in); TerraTorch / GEO-Bench-2 (a different
benchmark from the one the paper reports).

**Raw value scaling (open question 1):** the default is a per-band 2nd–98th percentile stretch computed on the
train split and clipped to [0,1]. This is the usual way to feed Sentinel-2 into RGB-pretrained models. It is a
single function, so it can be swapped once the paper's appendix is read.

## Files to change
All files are new, under `~/Documents/dinov3-geobench/`.

| File | Change | Why |
|---|---|---|
| `requirements.txt` | new | torch, torchvision, geobench, scikit-learn, pytest, plus DINOv3's own deps (omegaconf, ftfy, regex, termcolor, torchmetrics) |
| `README.md` | new | setup, data download, run commands |
| `dgb/__init__.py` | new | package |
| `dgb/backbone.py` | new | `load_backbone(name, weights, dinov3_repo)` via `torch.hub` local; `extract(model, x)` → cls, patch-mean |
| `dgb/data.py` | new | RGB band selection (with eurosat/brick-kiln fix), percentile scaling, resize, SAT normalize; `GeoBenchRGB` Dataset |
| `dgb/features.py` | new | loop over a DataLoader, save/load `.npz` per split |
| `dgb/probes.py` | new | kNN and logistic-regression probe with val selection; accuracy metric |
| `scripts/extract_features.py` | new | CLI for step 2 |
| `scripts/evaluate.py` | new | CLI for step 3; writes `results/<task>.json` |
| `scripts/download_task.py` | new | download only the needed task(s) (see open question 2) |
| `tests/conftest.py` | new | fake geobench task/sample objects; tiny random `dinov3_vits16` fixture |
| `tests/test_*.py` | new | one test file per module |
| `docs/plans/dinov3-geobench-inference.md` | this file | plan + progress log |

## Phases

### Phase 1: Project setup + backbone loader
- [ ] Tests first (`tests/test_backbone.py`):
  - `load_backbone("dinov3_vits16", weights=None)` returns a model in eval mode with all params `requires_grad=False`.
  - `extract(model, torch.rand(2,3,32,32))` returns `cls` of shape `(2, 384)` and `patch_mean` of shape `(2, 384)`.
  - Passing `weights="/nonexistent.pth"` raises a clear `FileNotFoundError`, not a deep hub error.
- [ ] Changes: create venv (`python3 -m venv .venv`), `requirements.txt`, `dgb/backbone.py`, `tests/conftest.py`
  (tiny-backbone fixture).
- [ ] Verify: `.venv/bin/pytest -q`; also `python -c "import geobench"` works.

### Phase 2: RGB data wrapper
- [ ] Tests first (`tests/test_data.py`, using fake samples, no download):
  - `select_rgb` returns bands in R,G,B order for a normal Sentinel-2 task, and the corrected channels for m-eurosat.
  - `percentile_stats` + `scale` map a known array to [0,1] with the expected clip points.
  - `GeoBenchRGB[i]` returns a float32 tensor `(3,224,224)` and an int label; a constant image at the SAT mean
    normalizes to ~0.
- [ ] Changes: `dgb/data.py`.
- [ ] Verify: `.venv/bin/pytest -q` (full suite).

### Phase 3: Feature extraction + cache
- [ ] Tests first (`tests/test_features.py`):
  - Extracting with the tiny backbone over a fake 5-sample dataset writes `train.npz` with `cls (5,384)`,
    `patch_mean (5,384)`, `labels (5,)`.
  - A second run loads from cache without calling the model (mocked).
  - Results are the same on CPU between two runs (determinism in eval mode).
- [ ] Changes: `dgb/features.py`, `scripts/extract_features.py` (`--task --weights --device mps --batch-size --out`).
- [ ] Verify: full suite; `scripts/extract_features.py --help`.

### Phase 4: kNN + linear probe
- [ ] Tests first (`tests/test_probes.py`, synthetic features):
  - On linearly separable Gaussian clusters, both kNN and the probe reach 1.0 test accuracy.
  - The hyperparameter is chosen on val: with a crafted val set the selected `k`/`C` differs from the one test
    would pick, and the reported test score uses the val choice.
  - Output dict has `task, method, feature, hparam, val_acc, test_acc`.
- [ ] Changes: `dgb/probes.py` (cosine kNN, k ∈ {5,10,20,50}; `LogisticRegression` on standardized features,
  C ∈ logspace(-4, 2, 7)), `scripts/evaluate.py` writing `results/<task>.json` and appending `results/summary.csv`
  with the paper number alongside.
- [ ] Verify: full suite.

### Phase 5: Real run on m-eurosat (needs data + weights)
- [ ] Tests first: `tests/test_real_eurosat.py`, skipped unless `$GEO_BENCH_DIR` contains m-eurosat. Checks split
  sizes (2000/1000/1000), 10 classes, and a 3×64×64 RGB sample.
- [ ] Changes: `scripts/download_task.py` (download only `classification_v1.0/m-eurosat` from the Hugging Face
  dataset `recursix/geo-bench-1.0` with `allow_patterns`, if the repo layout allows it), `README.md`.
- [ ] Verify: run download → extract (ViT-L SAT, MPS) → evaluate; report kNN and probe accuracy against 94.1.
  A sanity run with the public LVD-1689M web weights, or ViT-S, can check the pipeline before the SAT weights arrive.

### Phase 5b (plan update 2026-12-10, approved): convert Hugging Face SAT weights
**Why:** the SAT-493M ViT-L weights were downloaded from Hugging Face
(`facebook/dinov3-vitl16-pretrain-sat493m` → `weights/dinov3-vitl16-sat493m-hf/model.safetensors`, 1.2 GB,
float32). That file uses `transformers` parameter names, so `load_backbone` can't read it.

**What the comparison found** (safetensors header vs. a fresh DINOv3 SAT ViT-L, 415 vs. 370 tensors, both
303.1M trained parameters):
- Simple renames: `embeddings.patch_embeddings.*` → `patch_embed.proj.*`, `embeddings.cls_token` → `cls_token`,
  `embeddings.register_tokens` → `storage_tokens`, `embeddings.mask_token` (1,1,1024) → `mask_token` (1,1024),
  `layer.N.norm1/2` → `blocks.N.norm1/2`, `layer.N.layer_scale1/2.lambda1` → `blocks.N.ls1/2.gamma`,
  `layer.N.mlp.up_proj/down_proj` → `blocks.N.mlp.fc1/fc2`, `layer.N.attention.o_proj` → `blocks.N.attn.proj`,
  `norm` → `norm`.
- `q_proj`, `k_proj`, `v_proj` (weights) are concatenated into `blocks.N.attn.qkv.weight` (3072×1024). Biases are
  `q_bias`, zeros for k (HF has no k bias; DINOv3 masks it), and `v_bias`.
- Buffers not in HF are taken from a freshly built SAT ViT-L: `qkv.bias_mask` (zero on the k part) and
  `rope_embed.periods` (computed from config; HF config matches: rope_theta 100, rescale 2.0, 4 registers).
- `local_cls_norm` is not in HF. DINOv3 only uses it **during training on local crops**
  (`vision_transformer.py:239`), so it has no effect on frozen inference. It is filled with copies of `norm` so
  that the strict load passes.

**Approach:** convert once, offline, to a DINOv3 `.pth` and load it with the existing `load_backbone`
(no change to `dgb/backbone.py`).
- [ ] Tests first (`tests/test_convert.py`):
  - Round trip on a small random DINOv3 ViT-S. A test helper writes its weights under HF names; converting back
    gives identical tensors, and `forward_features` outputs are equal. This checks the qkv split/concat, the k-bias
    zeros, the mask_token reshape and the buffers.
  - Conversion fails clearly on a missing or unexpected key (no silent partial loads).
  - **Real check** (skipped unless the downloaded weights and `transformers` are present): load the HF model
    with `transformers` and our converted model, then run the same image through both. CLS and patch tokens must
    match within 1e-4. This is the test that proves the conversion is correct.
  - The converted real file loads strictly via `load_backbone("dinov3_vitl16", weights=...)`.
- [ ] Changes:
  - `dgb/convert_hf.py`: `hf_to_dinov3(hf_state_dict, reference_state_dict)`.
  - `scripts/convert_hf_weights.py`: reads the safetensors and writes
    `weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth`. The name ends in the SAT hash so DINOv3 builds the SAT
    variant, and the README notes it is a converted file.
  - `requirements.txt`: add `safetensors`, plus `transformers` for the verification test only.
  - `README.md`: a Hugging Face weights section.
- [ ] Verify: full suite; then rerun extract + evaluate on m-eurosat with the converted weights and compare
  against the paper's 94.1.

### Phase 6 (plan update 2026-12-10, awaiting approval): remaining 5 classification tasks
**Already running with the current code (no changes needed):** m-so2sat, m-pv4ger, m-forestnet, m-brick-kiln
are single-label. They are downloaded, extracted and evaluated with the existing scripts; logs are in
`results/logs/<task>.log`. The brick-kiln "band fix" is not needed, because RGB is unaffected (see Phase 2).

**Needs code: m-bigearthnet (multi-label).** In geobench each label is a 43-long 0/1 `np.ndarray`
(`MultiLabelClassification`). Right now `GeoBenchRGB` raises `TypeError` for it.
- [ ] Tests first:
  - `benchmarking/tests/test_data.py`: **replace** `test_dataset_rejects_non_integer_label` (it pins the old "not supported
    yet" behaviour) with `test_dataset_multilabel_returns_float_vector`. A 0/1 array label comes back as a float
    tensor of shape (43,); other label types still raise `TypeError`.
  - `benchmarking/tests/test_features.py`: multi-label features are cached as `labels` of shape (N, 43).
  - `benchmarking/tests/test_probes.py`: on synthetic multi-label data, the linear probe (BCE) and kNN reach micro-F1 1.0; the
    result carries `"metric": "micro_f1"` (single-label: `"accuracy"`); selection is still on val.
  - `benchmarking/tests/test_probes.py`: `evaluate.py` writes a `metric` column in `summary.csv`.
- [ ] Changes:
  - `benchmarking/data.py`: accept a 0/1 array label → float32 tensor.
  - `benchmarking/probes.py`: if labels are 2-D, train the same linear head with `BCEWithLogitsLoss` (same 2400 iterations,
    batch 32, SGD, cosine, LR grid). Predict with sigmoid > 0.5; the metric is micro-F1. kNN averages the
    neighbours' label vectors (same exp(sim/T) weights) and thresholds at 0.5. Results gain a `metric` field;
    the existing `val_acc`/`test_acc` keys keep holding the task's metric.
  - `benchmarking/scripts/evaluate.py`: add a `metric` column to `summary.csv`; print the metric name.
- [ ] Verify: full suite; then run m-bigearthnet (20k/1k/1k at 120×120, ~10 min extraction) and fill in the
  classification table with a mean over the 6 tasks.

Open points for Phase 6:
- The DINOv3 paper does not name the BigEarthNet metric. GEO-Bench reports **F1** for it; micro-F1 at 0.5 is
  the proposed default.
- geobench's label docstring mentions "balanced binary-cross-entropy". The paper does not say; plain BCE is the
  proposed default.

### Phase 7 (outline, detailed in a plan update): 6 segmentation tasks
- Frozen backbone, linear head on patch tokens (upsampled), trained briefly on cached patch features; mIoU.
  m-cashew converted to 6 classes as in the paper.

## Risks
- **Band order bug** (eurosat / brick-kiln) gives silently wrong colors. Covered by the Phase 2 band-order test
  and a saved RGB preview in Phase 5.
- **Scaling choice** changes scores by several points. Isolated in one function, so it can be changed without
  touching other code.
- **MPS ops** missing or numerically different. `--device cpu` fallback; tests run on CPU.
- **Python 3.13 vs geobench / h5py wheels.** Checked in Phase 1; fall back to Python 3.12 if install fails.
- **Disk space:** the full benchmark is ~57 GB; downloading per task avoids this.
- **Protocol mismatch** with the paper (unread Appendix D.13) means numbers may land near 94.1 but not on it.

## Open questions
1. Raw value scaling: is the per-band 2–98 percentile stretch on train OK as the default, or do you want a fixed
   reflectance scale (for example Sentinel-2 /10000 then ×3.5 clip)?
2. Downloading only m-eurosat needs a Hugging Face download of just that folder (if the repo layout allows it).
   Is that OK, or would you rather run the full `geobench-download` (~57 GB)?
3. Venv: a new `.venv` inside the project with the system Python 3.13 (recommended), or something else (conda,
   uv, Python 3.12)?
4. Should the project be a git repo (`git init` in `~/Documents/dinov3-geobench`) so each phase gets a commit?
5. Should I download the DINOv3 paper PDF (>10 MB, arXiv) to read Appendix D.13 before Phase 4, so the probe
   settings match the paper?

### Decisions (approved 2026-12-10)
1. Scaling: per-band 2–98 percentile stretch computed on the train split.
2. Download: only m-eurosat, from the Hugging Face copy, if one folder can be fetched; otherwise ask again.
3. Environment: new `.venv` in the project with system Python 3.13.
4. Git: `git init` in `~/Documents/dinov3-geobench`; one commit per phase.
5. Paper PDF: download it from arXiv and read Appendix D.13 before Phase 4.

### Plan change (user request, 2026-12-10)
The DINOv3 code is copied into this project at `third_party/dinov3` (tracked files of commit
`6876159a11b4df116f30f667f8c9888617df0751`, via `git archive`; commit recorded in
`third_party/dinov3/UPSTREAM_COMMIT`). `dgb/backbone.py` loads from this copy by default instead of
`~/Documents/DINOv3`, which stays untouched. Extra files: `third_party/dinov3/`, `.gitignore`, `pytest.ini`.

## Progress log
- **Phase 1 (2026-12-10): done.**
  - Env: `.venv` with system Python 3.13.16; torch 2.15.0, torchvision 0.29.2, geobench 1.1.1, h5py 3.16.0,
    numpy 2.5.5, scikit-learn 1.10.0, pytest 9.2.0. `import geobench` works on 3.13.
  - `dgb/backbone.py`: `load_backbone(name, weights, repo, device)` (eval, frozen) and `extract()` →
    `cls`, `patch_mean`.
  - Finding: for ViT-L, upstream picks the SAT architecture variant from the weights file name
    (`-eadcf0ff.pth`), so a renamed file would break loading. `load_backbone` now raises a clear
    `ValueError` for that; keep the downloaded file name as is.
  - Tests: `.venv/bin/pytest -q` → 6 passed, 0 failed.
  - Manual: random-init ViT-L/16 (303M params) on MPS, 8×224² batch → (8, 1024) features in 0.85 s.
- **Phase 2 (2026-12-10): done.**
  - `dgb/data.py`: `sample_to_rgb` (R,G,B by band name → float32 (3,H,W)), `compute_percentile_stats`
    (per-band 2/98 percentiles, random pixel subsample per image, seeded), `scale_to_unit` (clip to [0,1]),
    `GeoBenchRGB` Dataset (scale → bilinear antialiased resize to 224 → SAT mean/std; returns (tensor, int)).
  - Plan change (simpler than planned): geo-bench issues #28/#29 show the m-eurosat / m-brick-kiln
    mislabeling only affects storage indices 5–12; B02/B03/B04 are named correctly. So **no band remap is
    needed for RGB**; a test pins the RGB storage indices instead. Phase 5 still saves an RGB preview to
    confirm on real data. (m-brick-kiln also ships 8-bit true-colour TCI channels at indices 10–12; not used.)
  - Multi-label labels (m-bigearthnet) raise `TypeError` for now; handled in Phase 6.
  - Tests: `tests/test_data.py` uses real geobench `Sample`/`Band` objects (13 Sentinel-2 bands) built in
    memory. `.venv/bin/pytest -q` → 15 passed, 0 failed.
- **Phase 3 (2026-12-10): done.**
  - `dgb/features.py`: `extract_split` (DataLoader → cls / patch_mean float32, labels int64),
    `cached_extract` (loads `.npz` if present; takes a model *factory* so a fully cached run never loads the
    backbone), `load_features`, `load_or_compute_stats` (train-split percentile stats cached as JSON).
  - `scripts/extract_features.py`: `--task --benchmark --benchmark-dir --weights --model --device --batch-size
    --size --out`. Layout: `features/<task>/stats.json` (shared by all models) and
    `features/<task>/<model>-<weights stem | random>/{train,valid,test}.npz`. Train stats are applied to all splits.
    Omitting `--weights` gives a random-init run for checking the pipeline.
  - Tests: `tests/test_features.py` (shapes/dtypes, determinism across batch sizes, cache reuse without
    rebuilding the model, stats JSON cache, `--help`, and an end-to-end `main()` run on a fake task with ViT-S).
    Added `tests/__init__.py` so tests can share helpers. `.venv/bin/pytest -q` → 21 passed, 0 failed.
  - Not yet run on real GEO-Bench data (none downloaded); that is Phase 5.
- **Phase 4 (2026-12-10): done.**
  - Read the paper's App. D.13 (notes in `docs/research/dinov3-geobench-protocol.md`).
  - Plan change: the sklearn logistic regression is replaced by the paper's probe. That is a torch linear head
    trained for 2400 iterations at batch 32 with SGD (momentum 0.9) and cosine LR, with the LR picked on valid
    from a grid over 1e-5…1. Input is CLS + mean patch token, as in DINOv3's linear eval. kNN (cosine,
    exp(sim/0.07)-weighted votes, k ∈ {5,10,20,50}) is kept as an extra training-free number.
  - Plan change for Phase 7: the paper uses a **DPT decoder** for GEO-Bench segmentation (LR grid
    {3e-5, 1e-4, 3e-4, 1e-3}), not a linear head. Phase 7 will be re-planned with that.
  - New files: `dgb/probes.py`, `dgb/paper_results.py` (the 12 ViT-L SAT numbers; segmentation directory
    names to confirm in Phase 5), `scripts/evaluate.py` (writes `results/<task>/<features>.json` with full
    sweeps and appends to `results/summary.csv` with the paper number), `tests/test_probes.py`.
  - Timing: the full 16-LR × 2400-iteration sweep on eurosat-sized ViT-L features (2000×2048) takes 4.8 s on CPU.
  - Tests: `.venv/bin/pytest -q` → 31 passed, 0 failed.
- **Phase 5 (2026-12-10): done, except for the SAT-weights run.**
  - The GEO-Bench Hugging Face repo hosts **one zip per task** (all 12 zips total ~17.6 GB; m-eurosat is 276 MB).
    `scripts/download_task.py` fetches and unpacks single tasks into `$GEO_BENCH_DIR` (default
    `~/dataset/geobench`). m-eurosat was downloaded there (453 MB unpacked).
  - Fixed segmentation keys in `dgb/paper_results.py` to the hosted names: `m-cashew-plant`, `m-chesapeake`.
  - Real data checks (`tests/test_real_eurosat.py`, skipped without data): 2000/1000/1000 split, 10 classes,
    3×64×64 RGB.
  - RGB preview (made with a scratch script, not committed): natural colours, so the band order is confirmed.
    Finding: geobench's m-eurosat `class_names` are misaligned with the labels (labels follow EuroSAT
    alphabetical order). Accuracy is unaffected; documented in README.
  - Pipeline check with a **random-init** ViT-L on MPS. Extraction of 4000 images took ~2 min; evaluation
    took 6 s. Test top-1: kNN 51.6, linear 43.2 (chance 10, paper 94.1).
  - Remaining: rerun extract + evaluate with the SAT-493M weights once access is granted (done in Phase 5b).
  - Tests: `.venv/bin/pytest -q` → 37 passed, 0 failed (including real-data tests).
- **Phase 5b (2026-12-10): done. m-eurosat reproduced.**
  - `dgb/convert_hf.py`: `hf_to_dinov3` (renames; q/k/v → qkv with a zero k bias; mask_token reshape; buffers
    copied from a fresh SAT ViT-L; `local_cls_norm` filled from `norm`; fails on missing or unexpected tensors or
    on shape mismatches), `sat_vitl16_reference`, `convert_file`. `scripts/convert_hf_weights.py` is the CLI.
  - Added `safetensors` (runtime) and `transformers` (test-only cross-check) to `requirements.txt`; installed
    versions are safetensors 0.8.0 and transformers 5.27.0.
  - Converted `weights/dinov3-vitl16-sat493m-hf/model.safetensors` →
    `weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth` (git-ignored).
  - **Check against transformers:** CLS and patch tokens match with max |diff| ≈ 3e-6 (typical |value| 0.15).
  - **m-eurosat with SAT-493M ViT-L/16, test top-1:** linear **93.9** (LR 0.05, val 94.3) vs. paper **94.1**;
    kNN 88.8 (k=5). The best LR is inside the grid; the full sweep is in
    `results/m-eurosat/dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff.json`. Single seed (0).
  - Tests: `tests/test_convert.py` (round trip, identical features, missing/unexpected keys, local_cls_norm, real
    cross-check). `.venv/bin/pytest -q` → 43 passed, 0 failed.
- **Single-label classification runs (2026-12-10): done (no code changes).** SAT-493M ViT-L/16, test top-1, seed 0:
  | Task | Linear (LR) | kNN (k) | Paper |
  |---|---|---|---|
  | m-eurosat | 93.9 (0.05) | 88.8 (5) | 94.1 |
  | m-so2sat | 56.3 (1.0) | 45.2 (50) | 57.4 |
  | m-pv4ger | 96.0 (1.0) | 92.4 (10) | 96.0 |
  | m-forestnet | 57.0 (0.02) | 50.6 (50) | 60.6 |
  | m-brick-kiln | 96.3 (0.2) | 90.0 (10) | 96.5 |
  - so2sat and pv4ger picked LR 1.0, the top of the paper's range [1e-5, 1].
  - forestnet is 3.6 points below the paper; the other tasks are within 1.1 points.
  - m-eurosat rows appear twice in `results/summary.csv` because it was evaluated twice.
  - m-bigearthnet is downloaded (14 GB) and waiting for Phase 6.
