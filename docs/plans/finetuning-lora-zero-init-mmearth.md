# Plan: Finetune DINOv3 on MMEarth with LoRA and zero-init extra bands
- **Date:** 2026-12-14
- **Research:** `docs/research/Adapting DINOv3 to Multispectral and Hyperspectral ...pdf` (Approach 3, "Zero-init
  extra bands", p.2; LoRA and objectives, p.6 and p.9), `docs/research/pretraining-data-strategy.md`, and the
  findings listed under "Background" below (read from the code and the MMEarth loader on 2026-12-14).
- **Status:** In progress (approved 2026-12-14, open questions resolved; see "Decisions")

## Goal
- A model built from the unchanged DINOv3 ViT-L/16 SAT-493M weights that accepts Sentinel-2 images with RGB plus
  extra bands. At step 0 its output for any input is identical to plain DINOv3 on the RGB channels.
- Only two things train: LoRA layers inside the transformer blocks, and a zero-initialised patch-embedding kernel
  for the non-RGB bands. Every original DINOv3 weight stays frozen and bit-identical.
- A dataset class that reads MMEarth (`data/mmearth/data_100k_v001/`) and returns RGB prepared the way DINOv3
  expects, plus the other bands.
- One command trains on MMEarth and saves only the small adapter weights to `weights/finetuned/`.

## Out of scope
- The wavelength hypernetwork (PDF Option (a)/(b)), the metadata gain/offset module and the GSD-aware embedding.
- Sentinel-1, ASTER, ERA5 and the other MMEarth modalities (see open question 2).
- Cross-sensor views (fMoW pairs) and L1C/L2A positive pairs.
- Evaluating the finetuned model on GEO-Bench. The benchmark code is RGB-only today; a multi-band evaluation
  path needs its own plan.
- A full-length training run. This plan ends with a short smoke run.
- Any change inside `third_party/dinov3`, and any change to `benchmarking/`.

## Background (what the code and data look like today)
- **Backbone.** `misc/backbone.py::load_backbone` returns the model frozen and in eval mode; weights load with
  `strict=True`, so adapters must be attached after loading. `extract()` runs under `torch.inference_mode()`,
  so training needs its own forward path.
- **Patch embedding.** `model.patch_embed.proj` is `Conv2d(3, 1024, kernel 16, stride 16)` with bias; output is
  (B, H, W, D). There is no position embedding on the tokens (RoPE is applied inside the blocks).
- **Attention.** Each block has `blk.attn.qkv` and `blk.attn.proj`. `qkv` is a `LinearKMaskedBias` (the k bias
  is masked by a buffer), so a LoRA wrapper must call the original module and add its update on top; it must
  not redo the linear maths itself. The MLP layers are `blk.mlp.fc1` / `fc2`.
- **DINOv3 SSL code** (DINO/iBOT/KoLeo losses, heads, multi-crop) is in `third_party/dinov3/dinov3/{loss,train,data}`.
  It has no LoRA and no multi-channel support.
- **MMEarth format** (from the authors' loader `MMEarth-train/mmearth_dataset.py` and `MODALITIES.py`):
  - `sentinel2` is stored as (N, 13, H, W) in the order B1, B2, B3, B4, B5, B6, B7, B8A, B8, B9, B10, B11, B12.
    RGB is B4, B3, B2 (indices 3, 2, 1). L2A samples have no B10. `tile_info[name]["S2_type"]` says `l1c`/`l2a`.
  - `band_stats.json` has `sentinel2_l1c` and `sentinel2_l2a`, each with `mean` and `std` lists. No-data is 0.
  - `splits.json` has `train` and `val` lists of row indices. Sample names are in `metadata[:, 0]`.
  - Not confirmed from the sources: the raw value scale, the dtypes, and the exact shapes. Phase 1 checks them
    on the real file.
- **Dependencies.** `h5py` 3.16 is already installed (via geobench) but not listed in `requirements.txt`.
  `peft` is not installed.

## Approach
**Input.** One tensor (B, 3 + E, H, W) with channels ordered [R, G, B, extra bands]. With Sentinel-2 the proposed
extra bands are B1, B5, B6, B7, B8A, B8, B9, B11, B12 (E = 9). Only L2A samples are used.

**Zero-init extra bands (PDF Approach 3).** The patch embedding becomes

```
tokens = conv_RGB(x[:, :3])   (DINOv3's kernel and bias, frozen)
       + conv_extra(x[:, 3:]) (new Conv2d(E, 1024, 16, 16), no bias, weights initialised to 0, trainable)
```

A wrapper module replaces `model.patch_embed` and keeps the original inside it. At step 0 the second term is
exactly zero, so the tokens, and therefore every output, equal plain DINOv3 on RGB.

**LoRA.** A small `LoRALinear` wrapper: `y = original(x) + (alpha / r) * B(A(x))`, with A random and B zero, so it
is also an exact no-op at step 0. Proposed defaults from the PDF: rank 16 on `attn.qkv` and `attn.proj` of all
24 blocks (about 2.4M parameters), alpha 16, MLPs optional behind a flag. Written in this repo (about 40 lines)
instead of adding `peft`, because it has to wrap `LinearKMaskedBias` by calling it, and it keeps the saved
adapter file format under our control.

**Preprocessing.**
- RGB: must look like what DINOv3 SAT-493M was trained on. Proposed: the same recipe as the benchmark
  (`benchmarking/data.py`): per-band 2–98 percentile stretch to [0, 1], then SAT mean/std. This keeps the
  finetuning input consistent with the GEO-Bench evaluation input. The percentiles are computed once from a
  sample of the train split and cached.
- Extra bands: z-score with the `band_stats.json` mean/std of `sentinel2_l2a`.
- No-data pixels (0) are set to 0 after normalisation, so they contribute nothing to the extra-band tokens.
- Images are 128×128 in MMEarth and are used at that size (8×8 patches), with no resize.

**Training objective.** If the teacher were plain frozen RGB
DINOv3 and the student saw all bands, the best solution would be to ignore the new bands, so the objective must
give the extra bands something to explain. The proposal, following the PDF (p.6, objectives 1 and 3):
- **Self-distillation with band dropout.** An EMA teacher (EMA over the trainable parts only) sees all bands. The
  student sees a random subset of the bands (dropped channels zeroed) and has some patches masked. The student is
  trained to match the teacher's CLS and patch features.
- **RGB anchor.** With RGB-only input, the student's features stay close to frozen DINOv3's.
- **First version uses a feature-matching loss** (cosine distance on normalised CLS and patch tokens), not the
  DINO/iBOT prototype losses. Reason: the prototype losses need projection heads, and the released SAT-493M
  checkpoint is backbone-only as far as I know (to verify in Phase 3), so the heads would start from random
  weights. The alternative is to reuse `third_party/dinov3`'s `DINOLoss` / `iBOTPatchLoss` with new heads; that is
  closer to the PDF's wording but a much larger Phase 3.

## Files to change
| File | Change | Why |
|---|---|---|
| `finetuning/data.py` | New: `MMEarthS2` dataset (h5 + JSON), band selection, normalisation | Phase 1 |
| `finetuning/tests/test_data.py` | New: tests on a tiny synthetic h5 written to `tmp_path`; one real-data test skipped unless the download is present | Phase 1 |
| `finetuning/lora.py` | New: `LoRALinear`, `add_lora(model, rank, alpha, targets)` | Phase 2 |
| `finetuning/model.py` | New: `ZeroInitExtraBands` patch embed, `build_model(...)`, `forward_features`, `trainable_state_dict` / `load_trainable_state_dict` | Phase 2 |
| `finetuning/tests/test_lora.py`, `finetuning/tests/test_model.py` | New | Phase 2 |
| `finetuning/objective.py` | New: band dropout, patch masking, EMA update, losses | Phase 3 |
| `finetuning/tests/test_objective.py` | New | Phase 3 |
| `finetuning/scripts/train.py` | New: training CLI | Phase 4 |
| `finetuning/tests/test_train.py` | New: end-to-end on synthetic data with the tiny random ViT-S | Phase 4 |
| `requirements.txt` | Add `h5py` | It is imported directly now |
| `README.md` | "Finetuning" section: commands, what trains, where outputs go | Phases 4–5 |
| `conftest.py` | No change; the `tiny_backbone` fixture is reused | |

`misc/backbone.py` is used as is. Nothing under `benchmarking/` or `third_party/` changes.

## Phases
### Phase 1: MMEarth dataset
- [x] Tests first (`finetuning/tests/test_data.py`, synthetic h5 with 13-band `sentinel2`, `metadata`, and the
  three JSON files):
  - a sample is a float32 tensor (3 + 9, H, W) with channels [B4, B3, B2, B1, B5, B6, B7, B8A, B8, B9, B11, B12];
    checked with per-band constant values so a wrong band order fails;
  - L1C samples are filtered out (via `tile_info`), and the extra bands use the `sentinel2_l2a` stats;
  - RGB goes through percentile stretch then SAT mean/std (matches `benchmarking.data` on the same values);
  - no-data pixels (0) come out as 0 in the extra bands;
  - `split="train"` / `"val"` select the rows listed in `splits.json`; the dataset works with a `DataLoader`
    with workers (the h5 file is opened lazily per worker);
  - real-data test, skipped unless `data/mmearth/data_100k_v001/data_100k_v001.h5` is complete: prints and checks
    shape, dtype and value range, and saves an RGB preview to eyeball.
- [x] Changes: `finetuning/data.py`; add `h5py` to `requirements.txt`.
- [ ] Verify: `.venv/bin/pytest -q` (51 existing + new). Once the download has finished, run the real-data test
  and record the raw scale, dtype and shape in this plan.

### Phase 2: LoRA and zero-init extra bands
> **Review rule (user, 2026-12-14):** every line of the LoRA and zero-init code is shown to the user and
> approved before it is written. Nothing in this phase's files is created or changed without explicit permission.
- [ ] Tests first (tiny random ViT-S from the existing fixture; no weights needed):
  - **step-0 equality:** for random RGB and arbitrary extra-band values, `x_norm_clstoken` and
    `x_norm_patchtokens` of the adapted model equal those of the plain backbone on RGB, to float equality;
  - the only parameters with `requires_grad` are the LoRA A/B matrices and the extra-band kernel; the count
    matches the formula for the chosen rank;
  - after one optimiser step the output changes, the extra bands now affect it, and every original backbone
    tensor is unchanged (compared against a saved copy);
  - `LoRALinear` around a `LinearKMaskedBias` gives the same output as the wrapped module at init;
  - `trainable_state_dict` holds only adapter tensors and round-trips through save/load onto a fresh model;
  - gradients reach the extra-band kernel (the model is not under `inference_mode`).
- [ ] Changes: `finetuning/lora.py`, `finetuning/model.py`.
- [ ] Verify: full suite. Manual: build the real ViT-L SAT-493M model on one MMEarth batch and confirm step-0
  equality and the trainable parameter count (expected about 2.4M LoRA + 9 × 1024 × 256 ≈ 2.4M kernel).

### Phase 3: Objective
- [ ] Tests first: band dropout always keeps RGB or not as configured and zeroes whole channels; masking ratio;
  EMA update touches only adapter tensors; the loss is 0 when student equals teacher and positive otherwise; the
  RGB anchor is 0 at step 0; a few optimisation steps on a fixed synthetic batch lower the loss.
- [ ] Changes: `finetuning/objective.py`. Check whether the SAT-493M checkpoint ships DINO/iBOT heads; if it
  does, stop and report before choosing the loss.
- [ ] Verify: full suite.

### Phase 4: Training script
- [ ] Tests first: `train.py --help`; `main([...])` on synthetic data with ViT-S for 3 steps on CPU writes a
  checkpoint containing only adapter tensors, a config JSON and a loss log, and resumes from it.
- [ ] Changes: `finetuning/scripts/train.py` (`--data --weights --rank --alpha --lr --batch-size --steps --size
  --device --out`, AdamW, cosine schedule with warmup, checkpoints to `weights/finetuned/<run>/`). README section.
- [ ] Verify: full suite.

### Phase 5: Smoke run on real data
- [ ] Run a few hundred steps on MMEarth100k with the real ViT-L weights (on this Mac, MPS). Record
  the loss curve, throughput, memory use, and the step-0 check on real data in the progress log.
- [ ] No full training run; that is a separate decision once the numbers are in.

## Risks
- **Step-0 equality silently broken** (bias added twice, wrong channel order, LoRA not a no-op). Covered by the
  Phase 2 equality test and repeated on the real model.
- **RGB out of distribution.** If MMEarth RGB is scaled differently from what DINOv3 expects, the frozen
  backbone sees poor inputs and finetuning starts from a worse point. Covered by the Phase 1 preview and by
  using the benchmark's recipe.
- **Band order mistakes** (B8A is stored before B8; RGB is B4, B3, B2). Covered by the constant-per-band test.
- **The model learns to ignore the extra bands.** Depends on the objective; band dropout exists for this.
  Checked in Phase 5 by measuring how much the features change when extra bands are zeroed.
- **Collapse** with a feature-matching loss and an EMA teacher. Mitigated by the frozen backbone and the RGB
  anchor; watched in Phase 5 through feature variance.
- **Unknown raw scale / dtype** of MMEarth. Phase 1 reads the real file before anything depends on it.
- **Compute.** ViT-L training on MPS is slow even at 128 px; the smoke run measures throughput, and a GPU pod
  may be needed for anything longer.
- **Training at 128 px, evaluating at 224 px** (GEO-Bench protocol). The backbone uses RoPE, so it accepts both,
  but the adapters only see 8×8 token grids during training; noted, not solved here.
- **The download is still running** (about 11 hours). Phases 1–4 are tested on synthetic data and do not wait
  for it; the real-data checks do.

## Open questions
1. **Training objective.** You gave the model and the data, not the loss. Options:
   (A, proposed) EMA self-distillation with band dropout and masking, feature-matching loss, plus an RGB anchor
   to frozen DINOv3; (B) the same but with DINOv3's own DINO/iBOT losses and new projection heads, closer to the
   PDF and much more code; (C) something else you have in mind (supervised MMEarth targets, MAE, ...).
2. **Which "rest of the channels".** Proposed: the 9 non-RGB Sentinel-2 bands shared by L1C and L2A (B10
   dropped). Or do you also want Sentinel-1 (8 bands) and others in the zero-init branch now?
3. **RGB preprocessing.** Proposed: the benchmark's 2–98 percentile stretch then SAT mean/std. Alternative: a
   fixed reflectance scale (for example DN / 10000 × gain, clipped).
4. **Where training runs.** This Mac (MPS) for tests and the smoke run, or a RunPod GPU pod for the smoke run?
5. **Input size.** Resize 128 → 224 (as the PDF and the benchmark use), or train at 128 (8×8 patches, about 3×
   faster)?
6. **LoRA defaults.** Rank 32, alpha 32, on `attn.qkv` and `attn.proj` of all 24 blocks, MLPs off. OK?
7. **L1C and L2A.** Use both, each with its own statistics (proposed), or L2A only?

### Decisions (approved 2026-12-14)
1. **Objective: A, with the RGB anchor.** EMA teacher sees all bands; the student sees a random subset of bands
   with some patches masked and matches the teacher's features (feature-matching loss); plus the RGB anchor term
   that keeps RGB-only features close to frozen DINOv3.
2. **Extra channels:** the 9 non-RGB Sentinel-2 bands, **L2A samples only**.
3. **RGB preprocessing:** per-band 2–98 percentile stretch (computed once on the train split), then SAT mean/std.
4. **Where it runs:** this Mac (MPS) for now, including the smoke run.
5. **Input size:** 128 px, no resize.
6. **LoRA:** rank 16, alpha 16, on `attn.qkv` and `attn.proj` of all 24 blocks, MLPs off. Rank stays a
   command-line option.
7. **L1C / L2A:** L2A only (from decision 2).

## Progress log
- **Phase 1 (2026-12-14): code done, real-data check pending the download.** `.venv/bin/pytest -q` → 60 passed,
  2 skipped (baseline 51 passed, 1 skipped). New: `finetuning/data.py` (`MMEarthS2`, `select_rows`,
  `load_or_compute_rgb_stats`), `finetuning/tests/test_data.py` (9 tests + 1 real-data test, skipped until
  `data_100k_v001.h5` is complete); `h5py` added to `requirements.txt`. Notes and findings from the real JSON
  files (already downloaded):
  - **L2A only leaves 28,891 of 100,401 samples** (71,510 are L1C). The user chose L2A only; flagged to them.
  - **`splits.json` has `train` = 99,947 rows and empty `val` and `test`.** There is no validation split to use.
  - `band_stats` has 13 entries per product type (including a B10 slot for L2A) plus `min` / `max`.
  - Deviation: `finetuning/data.py` imports the stretch and SAT constants from `benchmarking.data`, so the two
    cannot drift apart. The restructure plan wanted the pipelines independent; moving those helpers to `misc/`
    would touch `benchmarking/`, which this plan excludes.
  - No-data pixels are also left out when computing the RGB percentile limits.
  - `s2_type` is a constructor argument (default `"l2a"`), so `"l1c"` can be selected without code changes.
  - Still unverified until the h5 file is complete: raw dtype, shape and value range.
