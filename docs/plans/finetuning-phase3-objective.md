# Plan: Finetuning Phase 3 in detail: the training objective
- **Date:** 2026-12-15 (revised the same day after the user's second set of decisions)
- **Parent plan:** `docs/plans/finetuning-lora-zero-init-mmearth.md` (this file expands its "Phase 3")
- **Research:** `docs/research/finetuning-objective-hyperparameters.md`
- **Status:** Done (approved and implemented 2026-12-15)
- **Draft code for review:** `docs/plans/finetuning-phase3-code-draft.md` (run in the scratchpad; not in the project yet)

> **Review rule (user, 2026-12-15):** the same as Phase 2. Every line of `finetuning/objective.py` and its tests
> is shown and approved before it is written. Approving this plan does not approve any code. As in Phase 2,
> the drafts are first run outside the project so that what is reviewed has been executed.

## Goal
- A function that takes one MMEarth batch and three models (student, teacher, plain DINOv3) and returns the
  training loss with its four parts, ready for the training script (Phase 4) to call `backward()` on.
- The settings are DINOv3's own wherever DINOv3 has the same term.
- With RGB-only input the student stays close to plain DINOv3.

## Decisions (user, 2026-12-15)
1. ~~Band dropout can drop RGB.~~ **Changed: no band dropout in this first version.** The student sees all 12
   bands, like the teacher. Band dropout comes in a later version.
2. The patch loss covers **masked patches only**, as in DINOv3's own iBOT loss.
3. Default settings come from the literature; **teacher momentum and KoLeo are the same as DINOv3**.
4. Line-by-line review applies to this phase.
5. **KoLeo regulariser is included**, as in DINOv3 (weight 0.1, on the student's CLS features).

Unchanged from the parent plan: feature-matching (cosine) loss instead of prototype losses, an EMA teacher over
the adapter tensors only, and an RGB anchor. Checked on 2026-12-15: the SAT-493M checkpoint holds backbone
tensors only (no DINO/iBOT heads), so the prototype losses would need heads trained from scratch.

## Out of scope
- Band dropout (a later version, by decision 1).
- The training loop, optimiser, schedule, checkpoints and logging (Phase 4).
- DINOv3's Gram anchoring.
- A second augmented view / multi-crop (a later stage, by the user's decision; the main gap compared with DINO).
- Changes to `finetuning/lora.py`, `finetuning/model.py`, `finetuning/data.py`, `third_party/`.

## The full loss
For a batch `x` of B images with 12 bands, and a patch mask `M` (block-wise, on half of the images):

```
teacher features    t_cls, t_patch = teacher(x)                    all bands, no mask, no gradient
student features    s_cls, s_patch = student(x, mask M)            all bands, masked patches replaced by the mask token
anchor features     a_cls, a_patch = student(x with extra bands = 0)   no mask
reference features  r_cls, r_patch = DINOv3(x[:, RGB])             frozen, no gradient

d(u, v) = 1 - cosine_similarity(u, v)

L_cls    = mean over images i of            d(s_cls[i], t_cls[i])

L_patch  = mean over images i of            (1 / max(1, |M_i|)) * sum over masked patches p in M_i of
                                            d(s_patch[i, p], t_patch[i, p])
           (an image without a mask contributes 0, as in DINOv3's iBOTPatchLoss)

L_koleo  = mean over images i of            -log( || n(s_cls[i]) - n(s_cls[nearest other image in the batch]) || + eps )
           with n(.) = L2 normalisation     (DINOv3's KoLeoLoss, used as is)

L_anchor = mean over images i of            d(a_cls[i], r_cls[i])
         + mean over images and patches of  d(a_patch[i, p], r_patch[i, p])

L = 1.0 * L_cls + 1.0 * L_patch + 0.1 * L_koleo + 1.0 * L_anchor
```

After each optimiser step (called by Phase 4):
`teacher_adapter = m * teacher_adapter + (1 - m) * student_adapter`, with `m` = 0.994.

How this differs from DINOv3's loss, term by term:
- **L_cls, L_patch:** DINOv3 compares prototype distributions with cross-entropy (needs projection heads);
  here it is cosine distance on the backbone features. The masking, the "masked patches only" rule, the
  per-image averaging and the 1 : 1 weights are DINOv3's.
- **L_koleo:** identical to DINOv3 (same class, same input: the student's CLS backbone output, same weight).
- **L_anchor:** not in DINOv3. It is our addition from the parent plan (decision 1A).
- **DINOv3 compares two different crops of an image in L_cls; we have one view.** See open question 1.

### Settings and where they come from
| Setting | Default | Source |
|---|---|---|
| Share of images that get a patch mask | 0.5 | DINOv3 `ibot.mask_sample_probability`; also iBOT, DINOv2, ExPLoRA |
| Masked share of patches in those images | spread evenly over 0.1–0.5 | DINOv3 `ibot.mask_ratio_min_max`, implemented as in `data/collate.py` |
| Mask shape | block-wise, DINOv3's own `MaskingGenerator` | DINOv3. Checked: it works on an 8×8 grid |
| CLS : patch weight | 1 : 1 | DINOv3 `dino.loss_weight`, `ibot.loss_weight` |
| KoLeo weight | 0.1 | DINOv3 `dino.koleo_loss_weight` |
| Teacher momentum | constant 0.994 | DINOv3 `configs/train/dinov3_vit7b16_pretrain.yaml` `schedules.momentum`. Its later adaptation stages use 0.999 (see open question 2) |
| Anchor weight | 1.0 | No precedent in the papers checked; a guess, to be checked in the smoke run |
| Band dropout | none | User decision 1 |

Optimiser settings found in the research (AdamW, learning rate, weight decay, gradient clipping 3.0) belong to
Phase 4 and are recorded in the research file.

## Files to change
| File | Change | Why |
|---|---|---|
| `finetuning/objective.py` | New: `sample_patch_masks`, `cls_distance`, `masked_patch_distance`, `anchor_distance`, `ema_update`, `compute_loss` (about 100 lines); KoLeo is imported from `third_party/dinov3` | The objective |
| `finetuning/tests/test_objective.py` | New (about 160 lines) | Tests below |
| `docs/plans/finetuning-lora-zero-init-mmearth.md`, this file | Progress log | Bookkeeping |

## Phases
Each step: tests shown → approval → written and seen to fail → code shown → approval → written → full suite →
change report. Baseline: `.venv/bin/pytest -q` → 85 passed, 1 skipped.

### Step 3a: patch masks
- [x] Tests first:
  - `sample_patch_masks(batch=8, grid=(8, 8))` returns a bool (8, 64); exactly half of the rows have a mask;
  - masked rows have between 0.1 × 64 and 0.5 × 64 masked patches; the other rows have none;
  - which rows are masked varies between calls (shuffled);
  - `mask_probability=0` gives no masks at all.
- [x] Changes: `sample_patch_masks`, built on DINOv3's `MaskingGenerator` and mirroring `collate.py:42-60`.
- [x] Verify: full suite.

### Step 3b: distances and KoLeo
- [x] Tests first:
  - `cls_distance` is 0 for equal inputs, 2 for opposite ones, and unchanged when one input is rescaled;
  - `masked_patch_distance` is 0 when student equals teacher; ignores differences at unmasked positions;
    equals a hand-computed value on a small example with two images and different mask counts; an image
    with no mask contributes 0 and does not produce NaN; a batch with no masks gives exactly 0;
  - `anchor_distance` is 0 for equal features and positive otherwise;
  - gradients flow to the student input and not to the teacher input;
  - DINOv3's `KoLeoLoss` can be imported without loading a backbone first, runs on the CPU, is lower for
    spread-out features than for nearly identical ones, and gives a finite value for the tiny model's CLS
    features.
- [x] Changes: `cls_distance`, `masked_patch_distance`, `anchor_distance`, and the KoLeo import.
- [x] Verify: full suite.

### Step 3c: teacher update
- [x] Tests first (two copies of the tiny adapted model):
  - after changing the student's adapters, `ema_update(teacher, student, m)` gives
    `m * old_teacher + (1 - m) * student` for every adapter tensor;
  - every non-adapter tensor of the teacher is untouched; the student is untouched; `m = 1` changes nothing.
- [x] Changes: `ema_update`.
- [x] Verify: full suite.

### Step 3d: the combined loss
- [x] Tests first (tiny model; reference = plain tiny backbone; student and teacher built from copies of it):
  - `compute_loss` returns `loss`, `cls`, `patch`, `koleo`, `anchor`; `loss` equals the weighted sum;
  - **at step 0 the anchor is exactly 0**, and the CLS term is 0 for every image that has no mask;
  - with masking switched off, `cls`, `patch` and `anchor` are all 0 at step 0 (student equals teacher);
  - with masking on, `patch` is positive at step 0;
  - `loss.backward()` gives gradients to the student's adapters only (extra-band kernel included); the
    teacher and reference get none;
  - 20 optimiser steps on one fixed synthetic batch, with the teacher updated each step, lower
    `cls + patch + anchor`.
- [x] Changes: `compute_loss`.
- [x] Verify: full suite. Manual: one real MMEarth batch through the real ViT-L on MPS; record the four loss
  parts at step 0 here.

## Risks
- **The extra bands may hardly be used in this version.** At step 0 the teacher is exactly DINOv3 on RGB, and
  the student sees the same input as the teacher except for masked patches. The only reason to use the extra
  bands is that they help predict the teacher's features at masked patches. That is a weak pull, and the
  parent plan introduced band dropout for exactly this reason. Accepted for the first version (decision 1);
  Phase 5 measures it by comparing features with and without the extra bands.
- **The CLS term is nearly idle.** With one view and no band dropout, half of the images (those without a
  mask) give the student and teacher identical input, so their CLS distance is close to 0. DINOv3 avoids this
  by comparing different crops. See open question 1.
- **Collapse.** KoLeo, the frozen backbone and the anchor all work against it.
- **KoLeo on small batches.** It compares each image with its nearest neighbour in the batch; at batch 16 it
  is noisy, and near-duplicate tiles give large values. DINOv3 uses it at much larger batches.
- **Patch loss is noisy at 8×8.** A masked image has only 6–32 masked patches. Accepted, as it matches DINOv3.
- **Anchor weight is a guess.** Too high and nothing new is learned; too low and RGB features drift.
- **Small dataset.** ExPLoRA reports overfitting risk below about 50k images; we have 26,797 train tiles.
- **Importing from `third_party/dinov3`.** The `dinov3` package is only importable after the backbone has been
  loaded through `torch.hub`. The code imports it in a way that does not depend on that order; a test covers
  it. DINOv3's `KoLeoLoss` contains a CUDA autocast guard; to be confirmed harmless on MPS when drafting.

## Open questions
All resolved by the user on 2026-12-15:
1. **Views:** one view in this version; two views (as in DINO) come in a later stage.
2. **Teacher momentum:** constant 0.994.
3. **Anchor loss:** CLS plus all patch tokens.

## Progress log
(Filled in during implementation: step, date, result, notes.)
- **Steps 3a–3d (2026-12-15): done.** The user approved `finetuning/objective.py` and its tests as drafted in
  `docs/plans/finetuning-phase3-code-draft.md`; both files were written unchanged from the draft (119 and 201
  lines). Test-first: `test_objective.py` failed at import before `objective.py` existed. `.venv/bin/pytest -q`
  → 100 passed, 1 skipped (was 85 passed, 1 skipped; 15 new tests, including the fresh-process import test that
  could not run in the scratchpad). Deviation from the step loop: all four steps were reviewed and written
  together, at the user's choice. Manual check on the real ViT-L (MPS, 16 MMEarth tiles), run on the draft
  before it was copied in: step 0 `cls` 0.100, `patch` 0.326, `koleo` -0.027, `anchor` 0.000, `loss` 0.423;
  about 2.3 s per step. Not committed. Next: parent plan Phase 4 (training script).
