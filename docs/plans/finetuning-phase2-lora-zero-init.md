# Plan: Finetuning Phase 2 in detail: LoRA and zero-init extra bands
- **Date:** 2026-12-14
- **Parent plan:** `docs/plans/finetuning-lora-zero-init-mmearth.md` (this file expands its "Phase 2"; the parent's
  decisions still hold: rank 16, alpha 16, `attn.qkv` + `attn.proj` of all blocks, MLPs off, 9 extra bands)
- **Research:** the parent plan's "Background", plus the code read on 2026-12-14 (listed under "What the code
  looks like")
- **Status:** Done (steps 2a–2e approved and done 2026-12-14)
- **Draft code for review:** `docs/plans/finetuning-phase2-code-draft.md` (full files, run in the scratchpad on
  2026-12-14; not approved, not in the project yet)

> **Review rule (user, 2026-12-14):** every line of the LoRA and zero-init code, tests included, is shown in chat
> and approved before it is written. Approving this plan does **not** approve any code. The code sketches below
> are drafts to make the plan concrete; each one is shown again for line-by-line approval in its step.

## Goal
- `build_model(backbone, n_extra=9, rank=16, alpha=16)` turns a loaded, frozen DINOv3 backbone into a model that
  takes a (B, 3 + 9, H, W) tensor ordered [R, G, B, extra bands], as `MMEarthS2` returns it.
- At step 0 its `forward_features` output equals the plain backbone's output on the RGB channels, exactly,
  whatever the extra-band values are.
- The only trainable tensors are the LoRA A/B matrices and the extra-band kernel. Every original DINOv3 tensor
  stays frozen and unchanged by training.
- The trainable tensors can be saved to a small file and loaded onto a freshly built model.

## Out of scope
- The loss, band dropout, patch masking and EMA teacher (parent Phase 3), and the training script (Phase 4).
- Merging LoRA into the base weights for faster inference.
- LoRA dropout, per-layer ranks, DoRA or other LoRA variants.
- Any change to `misc/backbone.py`, `conftest.py`, `benchmarking/`, `third_party/` or `finetuning/data.py`.

## What the code looks like (facts the design depends on)
- `model.patch_embed` is `PatchEmbed` with `proj = Conv2d(3, D, 16, 16)` (with bias), `norm = Identity`, and
  `flatten_embedding=False`: it returns **(B, H, W, D)**, not (B, N, D)
  (`third_party/dinov3/dinov3/layers/patch_embed.py:70-78`). The ViT calls it at `vision_transformer.py:191`.
- `SelfAttention.compute_attention` reads **`self.qkv.in_features`** (`layers/attention.py:108`). A wrapper that
  replaces `qkv` must expose `in_features`, or attention crashes.
- `qkv` is `LinearKMaskedBias`: its forward multiplies the bias by a `bias_mask` buffer
  (`layers/attention.py:31-41`). The wrapper must call the module, not `F.linear(x, weight, bias)`.
- Train mode changes the frozen model's behaviour: RoPE applies coordinate shift/jitter/rescale
  (`layers/rope_position_encoding.py:81-93`), and the SAT ViT-L uses a separate "local crop" CLS norm for the
  second list entry (`models/vision_transformer.py:239`). So the adapted model **stays in `eval()` during
  training**; gradients still flow, and the adapters have no dropout, so nothing depends on the mode.
- `load_backbone` loads with the original key names, so adapters are attached after loading. After wrapping, the
  original tensors live under new names (`patch_embed.rgb.proj.weight`, `blocks.0.attn.qkv.base.weight`).
- The `tiny_backbone` fixture (ViT-S/16: 12 blocks, D = 384, 4 storage tokens, `LinearKMaskedBias` with bias) is
  session-scoped. The builders change the model in place, so tests work on `copy.deepcopy(tiny_backbone)`.
- Test baseline today: `.venv/bin/pytest -q` → 68 passed, 1 skipped.
- Real weights are present: `weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth`.

## Approach
### LoRA (`finetuning/lora.py`)
```python
class LoRALinear(nn.Module):
    """y = base(x) + (alpha / rank) * B(A(x)). B starts at zero, so at init y == base(x)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base                      # the original module, called as is (keeps the k-bias mask)
        self.in_features = base.in_features   # SelfAttention.compute_attention reads qkv.in_features
        self.out_features = base.out_features
        self.scale = alpha / rank
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        self.to(base.weight.device, base.weight.dtype)

    def forward(self, x):
        return self.base(x) + self.scale * self.lora_b(self.lora_a(x))


def add_lora(model, rank=16, alpha=16.0, targets=("qkv", "proj")) -> list[str]:
    """Wrap the named linear layers of every block in place; return the wrapped module names."""
```
- `targets` accepts `qkv`, `proj` (in `blk.attn`) and `fc1`, `fc2` (in `blk.mlp`); an unknown name raises.
  Calling `add_lora` on a model that already has LoRA raises, so nothing gets wrapped twice.
- The base module's parameters are not touched here; freezing is done once in `build_model`.
- Why not `peft`: unchanged from the parent plan (must call `LinearKMaskedBias`, and the saved format stays ours).
- Note for review: with B = 0, **A gets zero gradient on the very first step**; only B (and the extra-band
  kernel) move. That is how LoRA works, not a bug, and one test states it explicitly.

### Zero-init extra bands (`finetuning/model.py`)
```python
class ZeroInitExtraBands(nn.Module):
    """Patch embedding for [R, G, B, extra...]: frozen DINOv3 embedding of RGB + a zero-initialised conv."""

    def __init__(self, rgb: nn.Module, n_extra: int):
        super().__init__()
        self.rgb = rgb                                   # the original PatchEmbed, unchanged
        conv = rgb.proj
        self.extra = nn.Conv2d(n_extra, conv.out_channels, conv.kernel_size, conv.stride, bias=False)
        nn.init.zeros_(self.extra.weight)
        self.extra.to(conv.weight.device, conv.weight.dtype)

    def forward(self, x):                                # x: (B, 3 + n_extra, H, W)
        tokens = self.rgb(x[:, :3])                      # (B, h, w, D), includes the original bias
        return tokens + self.extra(x[:, 3:]).permute(0, 2, 3, 1)   # (B, D, h, w) -> (B, h, w, D)
```
- No bias on the new conv: the bias is already added once by the RGB branch.
- The wrapper asserts that the wrapped patch embed has `flatten_embedding=False` and an `Identity` norm, so a
  different backbone layout fails loudly instead of adding tensors of the wrong shape.
- Input with the wrong channel count raises a clear error (but see open question 1 on RGB-only input).

### Builder and adapter file (`finetuning/model.py`)
```python
def build_model(backbone, n_extra=9, rank=16, alpha=16.0, targets=("qkv", "proj")):
    backbone.requires_grad_(False)                       # everything original is frozen
    backbone.patch_embed = ZeroInitExtraBands(backbone.patch_embed, n_extra)
    add_lora(backbone, rank, alpha, targets)
    # then switch requires_grad on for patch_embed.extra and every lora_a / lora_b; keep eval mode
    return backbone

def trainable_state_dict(model) -> dict[str, Tensor]:      # only tensors with requires_grad, detached, on CPU
def load_trainable_state_dict(model, state) -> None:       # strict: the key sets must match exactly
```
- `load_trainable_state_dict` raises if the file has a key the model lacks, or the model has a trainable tensor
  the file lacks (for example a file saved with a different rank or band count gives a shape error).
- The forward path for training is the backbone's own `model.forward_features(x, masks=None)`; it already takes
  the 12-channel tensor through the new patch embed and supports patch masks for Phase 3.

### Expected trainable parameter counts
| Model | LoRA (rank 16, qkv + proj) | Extra-band kernel (9 bands) | Total |
|---|---|---|---|
| ViT-S/16 (tests): D = 384, 12 blocks | 12 × 16 × (384 + 1152 + 384 + 384) = 442,368 | 9 × 384 × 256 = 884,736 | 1,327,104 |
| ViT-L/16 (real): D = 1024, 24 blocks | 24 × 16 × (1024 + 3072 + 1024 + 1024) = 2,359,296 | 9 × 1024 × 256 = 2,359,296 | 4,718,592 |

## Files to change
| File | Change | Why |
|---|---|---|
| `finetuning/lora.py` | New: `LoRALinear`, `add_lora` | Steps 2a, 2b |
| `finetuning/tests/test_lora.py` | New | Steps 2a, 2b |
| `finetuning/model.py` | New: `ZeroInitExtraBands`, `build_model`, `trainable_state_dict`, `load_trainable_state_dict` | Steps 2c, 2d |
| `finetuning/tests/test_model.py` | New, including one real-weights test skipped unless weights and data are present | Steps 2c, 2d, 2e |
| `docs/plans/finetuning-lora-zero-init-mmearth.md` | Pointer to this file; progress log entries | Bookkeeping |

Difference from the parent plan's file table: no separate `forward_features` function in `model.py` (the
backbone's own method is enough). Everything else matches.

## Phases
Each step follows the same loop: show the tests in chat → your approval → write them and see them fail → show the
code in chat → your approval → write exactly that → run the full suite → short change report → stop.

### Step 2a: `LoRALinear`
- [x] Tests first (`test_lora.py`):
  - around a plain `nn.Linear`: output equals the base output at init (`torch.equal`);
  - around a `LinearKMaskedBias` taken from the tiny backbone: same, which proves the k-bias mask is kept;
  - `in_features` / `out_features` match the base; `lora_a` is (rank, in), `lora_b` is (out, rank) and all zero;
  - after setting B to non-zero values the output equals `base(x) + (alpha / rank) * B(A(x))` computed by hand;
  - at init the gradient of B is non-zero and the gradient of A is exactly zero.
- [x] Changes: `finetuning/lora.py` with `LoRALinear` only (about 20 lines).
- [x] Verify: `.venv/bin/pytest -q` (68 passed, 1 skipped + new).

### Step 2b: `add_lora`
- [x] Tests first (`test_lora.py`, on a deep copy of the tiny backbone):
  - every block's `attn.qkv` and `attn.proj` is a `LoRALinear`; `mlp.fc1` / `fc2` are untouched by default and
    wrapped when listed in `targets`; the returned names list has 2 × 12 entries;
  - `forward_features` on an RGB image equals the unwrapped backbone's (`x_norm_clstoken`,
    `x_norm_patchtokens`, `torch.equal`), which also shows attention still runs with the wrapped `qkv`;
  - the number of LoRA parameters is 442,368 for rank 16;
  - an unknown target name raises; calling `add_lora` twice raises.
- [x] Changes: `add_lora` in `finetuning/lora.py` (about 20 lines).
- [x] Verify: full suite.

### Step 2c: `ZeroInitExtraBands`
- [x] Tests first (`test_model.py`, wrapping the tiny backbone's patch embed):
  - output shape is (B, h, w, D) and equals the original patch embed on `x[:, :3]` for random extra-band values,
    including very large ones (`torch.equal`);
  - the new conv has no bias, weight shape `(D, 9, 16, 16)`, all zeros;
  - after setting the kernel to non-zero values, the output equals RGB tokens + the conv of the extra bands
    computed by hand, and changing one extra band changes the output (so the channel slice is right);
  - a backward pass gives the extra kernel a non-zero gradient and the RGB kernel no gradient;
  - wrong channel count raises.
- [x] Changes: `finetuning/model.py` with `ZeroInitExtraBands` only (about 25 lines).
- [x] Verify: full suite.

### Step 2d: `build_model` and the adapter file
- [x] Tests first (`test_model.py`, deep copy of the tiny backbone, input (2, 12, 64, 64)):
  - **step-0 equality:** `x_norm_clstoken` and `x_norm_patchtokens` equal the plain backbone on the RGB channels
    for arbitrary extra-band values (`torch.equal`);
  - the set of `requires_grad` parameter names is exactly the LoRA A/B weights plus `patch_embed.extra.weight`;
    the count is 1,327,104; the model is in eval mode;
  - after one SGD step on a simple loss: the output differs from step 0, changing the extra bands now changes
    the output, and every original backbone tensor (parameters and buffers, matched by their new names) is
    equal to a copy saved before the step;
  - `trainable_state_dict` contains only the adapter keys; saved with `torch.save` to `tmp_path` and loaded onto
    a freshly built model, the two models give equal outputs;
  - `load_trainable_state_dict` raises on a missing key, an extra key, and a different rank.
- [x] Changes: the three functions in `finetuning/model.py` (about 35 lines).
- [x] Verify: full suite.

### Step 2e: check on the real model
- [x] Test (in `test_model.py`, skipped unless the ViT-L weights and the MMEarth h5 are present): build the real
  SAT-493M model, take 4 tiles from `MMEarthS2(split="holdout")`, and check step-0 equality with the plain
  backbone on RGB, the trainable count (4,718,592), and that no output is NaN. Runs on CPU.
- [x] Changes: none expected. If equality fails on the real model, stop and report.
- [x] Verify: `.venv/bin/pytest -q -s finetuning/tests/test_model.py -k real`, then the full suite. Record the
  results in the parent plan's progress log.

## Risks
- **Step-0 equality broken** (bias added twice, wrong permute, LoRA not a no-op). Tested at three levels: layer
  (2a, 2c), tiny model (2b, 2d), real model (2e).
- **Exact equality may not hold on MPS or under autocast**, where the same sum can be computed in a different
  order. Tests run on CPU in float32 with `torch.equal`. If Phase 5 on MPS shows tiny differences, that is a
  numerical matter to report, not a logic error.
- **A frozen weight changes during training** (optimiser given the wrong parameters, weight decay on frozen
  tensors). The 2d test compares every original tensor before and after a step.
- **Train mode silently changes the frozen model** (RoPE augmentation, local-crop CLS norm). `build_model` keeps
  eval mode and a test asserts it; the training script (Phase 4) must not call `model.train()`.
- **Shared test fixture gets modified**, breaking unrelated tests later in the session. Tests deep-copy the
  fixture; the full suite after every step would show it.
- **Upstream layout assumptions** (`blk.attn.qkv`, patch embed returning (B, H, W, D)). Asserted in the code, so
  a different backbone fails with a clear message.
- **NaN / inf in extra bands** would make the zero-kernel output NaN (0 × inf). `MMEarthS2` output was checked to
  be finite in Phase 1; not handled in the model.

## Open questions
1. **RGB-only input.** Should the adapted model also accept a plain 3-channel tensor (skipping the extra conv)?
   Phase 3's RGB anchor needs RGB-only features; the alternative is to pass zeros for the 9 extra bands, which
   gives the same result. Proposed: **no**, require 3 + 9 channels always, so there is one code path.
2. **LoRA A initialisation.** Kaiming-uniform (the original LoRA code and `peft` default), as sketched. OK?
3. **LoRA dropout.** Proposed: none (simpler, and it keeps the model independent of train/eval mode). OK?
4. **Step size for review.** Five steps (2a–2e), each with a tests review and a code review, so about nine
   approvals. Prefer fewer, larger pieces (for example LoRA file, then model file)?
5. **Real-model check as a skipped-unless-present test** (like the MMEarth real-data test), instead of a one-off
   script. OK?

## Progress log
(Filled in during implementation: step, date, result, notes.)
- **Steps 2a + 2b (2026-12-14): done.** The user approved `finetuning/lora.py` and its tests as drafted in
  `docs/plans/finetuning-phase2-code-draft.md`; both files were written unchanged from the draft (47 and 92
  lines). Test-first: `test_lora.py` failed at import before `lora.py` existed. `.venv/bin/pytest -q` → 75
  passed, 1 skipped (baseline 68 passed, 1 skipped; 7 new tests). Deviation from the step loop: 2a and 2b were
  reviewed and written together, at the user's choice. Next: step 2c/2d (`finetuning/model.py` and
  `test_model.py`), which still need line-by-line approval.
- **Steps 2c + 2d + 2e (2026-12-14): done.** The user approved `finetuning/model.py` and its tests as drafted
  in `docs/plans/finetuning-phase2-code-draft.md`; both files were written unchanged from the draft (66 and 195
  lines). Test-first: `test_model.py` failed at import before `model.py` existed. `.venv/bin/pytest -q` → 85
  passed, 1 skipped (was 75 passed, 1 skipped; 10 new tests). The real-model test (2e) ran, not skipped: on 4
  MMEarth hold-out tiles the adapted ViT-L SAT-493M equals the plain backbone on RGB exactly (CPU), with
  4,718,592 trainable parameters. Deviation from the step loop: 2c, 2d and 2e were reviewed and written
  together, at the user's choice. Phase 2 is complete; not committed. Next: parent plan Phase 3 (objective) and
  Phase 4 (training script); a draft `train.py` is in the code-draft file, unapproved.
