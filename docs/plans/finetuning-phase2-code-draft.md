# Draft code: Finetuning Phase 2 (LoRA + zero-init extra bands) and a training script
- **Date:** 2026-12-14
- **Plan:** `docs/plans/finetuning-phase2-lora-zero-init.md` (parent: `docs/plans/finetuning-lora-zero-init-mmearth.md`)
- **Status:** Draft for line-by-line review. **Nothing here is approved, and none of these files exist in the
  project yet.** Each file is written only after the user approves it.

The drafts were run outside the project (scratchpad) on 2026-12-14:
- The 17 draft tests pass, including the real ViT-L SAT-493M step-0 equality test on 4 MMEarth tiles (CPU).
- `train.py` ran 30 steps with the tiny random ViT-S on CPU (loss 0.42 → 0.11, anchor 0 at step 1) and 20 steps
  with the real ViT-L on MPS at batch 16 (about 1.9 s per step, trainable parameters 4,718,592, anchor 0 at
  step 1). The adapter file for ViT-L is about 38 MB (student + teacher).
- Two mistakes in the first version of `train.py` were found by running it and are fixed below: the reference
  and the student were loaded separately (different random weights in tests), and the teacher's tensors were
  not saved because its `requires_grad` flags had been switched off.

Assumed answers to the plan's open questions (change them and the code changes): 12 channels always required;
LoRA A uses the Kaiming-uniform default; no LoRA dropout.

`train.py` belongs to the parent plan's Phases 3 and 4 (objective and training script). It is included to show
how the Phase 2 pieces are used end to end. It has no tests yet and no resume; those come with Phases 3 and 4.

## How to run (once the files exist)
```bash
# Phase 2 tests
.venv/bin/pytest -q finetuning/tests/test_lora.py finetuning/tests/test_model.py
# full suite
.venv/bin/pytest -q
# short finetuning run on this Mac (about 10 minutes for 300 steps)
.venv/bin/python finetuning/scripts/train.py --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
    --steps 300 --batch-size 16 --device mps --out weights/finetuned/smoke
```

Loading the finetuned model afterwards:
```python
import torch
from misc.backbone import load_backbone
from finetuning.model import build_model, load_trainable_state_dict

model = build_model(load_backbone("dinov3_vitl16", "weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"))
load_trainable_state_dict(model, torch.load("weights/finetuned/smoke/adapter.pt")["teacher"])
features = model.forward_features(x)   # x: (B, 12, H, W) = R, G, B + 9 extra bands, as MMEarthS2 returns
```

## `finetuning/lora.py` (new file)
```python
"""LoRA for a DINOv3 ViT: a trainable low-rank update added to the output of a frozen linear layer."""

from torch import Tensor, nn

ATTN_TARGETS = ("qkv", "proj")  # layers inside blk.attn
MLP_TARGETS = ("fc1", "fc2")  # layers inside blk.mlp


class LoRALinear(nn.Module):
    """y = base(x) + (alpha / rank) * B(A(x)). B starts at zero, so at init y == base(x)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        # DINOv3's SelfAttention.compute_attention reads qkv.in_features.
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.scale = alpha / rank
        # A keeps nn.Linear's default init (Kaiming-uniform), as in the LoRA reference code.
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.lora_b.weight)
        self.lora_a.to(base.weight.device, base.weight.dtype)
        self.lora_b.to(base.weight.device, base.weight.dtype)

    def forward(self, x: Tensor) -> Tensor:
        # base is called as a module (not F.linear on its weight) so qkv keeps its masked k bias.
        return self.base(x) + self.scale * self.lora_b(self.lora_a(x))


def add_lora(model: nn.Module, rank: int = 16, alpha: float = 16.0, targets=ATTN_TARGETS) -> list[str]:
    """Wrap the target linear layers of every transformer block, in place. Returns the wrapped names."""
    unknown = set(targets) - set(ATTN_TARGETS + MLP_TARGETS)
    if unknown:
        raise ValueError(f"Unknown LoRA targets {sorted(unknown)}; choose from {ATTN_TARGETS + MLP_TARGETS}")

    wrapped = []
    for i, blk in enumerate(model.blocks):
        for target in targets:
            parent_name = "attn" if target in ATTN_TARGETS else "mlp"
            parent = getattr(blk, parent_name)
            layer = getattr(parent, target)
            if isinstance(layer, LoRALinear):
                raise ValueError(f"blocks.{i}.{parent_name}.{target} already has LoRA")
            setattr(parent, target, LoRALinear(layer, rank, alpha))
            wrapped.append(f"blocks.{i}.{parent_name}.{target}")
    return wrapped
```

## `finetuning/model.py` (new file)
```python
"""DINOv3 with extra input bands: zero-initialised extra-band patch embedding + LoRA.

At step 0 the adapted model gives exactly the plain backbone's output on the RGB channels.
Only the extra-band kernel and the LoRA matrices train; every original weight stays frozen.
"""

from torch import Tensor, nn

from finetuning.lora import ATTN_TARGETS, add_lora

EXTRA_KERNEL = "patch_embed.extra.weight"


class ZeroInitExtraBands(nn.Module):
    """Patch embedding for [R, G, B, extra bands]: the original RGB embedding plus a zero-initialised conv."""

    def __init__(self, rgb: nn.Module, n_extra: int):
        super().__init__()
        # forward() adds two (B, h, w, D) tensors; that only holds for DINOv3's un-flattened, un-normed layout.
        if rgb.flatten_embedding or not isinstance(rgb.norm, nn.Identity):
            raise ValueError("Expected a DINOv3 PatchEmbed with flatten_embedding=False and no norm")
        conv = rgb.proj
        self.rgb = rgb
        self.n_extra = n_extra
        # No bias: the RGB branch already adds the original bias once.
        self.extra = nn.Conv2d(n_extra, conv.out_channels, conv.kernel_size, conv.stride, bias=False)
        nn.init.zeros_(self.extra.weight)
        self.extra.to(conv.weight.device, conv.weight.dtype)

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[1] != 3 + self.n_extra:
            raise ValueError(f"Expected {3 + self.n_extra} channels (RGB + {self.n_extra} extra), got {x.shape[1]}")
        tokens = self.rgb(x[:, :3])  # (B, h, w, D)
        return tokens + self.extra(x[:, 3:]).permute(0, 2, 3, 1)  # (B, D, h, w) -> (B, h, w, D)


def _is_adapter(name: str) -> bool:
    return name == EXTRA_KERNEL or ".lora_a." in name or ".lora_b." in name


def build_model(
    backbone: nn.Module, n_extra: int = 9, rank: int = 16, alpha: float = 16.0, targets=ATTN_TARGETS
) -> nn.Module:
    """Add the extra-band patch embedding and LoRA to a loaded backbone, in place, and return it."""
    backbone.patch_embed = ZeroInitExtraBands(backbone.patch_embed, n_extra)
    add_lora(backbone, rank, alpha, targets)
    for name, param in backbone.named_parameters():
        param.requires_grad = _is_adapter(name)
    # Stay in eval mode also while training: in train mode DINOv3 jitters the RoPE coordinates.
    return backbone.eval()


def trainable_state_dict(model: nn.Module) -> dict[str, Tensor]:
    """Copies of the trainable tensors only (extra-band kernel and LoRA matrices), on the CPU."""
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


def load_trainable_state_dict(model: nn.Module, state: dict[str, Tensor]) -> None:
    """Load tensors saved by trainable_state_dict into a model built with the same settings."""
    expected = {name for name, p in model.named_parameters() if p.requires_grad}
    if set(state) != expected:
        raise ValueError(
            f"Adapter keys do not match the model: missing {sorted(expected - set(state))}, "
            f"unexpected {sorted(set(state) - expected)}"
        )
    model.load_state_dict(state, strict=False)  # still raises if a tensor has the wrong shape
```

## `finetuning/tests/test_lora.py` (new file)
```python
import copy

import pytest
import torch
from torch import nn

from finetuning.lora import LoRALinear, add_lora


def test_lora_linear_equals_base_at_init():
    torch.manual_seed(0)
    base = nn.Linear(8, 6)
    lora = LoRALinear(base, rank=4, alpha=4.0)
    x = torch.randn(5, 8)

    assert torch.equal(lora(x), base(x))
    assert (lora.in_features, lora.out_features) == (8, 6)
    assert lora.lora_a.weight.shape == (4, 8)
    assert lora.lora_b.weight.shape == (6, 4)
    assert torch.count_nonzero(lora.lora_b.weight) == 0


def test_lora_linear_keeps_the_masked_k_bias(tiny_backbone):
    qkv = copy.deepcopy(tiny_backbone.blocks[0].attn.qkv)
    assert type(qkv).__name__ == "LinearKMaskedBias"
    nn.init.normal_(qkv.bias)  # a non-zero bias, so dropping the mask would change the output
    x = torch.randn(2, 5, qkv.in_features)

    assert torch.equal(LoRALinear(qkv, rank=4, alpha=4.0)(x), qkv(x))


def test_lora_linear_adds_the_scaled_low_rank_update():
    torch.manual_seed(0)
    base = nn.Linear(8, 6)
    lora = LoRALinear(base, rank=4, alpha=8.0)  # scale = 8 / 4 = 2
    nn.init.normal_(lora.lora_b.weight)
    x = torch.randn(5, 8)

    expected = base(x) + 2.0 * (x @ lora.lora_a.weight.T @ lora.lora_b.weight.T)
    assert torch.allclose(lora(x), expected, atol=1e-6)
    assert not torch.allclose(lora(x), base(x))


def test_at_init_only_b_gets_a_gradient():
    torch.manual_seed(0)
    lora = LoRALinear(nn.Linear(8, 6), rank=4, alpha=4.0)
    lora(torch.randn(5, 8)).square().sum().backward()

    assert torch.count_nonzero(lora.lora_b.weight.grad) > 0
    # B is zero, so the gradient reaching A is zero on the first step; A starts moving from step 2.
    assert torch.count_nonzero(lora.lora_a.weight.grad) == 0


def test_add_lora_wraps_attention_layers_and_keeps_the_output(tiny_backbone):
    model = copy.deepcopy(tiny_backbone)
    names = add_lora(model, rank=16, alpha=16.0)

    assert len(names) == 2 * len(model.blocks)
    assert names[:2] == ["blocks.0.attn.qkv", "blocks.0.attn.proj"]
    for blk in model.blocks:
        assert isinstance(blk.attn.qkv, LoRALinear)
        assert isinstance(blk.attn.proj, LoRALinear)
        assert not isinstance(blk.mlp.fc1, LoRALinear)

    n_lora = sum(p.numel() for name, p in model.named_parameters() if ".lora_" in name)
    assert n_lora == 12 * 16 * (384 + 1152 + 384 + 384)  # 442,368

    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        want = tiny_backbone.forward_features(x)
        got = model.forward_features(x)
    assert torch.equal(got["x_norm_clstoken"], want["x_norm_clstoken"])
    assert torch.equal(got["x_norm_patchtokens"], want["x_norm_patchtokens"])


def test_add_lora_can_also_wrap_the_mlp(tiny_backbone):
    model = copy.deepcopy(tiny_backbone)
    names = add_lora(model, targets=("qkv", "proj", "fc1", "fc2"))

    assert len(names) == 4 * len(model.blocks)
    assert isinstance(model.blocks[0].mlp.fc1, LoRALinear)
    assert isinstance(model.blocks[0].mlp.fc2, LoRALinear)


def test_add_lora_rejects_unknown_targets_and_double_wrapping(tiny_backbone):
    model = copy.deepcopy(tiny_backbone)
    with pytest.raises(ValueError, match="Unknown LoRA targets"):
        add_lora(model, targets=("qkv", "query"))

    add_lora(model)
    with pytest.raises(ValueError, match="already has LoRA"):
        add_lora(model)
```

## `finetuning/tests/test_model.py` (new file)
```python
import copy
from pathlib import Path

import pytest
import torch
from torch import nn

from finetuning.model import (
    EXTRA_KERNEL,
    ZeroInitExtraBands,
    build_model,
    load_trainable_state_dict,
    trainable_state_dict,
)

ROOT = Path(__file__).resolve().parents[2]
VITL_WEIGHTS = ROOT / "weights" / "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"
MMEARTH = ROOT / "data" / "mmearth" / "data_100k_v001"

N_EXTRA = 9
VITS_TRAINABLE = 12 * 16 * (384 + 1152 + 384 + 384) + N_EXTRA * 384 * 16 * 16  # 1,327,104
VITL_TRAINABLE = 24 * 16 * (1024 + 3072 + 1024 + 1024) + N_EXTRA * 1024 * 16 * 16  # 4,718,592


def features(model, x):
    out = model.forward_features(x)
    return out["x_norm_clstoken"], out["x_norm_patchtokens"]


# ---- ZeroInitExtraBands ----


def test_patch_embed_equals_rgb_embedding_at_init(tiny_backbone):
    rgb_embed = copy.deepcopy(tiny_backbone.patch_embed)
    embed = ZeroInitExtraBands(rgb_embed, N_EXTRA)
    x = torch.randn(2, 3 + N_EXTRA, 64, 64)
    x[:, 3:] *= 1e6  # extra bands must not matter at init, whatever their scale

    out = embed(x)
    assert out.shape == (2, 4, 4, 384)
    assert torch.equal(out, rgb_embed(x[:, :3]))
    assert embed.extra.bias is None
    assert embed.extra.weight.shape == (384, N_EXTRA, 16, 16)
    assert torch.count_nonzero(embed.extra.weight) == 0


def test_patch_embed_adds_the_extra_band_conv(tiny_backbone):
    rgb_embed = copy.deepcopy(tiny_backbone.patch_embed)
    embed = ZeroInitExtraBands(rgb_embed, N_EXTRA)
    nn.init.normal_(embed.extra.weight)
    x = torch.randn(2, 3 + N_EXTRA, 64, 64)

    extra = nn.functional.conv2d(x[:, 3:], embed.extra.weight, stride=16).permute(0, 2, 3, 1)
    assert torch.allclose(embed(x), rgb_embed(x[:, :3]) + extra, atol=1e-5)

    changed = x.clone()
    changed[:, -1] += 1.0  # the last extra band
    assert not torch.allclose(embed(changed), embed(x))


def test_patch_embed_gradient_reaches_only_the_extra_kernel(tiny_backbone):
    rgb_embed = copy.deepcopy(tiny_backbone.patch_embed).requires_grad_(False)
    embed = ZeroInitExtraBands(rgb_embed, N_EXTRA)
    embed(torch.randn(2, 3 + N_EXTRA, 64, 64)).square().sum().backward()

    assert torch.count_nonzero(embed.extra.weight.grad) > 0
    assert rgb_embed.proj.weight.grad is None


def test_patch_embed_rejects_a_wrong_channel_count(tiny_backbone):
    embed = ZeroInitExtraBands(copy.deepcopy(tiny_backbone.patch_embed), N_EXTRA)
    with pytest.raises(ValueError, match="Expected 12 channels"):
        embed(torch.randn(2, 3, 64, 64))


# ---- build_model ----


def test_step0_output_equals_plain_backbone_on_rgb(tiny_backbone):
    model = build_model(copy.deepcopy(tiny_backbone), n_extra=N_EXTRA)
    x = torch.randn(2, 3 + N_EXTRA, 64, 64)

    with torch.no_grad():
        want_cls, want_patch = features(tiny_backbone, x[:, :3])
        got_cls, got_patch = features(model, x)
    assert torch.equal(got_cls, want_cls)
    assert torch.equal(got_patch, want_patch)


def test_only_the_adapters_are_trainable(tiny_backbone):
    model = build_model(copy.deepcopy(tiny_backbone), n_extra=N_EXTRA)
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}

    assert EXTRA_KERNEL in trainable
    assert all(name == EXTRA_KERNEL or ".lora_a." in name or ".lora_b." in name for name in trainable)
    assert len(trainable) == 1 + 2 * 2 * len(model.blocks)  # kernel + (A, B) for qkv and proj per block
    assert sum(p.numel() for p in trainable.values()) == VITS_TRAINABLE
    assert not model.training


def test_one_step_changes_the_output_but_no_original_weight(tiny_backbone):
    torch.manual_seed(0)
    model = build_model(copy.deepcopy(tiny_backbone), n_extra=N_EXTRA)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    x = torch.randn(2, 3 + N_EXTRA, 64, 64)
    with torch.no_grad():
        cls_before, _ = features(model, x)

    # weight_decay on purpose: it must not reach the frozen tensors either.
    optimiser = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1, weight_decay=0.1)
    cls, patch = features(model, x)
    (cls.square().mean() + patch.square().mean()).backward()
    optimiser.step()

    after = model.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert EXTRA_KERNEL in changed
    assert any(".lora_b." in k for k in changed)
    assert all(k == EXTRA_KERNEL or ".lora_a." in k or ".lora_b." in k for k in changed)

    other_extra = x.clone()
    other_extra[:, 3:] += 1.0
    with torch.no_grad():
        cls_after, _ = features(model, x)
        cls_other, _ = features(model, other_extra)
    assert not torch.equal(cls_after, cls_before)
    assert not torch.equal(cls_other, cls_after)  # the extra bands now affect the output


def test_trainable_state_dict_round_trips_onto_a_fresh_model(tiny_backbone, tmp_path):
    torch.manual_seed(0)
    model = build_model(copy.deepcopy(tiny_backbone), n_extra=N_EXTRA)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.normal_(std=0.02)  # stand-in for training

    state = trainable_state_dict(model)
    assert set(state) == {name for name, p in model.named_parameters() if p.requires_grad}
    torch.save(state, tmp_path / "adapter.pt")

    fresh = build_model(copy.deepcopy(tiny_backbone), n_extra=N_EXTRA)
    load_trainable_state_dict(fresh, torch.load(tmp_path / "adapter.pt"))

    x = torch.randn(2, 3 + N_EXTRA, 64, 64)
    with torch.no_grad():
        want_cls, want_patch = features(model, x)
        got_cls, got_patch = features(fresh, x)
    assert torch.equal(got_cls, want_cls)
    assert torch.equal(got_patch, want_patch)


def test_load_rejects_missing_extra_and_wrong_rank(tiny_backbone):
    model = build_model(copy.deepcopy(tiny_backbone), n_extra=N_EXTRA)
    state = trainable_state_dict(model)

    missing = {k: v for k, v in state.items() if k != EXTRA_KERNEL}
    with pytest.raises(ValueError, match="missing"):
        load_trainable_state_dict(model, missing)

    with pytest.raises(ValueError, match="unexpected"):
        load_trainable_state_dict(model, {**state, "not_a_key": torch.zeros(1)})

    rank8 = build_model(copy.deepcopy(tiny_backbone), n_extra=N_EXTRA, rank=8)
    with pytest.raises(RuntimeError, match="size mismatch"):
        load_trainable_state_dict(rank8, state)


# ---- the real model ----


@pytest.mark.skipif(
    not VITL_WEIGHTS.is_file() or not list(MMEARTH.glob("*.h5")),
    reason="needs the ViT-L SAT-493M weights and the MMEarth download",
)
def test_real_vitl_step0_equality_on_mmearth():
    from finetuning.data import MMEarthS2
    from misc.backbone import load_backbone

    dataset = MMEarthS2(MMEARTH, split="holdout")
    x = torch.stack([dataset[i] for i in range(4)])
    assert x.shape == (4, 3 + N_EXTRA, 128, 128)

    plain = load_backbone("dinov3_vitl16", weights=VITL_WEIGHTS)
    with torch.no_grad():
        want_cls, want_patch = features(plain, x[:, :3])

    model = build_model(plain, n_extra=N_EXTRA)  # adapts `plain` in place; it is not used again
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == VITL_TRAINABLE
    with torch.no_grad():
        got_cls, got_patch = features(model, x)

    assert torch.isfinite(got_cls).all() and torch.isfinite(got_patch).all()
    assert torch.equal(got_cls, want_cls)
    assert torch.equal(got_patch, want_patch)
```

## `finetuning/scripts/train.py` (new file)
```python
"""Finetune DINOv3 on MMEarth Sentinel-2 with LoRA and a zero-initialised extra-band patch embedding.

Three models, all starting from the same DINOv3 weights:
    student    adapted model; its LoRA matrices and extra-band kernel are the only tensors that train
    teacher    copy of the student, updated as a moving average (EMA) of the student's trainable tensors
    reference  plain frozen DINOv3 on RGB, never updated

Loss = distance(student(some bands dropped, some patches masked), teacher(all bands))
     + anchor_weight * distance(student(RGB only), reference(RGB))
where distance is the cosine distance of the CLS tokens plus that of the patch tokens.

Output: <out>/adapter.pt (student and teacher adapter tensors), <out>/config.json, <out>/log.jsonl

Example:
    python finetuning/scripts/train.py --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
        --steps 300 --batch-size 16 --device mps --out weights/finetuned/smoke
"""

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `finetuning` and `misc` import when run as a script

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from finetuning.data import EXTRA_BANDS, MMEarthS2  # noqa: E402
from finetuning.model import build_model, trainable_state_dict  # noqa: E402
from misc.backbone import load_backbone  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(ROOT / "data" / "mmearth" / "data_100k_v001"))
    p.add_argument("--model", default="dinov3_vitl16")
    p.add_argument("--weights", default=None, help="DINOv3 .pth file; omit for random weights (tests only)")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=20, help="steps of linear learning-rate warmup")
    p.add_argument("--band-drop", type=float, default=0.3, help="chance of zeroing each input band for the student")
    p.add_argument("--mask-ratio", type=float, default=0.3, help="share of patches masked for the student")
    p.add_argument("--ema", type=float, default=0.996, help="teacher momentum")
    p.add_argument("--anchor-weight", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def feature_distance(student_out: dict, target_out: dict) -> torch.Tensor:
    """Cosine distance of the CLS tokens plus that of the patch tokens; 0 when the features are equal."""
    cls = 1 - F.cosine_similarity(student_out["x_norm_clstoken"], target_out["x_norm_clstoken"], dim=-1).mean()
    patch = 1 - F.cosine_similarity(student_out["x_norm_patchtokens"], target_out["x_norm_patchtokens"], dim=-1).mean()
    return cls + patch


def drop_bands(x: torch.Tensor, p: float) -> torch.Tensor:
    """Zero each band of each image with probability p. RGB can be dropped too, so that the
    extra bands have something to explain; in normalised units zero means "the average value"."""
    keep = torch.rand(x.shape[0], x.shape[1], 1, 1, device=x.device) >= p
    return x * keep


@torch.no_grad()
def ema_update(teacher, student, momentum: float) -> None:
    """Move the teacher's adapter tensors towards the student's. Frozen tensors are equal already."""
    for p_student, p_teacher in zip(student.parameters(), teacher.parameters()):
        if p_student.requires_grad:
            p_teacher.mul_(momentum).add_(p_student, alpha=1 - momentum)


def lr_factor(step: int, warmup: int, total: int) -> float:
    """Linear warmup, then cosine decay to zero."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    reference = load_backbone(args.model, args.weights, device=args.device)
    student = build_model(copy.deepcopy(reference), len(EXTRA_BANDS), args.rank, args.alpha)
    # The teacher keeps the same requires_grad flags, so trainable_state_dict works on it too.
    # It is only ever run under no_grad and is never given to the optimiser.
    teacher = copy.deepcopy(student)

    params = [p for p in student.parameters() if p.requires_grad]
    print(f"trainable parameters: {sum(p.numel() for p in params):,}")
    optimiser = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: lr_factor(s, args.warmup, args.steps))

    dataset = MMEarthS2(args.data, split="train")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True)

    step, start = 0, time.time()
    with open(out / "log.jsonl", "a") as log:
        while step < args.steps:
            for x in loader:  # (B, 3 + 9, H, W): R, G, B, then the extra bands
                x = x.to(args.device)

                with torch.no_grad():
                    teacher_out = teacher.forward_features(x)
                    reference_out = reference.forward_features(x[:, :3])

                n_patches = teacher_out["x_norm_patchtokens"].shape[1]
                masks = torch.rand(x.shape[0], n_patches, device=x.device) < args.mask_ratio
                student_out = student.forward_features(drop_bands(x, args.band_drop), masks=masks)
                distill = feature_distance(student_out, teacher_out)

                rgb_only = x.clone()
                rgb_only[:, 3:] = 0  # zero extra bands add nothing to the tokens
                anchor = feature_distance(student.forward_features(rgb_only), reference_out)

                loss = distill + args.anchor_weight * anchor
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                schedule.step()
                ema_update(teacher, student, args.ema)
                step += 1

                record = {
                    "step": step,
                    "loss": loss.item(),
                    "distill": distill.item(),
                    "anchor": anchor.item(),
                    "seconds": round(time.time() - start, 1),
                }
                log.write(json.dumps(record) + "\n")
                log.flush()
                if step % 10 == 0 or step == 1:
                    print(record)

                if step % args.save_every == 0 or step == args.steps:
                    adapter = {
                        "student": trainable_state_dict(student),
                        "teacher": trainable_state_dict(teacher),
                        "step": step,
                    }
                    torch.save(adapter, out / "adapter.pt")
                if step == args.steps:
                    break


if __name__ == "__main__":
    main()
```
