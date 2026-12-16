import copy
from pathlib import Path

import pytest
import torch
from torch import nn

from finetuning.model import (
    EXTRA_KERNEL,
    RGB_PATCH_EMBED,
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


@pytest.mark.parametrize("lora_blocks", [[], [0], [0, 1, 2]])
def test_step0_equality_holds_for_any_number_of_lora_blocks(tiny_backbone, lora_blocks):
    model = build_model(copy.deepcopy(tiny_backbone), n_extra=N_EXTRA, lora_blocks=lora_blocks)
    x = torch.randn(2, 3 + N_EXTRA, 64, 64)

    with torch.no_grad():
        want_cls, want_patch = features(tiny_backbone, x[:, :3])
        got_cls, got_patch = features(model, x)
    assert torch.equal(got_cls, want_cls)
    assert torch.equal(got_patch, want_patch)


def test_lora_blocks_choose_which_blocks_train(tiny_backbone):
    model = build_model(copy.deepcopy(tiny_backbone), n_extra=N_EXTRA, lora_blocks=[0, 1, 2])
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}

    assert EXTRA_KERNEL in trainable
    assert len(trainable) == 1 + 2 * 2 * 3  # kernel + (A, B) for qkv and proj in 3 blocks
    lora = trainable - {EXTRA_KERNEL}
    assert all(name.startswith(("blocks.0.", "blocks.1.", "blocks.2.")) for name in lora)


def test_without_lora_blocks_the_extra_kernel_is_the_only_trainable_tensor(tiny_backbone):
    model = build_model(copy.deepcopy(tiny_backbone), n_extra=N_EXTRA, lora_blocks=[])

    assert {name for name, p in model.named_parameters() if p.requires_grad} == {EXTRA_KERNEL}
    assert set(trainable_state_dict(model)) == {EXTRA_KERNEL}


def test_train_rgb_adds_the_rgb_patch_embedding_to_the_trainable_tensors(tiny_backbone):
    frozen = build_model(copy.deepcopy(tiny_backbone), n_extra=N_EXTRA, lora_blocks=[])
    model = build_model(copy.deepcopy(tiny_backbone), n_extra=N_EXTRA, lora_blocks=[], train_rgb=True)

    assert set(trainable_state_dict(frozen)) == {EXTRA_KERNEL}  # the default keeps RGB frozen
    assert set(trainable_state_dict(model)) == {EXTRA_KERNEL, *RGB_PATCH_EMBED}
    assert model.patch_embed.rgb.proj.weight.shape == (384, 3, 16, 16)
    assert model.patch_embed.rgb.proj.bias.shape == (384,)

    x = torch.randn(2, 3 + N_EXTRA, 64, 64)
    with torch.no_grad():
        want_cls, want_patch = features(tiny_backbone, x[:, :3])
        got_cls, got_patch = features(model, x)
    assert torch.equal(got_cls, want_cls)  # step-0 equality does not depend on what trains
    assert torch.equal(got_patch, want_patch)


def test_train_rgb_one_step_changes_only_the_patch_embedding(tiny_backbone):
    torch.manual_seed(0)
    model = build_model(copy.deepcopy(tiny_backbone), n_extra=N_EXTRA, lora_blocks=[], train_rgb=True)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    x = torch.randn(2, 3 + N_EXTRA, 64, 64)

    optimiser = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1, weight_decay=0.1)
    cls, patch = features(model, x)
    (cls.square().mean() + patch.square().mean()).backward()
    optimiser.step()

    after = model.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed == {EXTRA_KERNEL, *RGB_PATCH_EMBED}
    # The model was built on a copy, so the plain backbone it came from still has DINOv3's kernel.
    assert torch.equal(tiny_backbone.patch_embed.proj.weight, before["patch_embed.rgb.proj.weight"])


def test_train_rgb_state_round_trips_and_needs_a_model_built_the_same_way(tiny_backbone):
    torch.manual_seed(0)
    model = build_model(copy.deepcopy(tiny_backbone), n_extra=N_EXTRA, lora_blocks=[0], train_rgb=True)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.02)  # stand-in for training
    state = trainable_state_dict(model)

    fresh = build_model(copy.deepcopy(tiny_backbone), n_extra=N_EXTRA, lora_blocks=[0], train_rgb=True)
    load_trainable_state_dict(fresh, state)
    x = torch.randn(2, 3 + N_EXTRA, 64, 64)
    with torch.no_grad():
        want_cls, want_patch = features(model, x)
        got_cls, got_patch = features(fresh, x)
    assert torch.equal(got_cls, want_cls)
    assert torch.equal(got_patch, want_patch)

    rgb_frozen = build_model(copy.deepcopy(tiny_backbone), n_extra=N_EXTRA, lora_blocks=[0])
    with pytest.raises(ValueError, match="unexpected"):
        load_trainable_state_dict(rgb_frozen, state)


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
