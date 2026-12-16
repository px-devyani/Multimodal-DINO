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


def test_add_lora_wraps_only_the_chosen_blocks(tiny_backbone):
    model = copy.deepcopy(tiny_backbone)
    names = add_lora(model, blocks=[0, 1])

    assert names == ["blocks.0.attn.qkv", "blocks.0.attn.proj", "blocks.1.attn.qkv", "blocks.1.attn.proj"]
    for i, blk in enumerate(model.blocks):
        assert isinstance(blk.attn.qkv, LoRALinear) == (i < 2)
        assert isinstance(blk.attn.proj, LoRALinear) == (i < 2)
    n_lora = sum(p.numel() for name, p in model.named_parameters() if ".lora_" in name)
    assert n_lora == 2 * 16 * (384 + 1152 + 384 + 384)  # 2 of the 12 blocks

    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        want = tiny_backbone.forward_features(x)
        got = model.forward_features(x)
    assert torch.equal(got["x_norm_clstoken"], want["x_norm_clstoken"])
    assert torch.equal(got["x_norm_patchtokens"], want["x_norm_patchtokens"])


def test_add_lora_with_no_blocks_changes_nothing(tiny_backbone):
    model = copy.deepcopy(tiny_backbone)

    assert add_lora(model, blocks=[]) == []
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    assert set(model.state_dict()) == set(tiny_backbone.state_dict())


def test_add_lora_rejects_block_indices_outside_the_model(tiny_backbone):
    for blocks in ([12], [0, 99], [-1]):  # the tiny backbone has blocks 0..11
        model = copy.deepcopy(tiny_backbone)
        with pytest.raises(ValueError, match="outside 0..11"):
            add_lora(model, blocks=blocks)
        assert not any(isinstance(m, LoRALinear) for m in model.modules())  # nothing was wrapped before the error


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
