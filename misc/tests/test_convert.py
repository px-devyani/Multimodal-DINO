import re
from pathlib import Path

import pytest
import torch

from misc.backbone import extract, load_backbone
from misc.convert_hf import hf_to_dinov3

ROOT = Path(__file__).resolve().parents[2]
HF_SAT_DIR = ROOT / "weights" / "dinov3-vitl16-sat493m-hf"


def dinov3_to_hf(sd: dict) -> dict:
    """Test helper: write a DINOv3 state dict under transformers DINOv3ViTModel names (as on the Hub)."""
    hf = {
        "embeddings.cls_token": sd["cls_token"],
        "embeddings.mask_token": sd["mask_token"].reshape(1, 1, -1),
        "embeddings.register_tokens": sd["storage_tokens"],
        "embeddings.patch_embeddings.weight": sd["patch_embed.proj.weight"],
        "embeddings.patch_embeddings.bias": sd["patch_embed.proj.bias"],
        "norm.weight": sd["norm.weight"],
        "norm.bias": sd["norm.bias"],
    }
    n_blocks = 1 + max(int(m.group(1)) for k in sd if (m := re.match(r"blocks\.(\d+)\.", k)))
    for i in range(n_blocks):
        b, h = f"blocks.{i}.", f"layer.{i}."
        q, k, v = sd[b + "attn.qkv.weight"].chunk(3)
        qb, _, vb = sd[b + "attn.qkv.bias"].chunk(3)  # HF has no k bias
        hf.update({
            h + "attention.q_proj.weight": q, h + "attention.q_proj.bias": qb,
            h + "attention.k_proj.weight": k,
            h + "attention.v_proj.weight": v, h + "attention.v_proj.bias": vb,
            h + "attention.o_proj.weight": sd[b + "attn.proj.weight"],
            h + "attention.o_proj.bias": sd[b + "attn.proj.bias"],
            h + "layer_scale1.lambda1": sd[b + "ls1.gamma"],
            h + "layer_scale2.lambda1": sd[b + "ls2.gamma"],
            h + "mlp.up_proj.weight": sd[b + "mlp.fc1.weight"],
            h + "mlp.up_proj.bias": sd[b + "mlp.fc1.bias"],
            h + "mlp.down_proj.weight": sd[b + "mlp.fc2.weight"],
            h + "mlp.down_proj.bias": sd[b + "mlp.fc2.bias"],
            h + "norm1.weight": sd[b + "norm1.weight"], h + "norm1.bias": sd[b + "norm1.bias"],
            h + "norm2.weight": sd[b + "norm2.weight"], h + "norm2.bias": sd[b + "norm2.bias"],
        })
    return {k: v.clone() for k, v in hf.items()}


@pytest.fixture(scope="module")
def source_and_fresh():
    """A random ViT-S (the 'trained' source) and a differently seeded fresh one (the reference)."""
    torch.manual_seed(1)
    source = load_backbone("dinov3_vits16", weights=None)
    torch.manual_seed(2)
    fresh = load_backbone("dinov3_vits16", weights=None)
    return source, fresh


def test_round_trip_restores_weights(source_and_fresh):
    source, fresh = source_and_fresh
    src = source.state_dict()
    converted = hf_to_dinov3(dinov3_to_hf(src), fresh.state_dict())

    assert set(converted) == set(src)
    for key, value in src.items():
        if key.endswith("attn.qkv.bias"):
            q, k, v = converted[key].chunk(3)
            sq, _, sv = value.chunk(3)
            assert torch.equal(q, sq) and torch.equal(v, sv)
            assert torch.equal(k, torch.zeros_like(k))  # masked out by bias_mask anyway
        else:
            assert torch.equal(converted[key], value), key


def test_round_trip_gives_identical_features(source_and_fresh):
    source, fresh = source_and_fresh
    converted = hf_to_dinov3(dinov3_to_hf(source.state_dict()), fresh.state_dict())
    fresh.load_state_dict(converted, strict=True)

    x = torch.rand(2, 3, 32, 32)
    a, b = extract(source, x), extract(fresh, x)
    assert torch.allclose(a["cls"], b["cls"], atol=1e-6)
    assert torch.allclose(a["patch_mean"], b["patch_mean"], atol=1e-6)


def test_missing_hf_key_raises(source_and_fresh):
    source, fresh = source_and_fresh
    hf = dinov3_to_hf(source.state_dict())
    del hf["layer.0.mlp.up_proj.weight"]
    with pytest.raises(ValueError, match="missing"):
        hf_to_dinov3(hf, fresh.state_dict())


def test_unexpected_hf_key_raises(source_and_fresh):
    source, fresh = source_and_fresh
    hf = dinov3_to_hf(source.state_dict())
    hf["pooler.dense.weight"] = torch.zeros(1)
    with pytest.raises(ValueError, match="unexpected"):
        hf_to_dinov3(hf, fresh.state_dict())


def test_local_cls_norm_filled_from_norm_when_reference_has_it(source_and_fresh):
    source, fresh = source_and_fresh
    ref = dict(fresh.state_dict())
    ref["local_cls_norm.weight"] = torch.zeros_like(ref["norm.weight"])
    ref["local_cls_norm.bias"] = torch.zeros_like(ref["norm.bias"])
    converted = hf_to_dinov3(dinov3_to_hf(source.state_dict()), ref)
    assert torch.equal(converted["local_cls_norm.weight"], source.state_dict()["norm.weight"])


# --- real SAT-493M weights vs. transformers (decisive check) --------------

@pytest.mark.skipif(not (HF_SAT_DIR / "model.safetensors").is_file(), reason="HF SAT weights not downloaded")
def test_converted_sat_vitl_matches_transformers(tmp_path):
    transformers = pytest.importorskip("transformers")
    from misc.convert_hf import convert_file

    dst = convert_file(HF_SAT_DIR, tmp_path / "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth")
    ours = load_backbone("dinov3_vitl16", weights=str(dst))  # strict load inside DINOv3
    hf = transformers.DINOv3ViTModel.from_pretrained(HF_SAT_DIR).eval()

    torch.manual_seed(0)
    x = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        out = ours.forward_features(x)
        hidden = hf(pixel_values=x).last_hidden_state  # [cls, 4 registers, patches], after final norm
    assert torch.allclose(out["x_norm_clstoken"], hidden[:, 0], atol=1e-4)
    assert torch.allclose(out["x_norm_patchtokens"], hidden[:, 5:], atol=1e-4)
