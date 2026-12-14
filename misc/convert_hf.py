"""Convert DINOv3 ViT weights from the Hugging Face `transformers` layout to the original DINOv3 layout.

The Hub repos (e.g. facebook/dinov3-vitl16-pretrain-sat493m) hold model.safetensors with transformers names.
The result loads strictly into the vendored DINOv3 model, so `load_backbone` can use it.
"""

import re
import sys
from pathlib import Path

import torch

from misc.backbone import DEFAULT_DINOV3_REPO

# transformers name -> DINOv3 name (non-block tensors)
_TOP_LEVEL = {
    "embeddings.cls_token": "cls_token",
    "embeddings.register_tokens": "storage_tokens",
    "embeddings.patch_embeddings.weight": "patch_embed.proj.weight",
    "embeddings.patch_embeddings.bias": "patch_embed.proj.bias",
    "norm.weight": "norm.weight",
    "norm.bias": "norm.bias",
}

# per block: transformers suffix -> DINOv3 suffix (attention q/k/v handled separately)
_BLOCK = {
    "attention.o_proj.weight": "attn.proj.weight",
    "attention.o_proj.bias": "attn.proj.bias",
    "layer_scale1.lambda1": "ls1.gamma",
    "layer_scale2.lambda1": "ls2.gamma",
    "mlp.up_proj.weight": "mlp.fc1.weight",
    "mlp.up_proj.bias": "mlp.fc1.bias",
    "mlp.down_proj.weight": "mlp.fc2.weight",
    "mlp.down_proj.bias": "mlp.fc2.bias",
    "norm1.weight": "norm1.weight",
    "norm1.bias": "norm1.bias",
    "norm2.weight": "norm2.weight",
    "norm2.bias": "norm2.bias",
}
_QKV = ("q_proj.weight", "q_proj.bias", "k_proj.weight", "v_proj.weight", "v_proj.bias")

# Non-trained buffers that transformers does not store; copied from a freshly built reference model.
_BUFFERS = re.compile(r"(blocks\.\d+\.attn\.qkv\.bias_mask|rope_embed\.periods)$")


def hf_to_dinov3(hf: dict[str, torch.Tensor], reference: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map a transformers DINOv3ViTModel state dict onto the keys/shapes of `reference` (a DINOv3 state dict).

    Raises ValueError if any HF tensor is unused or any reference key cannot be filled.
    """
    out, used = {}, set()

    def take(key):
        if key not in hf:
            raise ValueError(f"HF weights are missing {key!r}")
        used.add(key)
        return hf[key]

    for hf_key, key in _TOP_LEVEL.items():
        out[key] = take(hf_key)
    out["mask_token"] = take("embeddings.mask_token").reshape(reference["mask_token"].shape)

    n_blocks = 1 + max(int(m.group(1)) for k in reference if (m := re.match(r"blocks\.(\d+)\.", k)))
    for i in range(n_blocks):
        h, b = f"layer.{i}.", f"blocks.{i}."
        for hf_suffix, suffix in _BLOCK.items():
            out[b + suffix] = take(h + hf_suffix)
        q_w, q_b, k_w, v_w, v_b = (take(h + "attention." + s) for s in _QKV)
        out[b + "attn.qkv.weight"] = torch.cat([q_w, k_w, v_w])
        # transformers has no key bias; DINOv3 zeroes it through bias_mask, so zeros are exact.
        out[b + "attn.qkv.bias"] = torch.cat([q_b, torch.zeros_like(q_b), v_b])

    for key, value in reference.items():
        if _BUFFERS.search(key):
            out[key] = value.clone()
    # local_cls_norm (SAT models) is only applied to local crops during training
    # (vision_transformer.py:239), so it does not affect frozen inference.
    if "local_cls_norm.weight" in reference:
        out["local_cls_norm.weight"] = out["norm.weight"].clone()
        out["local_cls_norm.bias"] = out["norm.bias"].clone()

    unexpected = sorted(set(hf) - used)
    if unexpected:
        raise ValueError(f"HF weights have unexpected tensors: {unexpected[:5]} ...")
    missing = sorted(set(reference) - set(out))
    if missing:
        raise ValueError(f"Conversion is missing DINOv3 tensors: {missing[:5]} ...")
    for key, value in out.items():
        if value.shape != reference[key].shape:
            raise ValueError(f"Shape mismatch for {key}: {tuple(value.shape)} vs {tuple(reference[key].shape)}")
    return {k: v.contiguous() for k, v in out.items()}


def sat_vitl16_reference() -> dict[str, torch.Tensor]:
    """State dict of a freshly built DINOv3 ViT-L/16 SAT-493M architecture (random weights, correct buffers)."""
    sys.path.insert(0, str(DEFAULT_DINOV3_REPO))
    from dinov3.hub.backbones import Weights, dinov3_vitl16

    return dinov3_vitl16(pretrained=False, weights=Weights.SAT493M).state_dict()


def convert_file(src_dir: Path, dst: Path) -> Path:
    """Convert <src_dir>/model.safetensors (SAT ViT-L/16) into a DINOv3 .pth at `dst`."""
    from safetensors.torch import load_file

    converted = hf_to_dinov3(load_file(Path(src_dir) / "model.safetensors"), sat_vitl16_reference())
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(converted, dst)
    return dst
