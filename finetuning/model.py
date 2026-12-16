"""DINOv3 with extra input bands: zero-initialised extra-band patch embedding + LoRA.

At step 0 the adapted model gives exactly the plain backbone's output on the RGB channels.
Only the extra-band kernel and the LoRA matrices train; every original weight stays frozen, unless
train_rgb=True, which also trains the original RGB patch-embedding kernel and bias.
"""

from torch import Tensor, nn

from finetuning.lora import ATTN_TARGETS, add_lora

EXTRA_KERNEL = "patch_embed.extra.weight"
RGB_PATCH_EMBED = ("patch_embed.rgb.proj.weight", "patch_embed.rgb.proj.bias")  # DINOv3's own, pretrained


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
    backbone: nn.Module,
    n_extra: int = 9,
    rank: int = 16,
    alpha: float = 16.0,
    targets=ATTN_TARGETS,
    lora_blocks=None,
    train_rgb: bool = False,
) -> nn.Module:
    """Add the extra-band patch embedding and LoRA to a loaded backbone, in place, and return it.

    lora_blocks: indices of the blocks that get LoRA; None means every block, an empty list none
    (then the extra-band kernel is the only trainable tensor).
    train_rgb: also train the original RGB patch-embedding kernel and bias. They start from DINOv3's
    values, so the output at step 0 is the same either way.
    """
    backbone.patch_embed = ZeroInitExtraBands(backbone.patch_embed, n_extra)
    add_lora(backbone, rank, alpha, targets, lora_blocks)
    for name, param in backbone.named_parameters():
        param.requires_grad = _is_adapter(name) or (train_rgb and name in RGB_PATCH_EMBED)
    # Stay in eval mode also while training: in train mode DINOv3 jitters the RoPE coordinates.
    return backbone.eval()


def trainable_state_dict(model: nn.Module) -> dict[str, Tensor]:
    """Copies of the trainable tensors only (extra-band kernel, LoRA matrices, and the RGB patch
    embedding if it trains), on the CPU."""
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
