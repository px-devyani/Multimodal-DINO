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


def add_lora(
    model: nn.Module, rank: int = 16, alpha: float = 16.0, targets=ATTN_TARGETS, blocks=None
) -> list[str]:
    """Wrap the target linear layers of the transformer blocks, in place. Returns the wrapped names.

    blocks: indices of the blocks that get LoRA, counted from the input; None means every block.
    """
    unknown = set(targets) - set(ATTN_TARGETS + MLP_TARGETS)
    if unknown:
        raise ValueError(f"Unknown LoRA targets {sorted(unknown)}; choose from {ATTN_TARGETS + MLP_TARGETS}")

    n_blocks = len(model.blocks)
    blocks = range(n_blocks) if blocks is None else list(blocks)
    outside = [i for i in blocks if not 0 <= i < n_blocks]
    if outside:
        raise ValueError(f"LoRA block indices {outside} are outside 0..{n_blocks - 1}")

    wrapped = []
    for i in blocks:
        blk = model.blocks[i]
        for target in targets:
            parent_name = "attn" if target in ATTN_TARGETS else "mlp"
            parent = getattr(blk, parent_name)
            layer = getattr(parent, target)
            if isinstance(layer, LoRALinear):
                raise ValueError(f"blocks.{i}.{parent_name}.{target} already has LoRA")
            setattr(parent, target, LoRALinear(layer, rank, alpha))
            wrapped.append(f"blocks.{i}.{parent_name}.{target}")
    return wrapped
