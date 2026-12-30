"""SAM 3's frozen image encoder as a source of patch tokens.

It sees RGB at 1008 px and gives 72 x 72 tokens of 1024 numbers. They are averaged to a coarser grid, so that a head on them
gets as many tokens as one on DINOv3's. The weights are gated on Hugging Face (facebook/sam3).
"""

import torch
import torch.nn.functional as F

SAM3_REPO = "facebook/sam3"
SAM3_SIZE = 1008
# RGB in 0..1 -> -1..1, as in the model's processor_config.json.
SAM3_MEAN = SAM3_STD = (0.5, 0.5, 0.5)


def load_sam3_encoder(device: str = "cpu") -> torch.nn.Module:
    """The image encoder alone, frozen. Half precision, except on the CPU."""
    from transformers import Sam3Model

    dtype = torch.float32 if device == "cpu" else torch.float16
    encoder = Sam3Model.from_pretrained(SAM3_REPO, dtype=dtype).vision_encoder.backbone
    return encoder.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def sam3_tokens(model: torch.nn.Module, images: torch.Tensor, grid: int) -> torch.Tensor:
    """(B, grid, grid, D): the last block's tokens, averaged over each cell of the grid. On the CPU."""
    tokens = model(images.to(next(model.parameters()).dtype)).last_hidden_state
    side = round(tokens.shape[1] ** 0.5)
    # The CPU, because MPS cannot average to a grid that does not divide the 72 tokens per side.
    x = tokens.float().cpu().reshape(len(tokens), side, side, -1).permute(0, 3, 1, 2)
    return F.adaptive_avg_pool2d(x, grid).permute(0, 2, 3, 1)
