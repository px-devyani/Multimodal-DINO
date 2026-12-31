"""SAM 3's frozen image encoder as a source of patch tokens, and SAM 3 as a source of outlines.

The encoder sees RGB at 1008 px and gives 72 x 72 tokens of 1024 numbers. They are averaged to a coarser grid, so that a head on them
gets as many tokens as one on DINOv3's.

For outlines, the whole model is asked what lies at each point of a regular grid. Nothing is trained, and the outlines have
no names. The weights are gated on Hugging Face (facebook/sam3).
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

SAM3_REPO = "facebook/sam3"
SAM3_SIZE = 1008
# RGB in 0..1 -> -1..1, as in the model's processor_config.json.
SAM3_MEAN = SAM3_STD = (0.5, 0.5, 0.5)
# Looser than the defaults (0.88 and 0.95), with which SAM 3 outlines only 2 to 5% of a Sentinel-2 tile.
OUTLINE_SETTINGS = {"points_per_crop": 16, "pred_iou_thresh": 0.5, "stability_score_thresh": 0.7}
MIN_SEGMENT = 64  # pixels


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


# --- outlines ---------------------------------------------------------------


def load_sam3_generator(device: str = "cpu"):
    """The whole model as a function: image -> the masks it finds on a grid of points."""
    from transformers import Sam3TrackerModel, Sam3TrackerProcessor, pipeline

    # Full precision: with half precision, the step that drops double masks fails on NVIDIA GPUs.
    return pipeline(
        "mask-generation",
        model=Sam3TrackerModel.from_pretrained(SAM3_REPO, dtype=torch.float32),
        image_processor=Sam3TrackerProcessor.from_pretrained(SAM3_REPO).image_processor,
        device=device,
    )


def sam3_masks(generator, rgb: np.ndarray, points_per_batch: int = 64) -> np.ndarray:
    """(M, H, W) boolean masks, which may overlap, of one RGB tile (3, H, W) in 0..1."""
    from PIL import Image

    image = Image.fromarray((rgb.transpose(1, 2, 0) * 255).round().astype(np.uint8))
    masks = generator(image, points_per_batch=points_per_batch, **OUTLINE_SETTINGS)["masks"]
    return np.array([torch.as_tensor(mask).cpu().numpy() for mask in masks], dtype=bool).reshape(-1, *rgb.shape[1:])


def masks_to_segments(masks, shape: tuple[int, int], min_area: int = MIN_SEGMENT) -> np.ndarray:
    """(H, W) uint16: the number of the segment each pixel is in, from 1, or 0 for none.

    A smaller mask lies on top of a larger one. What is left of a mask can fall apart: each connected area is a segment.
    Areas under min_area pixels are dropped, not given to a neighbour.
    """
    top = np.zeros(shape, dtype=np.int32)
    for number, mask in enumerate(sorted(masks, key=lambda mask: -np.count_nonzero(mask)), start=1):
        top[mask] = number
    segments = np.zeros(shape, dtype=np.uint16)
    n = 0
    for number in np.unique(top[top > 0]):
        areas, _ = ndimage.label(top == number)
        for area in np.flatnonzero(np.bincount(areas.ravel())[1:] >= min_area) + 1:
            n += 1
            segments[areas == area] = n
    return segments
