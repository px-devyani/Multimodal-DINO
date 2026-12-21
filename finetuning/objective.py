"""Training objective for the adapted DINOv3 (one view; optional band dropout for the student).

    loss = cls_weight * L_cls + patch_weight * L_patch + koleo_weight * L_koleo + anchor_weight * L_anchor

L_cls     cosine distance between the student's and the teacher's CLS token
L_patch   the same for patch tokens, at the student's masked patches only (as DINOv3's iBOT loss)
L_koleo   DINOv3's KoLeo regulariser on the student's CLS tokens (spreads the batch apart)
L_anchor  cosine distance between the student on RGB only and plain frozen DINOv3 (CLS + all patches)

anchor_weight is 0 by default: L_anchor is then only measured, and nothing trains on it.

The teacher is a copy of the student whose adapter tensors follow the student's by a moving average.
With band dropout the student sees some extra bands zeroed, while the teacher always sees all bands.
"""

import sys

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from misc.backbone import DEFAULT_DINOV3_REPO

# torch.hub only puts third_party/dinov3 on sys.path while it loads a backbone;
# add it here so this module also imports on its own.
if str(DEFAULT_DINOV3_REPO) not in sys.path:
    sys.path.insert(0, str(DEFAULT_DINOV3_REPO))
from dinov3.data.masking import MaskingGenerator  # noqa: E402
from dinov3.loss.koleo_loss import KoLeoLoss  # noqa: E402

koleo_loss = KoLeoLoss()  # has no parameters or state


def sample_patch_masks(
    batch: int,
    grid: tuple[int, int],
    mask_probability: float = 0.5,
    ratio_min_max: tuple[float, float] = (0.1, 0.5),
) -> Tensor:
    """Block-wise patch masks as in DINOv3's collate function: bool (batch, h * w), True = masked.

    A share `mask_probability` of the images is masked, with the masked share of patches spread
    evenly over `ratio_min_max`; the other images get no mask. Which images are masked is random.
    """
    h, w = grid
    n_tokens = h * w
    generator = MaskingGenerator(input_size=(h, w), max_num_patches=0.5 * n_tokens)
    n_masked_images = int(batch * mask_probability)
    upper = torch.linspace(*ratio_min_max, n_masked_images + 1)

    masks = [torch.from_numpy(generator(int(n_tokens * upper[i + 1]))) for i in range(n_masked_images)]
    masks += [torch.zeros(h, w, dtype=torch.bool) for _ in range(batch - n_masked_images)]
    return torch.stack(masks)[torch.randperm(batch)].flatten(1)


def drop_extra_bands(x: Tensor, probability: float) -> Tensor:
    """x of shape (B, 3 + n_extra, H, W) with each extra band of each image set to zero with the given
    probability. RGB (channels 0-2) is never dropped. Zero is a band's mean, as the bands are z-scored.

    Returns x itself when the probability is 0, otherwise a changed copy.
    """
    if probability == 0:
        return x
    # Drawn on the CPU, so that a seed gives the same bands on every device.
    keep = torch.rand(x.shape[0], x.shape[1] - 3) >= probability
    x = x.clone()
    x[:, 3:] *= keep.to(x.device, x.dtype)[:, :, None, None]
    return x


def cls_distance(student_cls: Tensor, teacher_cls: Tensor) -> Tensor:
    """Mean cosine distance between (B, D) CLS tokens; 0 when they point the same way."""
    return (1 - F.cosine_similarity(student_cls, teacher_cls, dim=-1)).mean()


def masked_patch_distance(student_patch: Tensor, teacher_patch: Tensor, masks: Tensor) -> Tensor:
    """Cosine distance between (B, N, D) patch tokens at masked positions only.

    Averaged over each image's masked patches, then over the batch; an image with no mask adds 0
    (the same weighting as DINOv3's iBOTPatchLoss.forward).
    """
    distance = 1 - F.cosine_similarity(student_patch, teacher_patch, dim=-1)  # (B, N)
    per_image = (distance * masks).sum(dim=1) / masks.sum(dim=1).clamp(min=1)
    return per_image.mean()


def anchor_distance(student_out: dict, reference_out: dict) -> Tensor:
    """Cosine distance of the CLS tokens plus that of all patch tokens."""
    patch = 1 - F.cosine_similarity(student_out["x_norm_patchtokens"], reference_out["x_norm_patchtokens"], dim=-1)
    return cls_distance(student_out["x_norm_clstoken"], reference_out["x_norm_clstoken"]) + patch.mean()


@torch.no_grad()
def ema_update(teacher: nn.Module, student: nn.Module, momentum: float) -> None:
    """teacher = momentum * teacher + (1 - momentum) * student, for the trainable (adapter) tensors only."""
    for p_student, p_teacher in zip(student.parameters(), teacher.parameters()):
        if p_student.requires_grad:
            p_teacher.mul_(momentum).add_(p_student, alpha=1 - momentum)


def compute_loss(
    student: nn.Module,
    teacher: nn.Module,
    reference: nn.Module,
    x: Tensor,
    masks: Tensor | None,
    cls_weight: float = 1.0,
    patch_weight: float = 1.0,
    koleo_weight: float = 0.1,
    anchor_weight: float = 0.0,
    band_dropout: float = 0.0,
) -> dict[str, Tensor]:
    """The loss for one batch x of shape (B, 3 + n_extra, H, W), and its four parts.

    student, teacher: adapted models (finetuning.model.build_model); reference: the plain backbone.
    masks: bool (B, n_patches) from sample_patch_masks, or None for no masking.
    band_dropout: probability that an extra band is zeroed in the student's input (drop_extra_bands).
    A student with a smaller patch size than the reference (build_model's patch_size) is compared with
    the reference on the enlarged image, where both have the same token grid.
    """
    rgb = x[:, :3]
    enlarge = reference.patch_size // student.patch_size
    if enlarge > 1:
        # Nearest neighbour: with it the student equals the reference at step 0 (model.set_patch_size).
        rgb = F.interpolate(rgb, scale_factor=enlarge, mode="nearest")
    with torch.no_grad():
        teacher_out = teacher.forward_features(x)
        reference_out = reference.forward_features(rgb)

    if masks is not None:
        masks = masks.to(x.device)
    student_out = student.forward_features(drop_extra_bands(x, band_dropout), masks=masks)

    cls = cls_distance(student_out["x_norm_clstoken"], teacher_out["x_norm_clstoken"])
    if masks is None:
        patch = cls.new_zeros(())
    else:
        patch = masked_patch_distance(student_out["x_norm_patchtokens"], teacher_out["x_norm_patchtokens"], masks)
    koleo = koleo_loss(student_out["x_norm_clstoken"])

    rgb_only = x.clone()
    rgb_only[:, 3:] = 0  # zero extra bands add nothing to the patch tokens
    # With weight 0 the anchor is still measured, to show how far the student has drifted, but
    # without a gradient.
    with torch.set_grad_enabled(anchor_weight != 0):
        anchor = anchor_distance(student.forward_features(rgb_only), reference_out)

    loss = cls_weight * cls + patch_weight * patch + koleo_weight * koleo + anchor_weight * anchor
    return {"loss": loss, "cls": cls, "patch": patch, "koleo": koleo, "anchor": anchor}
