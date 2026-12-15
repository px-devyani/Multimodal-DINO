# Draft code: Finetuning Phase 3 (training objective)
- **Date:** 2026-12-15
- **Plan:** `docs/plans/finetuning-phase3-objective.md`
- **Status:** Draft for line-by-line review. **Nothing here is approved, and neither file exists in the project
  yet.** Each file is written only after the user approves it.

The drafts were run outside the project (scratchpad) on 2026-12-15:
- 14 of the 15 draft tests pass there. The 15th (`test_objective_imports_without_loading_a_backbone_first`)
  starts a new Python process, which cannot see the scratchpad copy; the same import was checked by hand in a
  fresh process and works. It is expected to pass once the file is in the project.
- One real MMEarth batch (16 train tiles) through the real ViT-L SAT-493M on MPS, 8×8 patches:
  - step 0: `cls` 0.100, `patch` 0.326, `koleo` -0.027, `anchor` 0.000 (exactly), `loss` 0.423;
  - after 15 AdamW steps (lr 2e-4, new masks each step, teacher momentum 0.994) on that same batch:
    `cls` 0.138, `patch` 0.259, `koleo` -0.042, `anchor` 0.0016, `loss` 0.394; about 2.3 s per step;
  - after those 15 steps, the student's CLS features with and without the extra bands differ by a cosine
    distance of 0.079, so the extra bands are being used. This is one batch seen 15 times, not evidence of
    what a real run does.
  - DINOv3's `KoLeoLoss` and `MaskingGenerator` work on MPS and on an 8×8 grid.

## `finetuning/objective.py` (new file)
```python
"""Training objective for the adapted DINOv3 (first version: one view, all bands, no band dropout).

    loss = cls_weight * L_cls + patch_weight * L_patch + koleo_weight * L_koleo + anchor_weight * L_anchor

L_cls     cosine distance between the student's and the teacher's CLS token
L_patch   the same for patch tokens, at the student's masked patches only (as DINOv3's iBOT loss)
L_koleo   DINOv3's KoLeo regulariser on the student's CLS tokens (spreads the batch apart)
L_anchor  cosine distance between the student on RGB only and plain frozen DINOv3 (CLS + all patches)

The teacher is a copy of the student whose adapter tensors follow the student's by a moving average.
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
    anchor_weight: float = 1.0,
) -> dict[str, Tensor]:
    """The loss for one batch x of shape (B, 3 + n_extra, H, W), and its four parts.

    student, teacher: adapted models (finetuning.model.build_model); reference: the plain backbone.
    masks: bool (B, n_patches) from sample_patch_masks, or None for no masking.
    """
    with torch.no_grad():
        teacher_out = teacher.forward_features(x)
        reference_out = reference.forward_features(x[:, :3])

    if masks is not None:
        masks = masks.to(x.device)
    student_out = student.forward_features(x, masks=masks)

    cls = cls_distance(student_out["x_norm_clstoken"], teacher_out["x_norm_clstoken"])
    if masks is None:
        patch = cls.new_zeros(())
    else:
        patch = masked_patch_distance(student_out["x_norm_patchtokens"], teacher_out["x_norm_patchtokens"], masks)
    koleo = koleo_loss(student_out["x_norm_clstoken"])

    rgb_only = x.clone()
    rgb_only[:, 3:] = 0  # zero extra bands add nothing to the patch tokens
    anchor = anchor_distance(student.forward_features(rgb_only), reference_out)

    loss = cls_weight * cls + patch_weight * patch + koleo_weight * koleo + anchor_weight * anchor
    return {"loss": loss, "cls": cls, "patch": patch, "koleo": koleo, "anchor": anchor}
```

## `finetuning/tests/test_objective.py` (new file)
```python
import copy
import subprocess
import sys

import pytest
import torch

from finetuning.model import build_model
from finetuning.objective import (
    anchor_distance,
    cls_distance,
    compute_loss,
    ema_update,
    koleo_loss,
    masked_patch_distance,
    sample_patch_masks,
)

N_EXTRA = 9


@pytest.fixture
def models(tiny_backbone):
    """(student, teacher, reference): two adapted copies of the tiny backbone, and the plain one."""
    student = build_model(copy.deepcopy(tiny_backbone), n_extra=N_EXTRA)
    return student, copy.deepcopy(student), tiny_backbone


def is_adapter(name):
    return name == "patch_embed.extra.weight" or ".lora_a." in name or ".lora_b." in name


# ---- patch masks ----


def test_patch_masks_cover_half_the_images_with_10_to_50_percent():
    masks = sample_patch_masks(batch=8, grid=(8, 8))

    assert masks.shape == (8, 64) and masks.dtype == torch.bool
    counts = sorted(masks.sum(dim=1).tolist())
    assert counts[:4] == [0, 0, 0, 0]
    assert all(0.1 * 64 <= c <= 0.5 * 64 for c in counts[4:])


def test_patch_masks_pick_different_images_each_time():
    masked_rows = {tuple(sample_patch_masks(batch=8, grid=(8, 8)).any(dim=1).tolist()) for _ in range(20)}
    assert len(masked_rows) > 1


def test_patch_masks_can_be_switched_off():
    assert not sample_patch_masks(batch=8, grid=(8, 8), mask_probability=0.0).any()


# ---- distances ----


def test_cls_distance_is_cosine_distance():
    a = torch.randn(4, 16)
    assert cls_distance(a, a).item() == pytest.approx(0.0, abs=1e-6)
    assert cls_distance(a, -a).item() == pytest.approx(2.0, abs=1e-6)
    assert cls_distance(a, 5.0 * a).item() == pytest.approx(0.0, abs=1e-6)


def test_masked_patch_distance_uses_masked_positions_only():
    teacher = torch.randn(2, 4, 8)
    student = teacher.clone()
    masks = torch.tensor([[True, True, False, False], [False, False, False, True]])

    assert masked_patch_distance(student, teacher, masks).item() == pytest.approx(0.0, abs=1e-6)

    student[0, 2] = -teacher[0, 2]  # an unmasked patch: must not count
    assert masked_patch_distance(student, teacher, masks).item() == pytest.approx(0.0, abs=1e-6)

    student[0, 0] = -teacher[0, 0]  # distance 2 at one of image 0's two masked patches -> 1.0
    student[1, 3] = -teacher[1, 3]  # distance 2 at image 1's only masked patch -> 2.0
    assert masked_patch_distance(student, teacher, masks).item() == pytest.approx((1.0 + 2.0) / 2, abs=1e-6)


def test_masked_patch_distance_is_zero_without_masks():
    student, teacher = torch.randn(2, 4, 8), torch.randn(2, 4, 8)
    no_masks = torch.zeros(2, 4, dtype=torch.bool)
    assert masked_patch_distance(student, teacher, no_masks).item() == 0.0


def test_anchor_distance_adds_cls_and_patch_distances():
    out = {"x_norm_clstoken": torch.randn(2, 8), "x_norm_patchtokens": torch.randn(2, 4, 8)}
    flipped = {k: -v for k, v in out.items()}
    assert anchor_distance(out, out).item() == pytest.approx(0.0, abs=1e-6)
    assert anchor_distance(out, flipped).item() == pytest.approx(4.0, abs=1e-6)


def test_koleo_is_lower_for_spread_out_features():
    torch.manual_seed(0)
    spread = torch.randn(8, 16)
    bunched = torch.randn(1, 16) + 0.01 * torch.randn(8, 16)
    assert koleo_loss(spread) < koleo_loss(bunched)


def test_objective_imports_without_loading_a_backbone_first():
    code = "from finetuning.objective import koleo_loss, sample_patch_masks; print('ok')"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip().endswith("ok"), out.stderr


# ---- teacher update ----


def test_ema_update_moves_only_the_teacher_adapters(models):
    student, teacher, _ = models
    with torch.no_grad():
        for p in student.parameters():
            if p.requires_grad:
                p.add_(1.0)
    student_before = {k: v.clone() for k, v in student.state_dict().items()}
    teacher_before = {k: v.clone() for k, v in teacher.state_dict().items()}

    ema_update(teacher, student, momentum=0.9)

    for name, value in teacher.state_dict().items():
        if is_adapter(name):
            expected = 0.9 * teacher_before[name] + 0.1 * student_before[name]
            assert torch.allclose(value, expected, atol=1e-6), name
        else:
            assert torch.equal(value, teacher_before[name]), name
    for name, value in student.state_dict().items():
        assert torch.equal(value, student_before[name]), name


def test_ema_update_with_momentum_one_changes_nothing(models):
    student, teacher, _ = models
    with torch.no_grad():
        student.patch_embed.extra.weight.add_(1.0)
    before = {k: v.clone() for k, v in teacher.state_dict().items()}

    ema_update(teacher, student, momentum=1.0)

    assert all(torch.equal(v, before[k]) for k, v in teacher.state_dict().items())


# ---- the combined loss ----


def test_without_masks_everything_but_koleo_is_zero_at_step0(models):
    student, teacher, reference = models
    x = torch.randn(4, 3 + N_EXTRA, 64, 64)

    out = compute_loss(student, teacher, reference, x, masks=None)

    assert set(out) == {"loss", "cls", "patch", "koleo", "anchor"}
    assert out["cls"].item() == pytest.approx(0.0, abs=1e-6)
    assert out["patch"].item() == 0.0
    assert out["anchor"].item() == pytest.approx(0.0, abs=1e-6)
    assert torch.isfinite(out["koleo"])
    assert out["loss"].item() == pytest.approx(0.1 * out["koleo"].item(), abs=1e-5)


def test_with_masks_the_patch_term_is_positive_and_the_anchor_stays_zero(models):
    torch.manual_seed(0)
    student, teacher, reference = models
    x = torch.randn(4, 3 + N_EXTRA, 64, 64)
    masks = sample_patch_masks(batch=4, grid=(4, 4))

    out = compute_loss(student, teacher, reference, x, masks, cls_weight=2.0, patch_weight=3.0, koleo_weight=0.5, anchor_weight=4.0)

    assert out["patch"].item() > 0
    assert out["anchor"].item() == pytest.approx(0.0, abs=1e-6)
    weighted = 2.0 * out["cls"] + 3.0 * out["patch"] + 0.5 * out["koleo"] + 4.0 * out["anchor"]
    assert out["loss"].item() == pytest.approx(weighted.item(), abs=1e-5)


def test_gradients_reach_only_the_student_adapters(models):
    torch.manual_seed(0)
    student, teacher, reference = models
    x = torch.randn(4, 3 + N_EXTRA, 64, 64)

    compute_loss(student, teacher, reference, x, sample_patch_masks(batch=4, grid=(4, 4)))["loss"].backward()

    for name, p in student.named_parameters():
        assert (p.grad is not None) == is_adapter(name), name
    assert torch.count_nonzero(student.patch_embed.extra.weight.grad) > 0
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is None for p in reference.parameters())


def test_a_few_steps_on_a_fixed_batch_lower_the_loss(models):
    torch.manual_seed(0)
    student, teacher, reference = models
    x = torch.randn(4, 3 + N_EXTRA, 64, 64)
    masks = sample_patch_masks(batch=4, grid=(4, 4))
    optimiser = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=1e-3)

    losses = []
    for _ in range(20):
        out = compute_loss(student, teacher, reference, x, masks)
        losses.append(out["loss"].item())
        optimiser.zero_grad()
        out["loss"].backward()
        optimiser.step()
        ema_update(teacher, student, momentum=0.994)

    assert losses[-1] < losses[0]
```
