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
    drop_extra_bands,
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


# ---- band dropout ----


def test_band_dropout_zeroes_whole_extra_bands_and_never_rgb():
    torch.manual_seed(0)
    x = torch.randn(16, 3 + N_EXTRA, 8, 8)
    dropped = drop_extra_bands(x, 0.5)

    assert torch.equal(dropped[:, :3], x[:, :3])
    is_zero = (dropped[:, 3:] == 0).flatten(2).all(dim=2)  # (16, 9): the band of that image is all zero
    is_kept = (dropped[:, 3:] == x[:, 3:]).flatten(2).all(dim=2)
    assert (is_zero ^ is_kept).all()  # every band is either dropped whole or kept whole
    assert is_zero.any() and is_kept.any()
    assert len({tuple(row.tolist()) for row in is_zero}) > 1  # images lose different bands


def test_band_dropout_of_zero_returns_the_input_and_of_one_drops_every_extra_band():
    x = torch.randn(4, 3 + N_EXTRA, 8, 8)

    assert drop_extra_bands(x, 0.0) is x
    dropped = drop_extra_bands(x, 1.0)
    assert torch.count_nonzero(dropped[:, 3:]) == 0
    assert torch.equal(dropped[:, :3], x[:, :3])
    assert torch.count_nonzero(x[:, 3:]) > 0  # the input itself is not changed


def test_band_dropout_drops_about_the_given_share():
    torch.manual_seed(0)
    x = torch.ones(2000, 3 + N_EXTRA, 1, 1)

    for probability in (0.25, 0.5):
        share = (drop_extra_bands(x, probability)[:, 3:] == 0).float().mean().item()
        assert share == pytest.approx(probability, abs=0.02)  # 18,000 draws


def test_band_dropout_depends_only_on_the_seed():
    x = torch.randn(8, 3 + N_EXTRA, 4, 4)
    torch.manual_seed(3)
    first = drop_extra_bands(x, 0.5)
    torch.manual_seed(3)
    again = drop_extra_bands(x, 0.5)
    other = drop_extra_bands(x, 0.5)

    assert torch.equal(first, again)
    assert not torch.equal(first, other)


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


# ---- band dropout and the anchor weight in compute_loss ----


def record_inputs(model, calls):
    """Make model.forward_features note the input of each call in `calls`."""
    original = model.forward_features

    def forward_features(x, masks=None):
        calls.append(x.detach().clone())
        return original(x, masks=masks)

    model.forward_features = forward_features


def open_layer_scales(*models_):
    """The randomly initialised test backbone has layer scales of 1e-5, so its blocks add almost
    nothing and the CLS token hardly reacts to the input. Set them to 1, as a trained model has them."""
    with torch.no_grad():
        for model in models_:
            for name, p in model.named_parameters():
                if name.endswith((".ls1.gamma", ".ls2.gamma")):
                    p.fill_(1.0)


def test_band_dropout_reaches_the_student_only(models):
    student, teacher, reference = models
    reference = copy.deepcopy(reference)  # the fixture's backbone is shared between tests
    seen = {"student": [], "teacher": [], "reference": []}
    for name, model in (("student", student), ("teacher", teacher), ("reference", reference)):
        record_inputs(model, seen[name])
    x = torch.randn(4, 3 + N_EXTRA, 64, 64)
    rgb_only = x.clone()
    rgb_only[:, 3:] = 0

    compute_loss(student, teacher, reference, x, None, band_dropout=1.0)

    assert len(seen["teacher"]) == 1 and torch.equal(seen["teacher"][0], x)  # all bands
    assert len(seen["reference"]) == 1 and torch.equal(seen["reference"][0], x[:, :3])
    assert len(seen["student"]) == 2  # the dropped view, then RGB only for the anchor
    assert torch.equal(seen["student"][0], rgb_only)  # a probability of 1 drops every extra band
    assert torch.equal(seen["student"][1], rgb_only)


def test_without_band_dropout_the_student_sees_all_bands(models):
    student, teacher, reference = models
    seen = []
    record_inputs(student, seen)
    x = torch.randn(4, 3 + N_EXTRA, 64, 64)

    compute_loss(student, teacher, reference, x, None)

    assert torch.equal(seen[0], x)


def test_band_dropout_makes_the_student_differ_from_the_teacher_once_the_bands_matter(models):
    student, teacher, reference = models
    open_layer_scales(student, teacher)
    with torch.no_grad():  # as after some training: the extra bands change the features of both
        student.patch_embed.extra.weight.normal_(std=0.02)
        teacher.patch_embed.extra.weight.copy_(student.patch_embed.extra.weight)
    x = torch.randn(4, 3 + N_EXTRA, 64, 64)

    same_view = compute_loss(student, teacher, reference, x, None)
    torch.manual_seed(0)
    dropped_view = compute_loss(student, teacher, reference, x, None, band_dropout=0.5)

    assert same_view["cls"].item() == pytest.approx(0.0, abs=1e-6)  # one view, no masks: nothing to learn from
    assert dropped_view["cls"].item() > 1e-4  # the student has to predict the all-band features
    assert dropped_view["anchor"].item() == pytest.approx(same_view["anchor"].item(), abs=1e-6)


def test_an_anchor_weight_of_zero_still_measures_the_anchor_but_without_gradient(models):
    student, teacher, reference = models
    reference = copy.deepcopy(reference)  # the fixture's backbone is shared between tests
    open_layer_scales(student, teacher, reference)
    with torch.no_grad():  # move the student away from plain DINOv3, so that the anchor is not zero
        for name, p in student.named_parameters():
            if ".lora_b." in name:
                p.normal_(std=0.02)
    x = torch.randn(4, 3 + N_EXTRA, 64, 64)

    weighted = compute_loss(student, teacher, reference, x, None, anchor_weight=1.0)
    unweighted = compute_loss(student, teacher, reference, x, None, anchor_weight=0.0)

    assert weighted["anchor"].item() > 1e-4 and weighted["anchor"].requires_grad
    assert unweighted["anchor"].item() == pytest.approx(weighted["anchor"].item(), abs=1e-6)
    assert not unweighted["anchor"].requires_grad
    assert unweighted["loss"].item() == pytest.approx((weighted["loss"] - weighted["anchor"]).item(), abs=1e-5)
    unweighted["loss"].backward()  # the rest of the loss still trains the student
    assert any(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in student.parameters())


def test_by_default_the_anchor_is_measured_but_not_part_of_the_loss(models):
    student, teacher, reference = models
    reference = copy.deepcopy(reference)  # the fixture's backbone is shared between tests
    open_layer_scales(student, teacher, reference)
    with torch.no_grad():  # move the student away from plain DINOv3, so that the anchor is not zero
        for name, p in student.named_parameters():
            if ".lora_b." in name:
                p.normal_(std=0.02)
    x = torch.randn(4, 3 + N_EXTRA, 64, 64)

    out = compute_loss(student, teacher, reference, x, None)

    assert out["anchor"].item() > 1e-4 and not out["anchor"].requires_grad
    assert out["loss"].item() == pytest.approx((out["cls"] + out["patch"] + 0.1 * out["koleo"]).item(), abs=1e-5)


# ---- a student with a smaller patch size than the reference ----


def test_a_patch_8_student_is_compared_with_the_reference_on_the_image_enlarged_2x(tiny_backbone):
    torch.manual_seed(0)
    reference = copy.deepcopy(tiny_backbone)  # the fixture's backbone is shared between tests
    student = build_model(copy.deepcopy(tiny_backbone), n_extra=N_EXTRA, patch_size=8)
    teacher = copy.deepcopy(student)
    seen = []
    record_inputs(reference, seen)
    x = torch.randn(4, 3 + N_EXTRA, 64, 64)
    masks = sample_patch_masks(batch=4, grid=(8, 8))  # 64 px at patch 8

    out = compute_loss(student, teacher, reference, x, masks, anchor_weight=1.0)

    assert len(seen) == 1 and seen[0].shape == (4, 3, 128, 128)
    assert torch.equal(seen[0][:, :, 0::2, 0::2], x[:, :3])  # every pixel repeated 2 x 2 times
    assert torch.equal(seen[0][:, :, 1::2, 1::2], x[:, :3])
    assert out["anchor"].item() == pytest.approx(0.0, abs=1e-5)  # step 0: the student is the reference
    assert out["patch"].item() > 0
    out["loss"].backward()
    assert torch.count_nonzero(student.patch_embed.extra.weight.grad) > 0
