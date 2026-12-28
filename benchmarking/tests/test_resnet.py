import numpy as np
import pytest
import torch
from torchvision.models import resnet50

from benchmarking.data_s2 import S2_LAYOUTS
from benchmarking.resnet import (
    RESNET_BANDS, STAGE_WIDTHS, GeoBenchS2Raw13, build_resnet50, load_resnet50, resnet_extract,
)
from benchmarking.tests.test_data import FakeGeobenchDataset
from benchmarking.tests.test_data_s2 import make_sample


def item(task, values, size=8, **kwargs):
    return GeoBenchS2Raw13(FakeGeobenchDataset([make_sample(values, **kwargs)]), task, size=size)[0]


def by_band(x):
    """The value of each channel of a constant tile, by band name."""
    return dict(zip(RESNET_BANDS, x[:, 0, 0].tolist()))


def test_band_order_is_the_one_the_weights_were_trained_with():
    assert RESNET_BANDS == ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12")


def test_eurosat_has_all_13_bands_with_b8a_moved_from_the_end():
    x, label = item("m-eurosat", [1000 + 100 * k for k in range(13)])  # stored channel k holds 1000 + 100 k

    assert x.shape == (13, 8, 8) and x.dtype == torch.float32 and label == 3
    # B1..B8 at 0..7, B8A stored last (12), B9 at 8, B10 at 9, B11 and B12 at 10 and 11.
    stored_at = [0, 1, 2, 3, 4, 5, 6, 7, 12, 8, 9, 10, 11]
    np.testing.assert_allclose(x[:, 0, 0], [0.10 + 0.01 * k for k in stored_at], rtol=1e-5)


@pytest.mark.parametrize("task", ["m-bigearthnet", "benv2"])
def test_bigearthnet_has_every_band_but_b10_which_is_zero(task):
    x, _ = item(task, [1000 + 100 * k for k in range(12)], label=np.array([0, 1]))

    want = [0.10 + 0.01 * k for k in range(10)] + [0.0, 0.20, 0.21]
    np.testing.assert_allclose(x[:, 0, 0], want, rtol=1e-5)


def test_brick_kiln_misses_b6_b9_and_b10_and_skips_the_true_colour_channels():
    got = by_band(item("m-brick-kiln", [1000 + 100 * k for k in range(10)] + [255, 255, 255])[0])

    assert {band for band, value in got.items() if value == 0} == {"B6", "B9", "B10"}
    want = {"B1": 0.10, "B2": 0.11, "B3": 0.12, "B4": 0.13, "B5": 0.14, "B7": 0.15, "B8A": 0.16, "B8": 0.17, "B11": 0.18, "B12": 0.19}
    assert {band: got[band] for band in want} == pytest.approx(want, rel=1e-5)


def test_so2sat_skips_sentinel1_and_keeps_its_0_to_1_values():
    got = by_band(item("m-so2sat", [9.0] * 8 + [0.10 + 0.01 * k for k in range(10)])[0])

    assert {band for band, value in got.items() if value == 0} == {"B1", "B9", "B10"}
    want = {"B2": 0.10, "B3": 0.11, "B4": 0.12, "B5": 0.13, "B6": 0.14, "B7": 0.15, "B8": 0.16, "B8A": 0.17, "B11": 0.18, "B12": 0.19}
    assert {band: got[band] for band in want} == pytest.approx(want, rel=1e-5)


def test_values_are_clipped_to_0_1():
    x, _ = item("m-eurosat", [-50, 25000] + [5000] * 11)
    assert x[0].unique().tolist() == [0.0] and x[1].unique().tolist() == [1.0]
    assert x[2, 0, 0].item() == pytest.approx(0.5)


def test_tiles_are_resized_to_224_unless_another_size_is_given():
    samples = FakeGeobenchDataset([make_sample([1000] * 13)])
    assert GeoBenchS2Raw13(samples, "m-eurosat")[0][0].shape == (13, 224, 224)
    assert item("m-eurosat", [1000] * 13, size=32)[0].shape == (13, 32, 32)


def test_labels_pass_through_and_wrong_ones_are_rejected():
    _, label = item("m-bigearthnet", list(range(12)), label=np.array([0, 1, 1, 0]))
    assert label.dtype == torch.int64 and label.tolist() == [0, 1, 1, 0]
    with pytest.raises(TypeError, match="integer class label"):
        item("m-eurosat", [0] * 13, label=np.array([0, 1]))
    with pytest.raises(TypeError, match="0/1 label vector"):
        item("m-bigearthnet", [0] * 12, label=3)


def test_a_task_without_a_sentinel2_layout_is_rejected():
    assert "m-pv4ger" not in S2_LAYOUTS
    with pytest.raises(ValueError, match="m-pv4ger"):
        GeoBenchS2Raw13(FakeGeobenchDataset([]), "m-pv4ger")


# ---- the model ----


def test_the_stages_are_the_networks_own_and_the_last_one_is_its_pooled_output():
    torch.manual_seed(0)
    model = build_resnet50().eval()
    x = torch.rand(2, 13, 64, 64)
    feats = resnet_extract(model, x)

    assert {name: f.shape for name, f in feats.items()} == {name: (2, width) for name, width in STAGE_WIDTHS.items()}
    assert STAGE_WIDTHS == {"stage1": 256, "stage2": 512, "stage3": 1024, "stage4": 2048}
    with torch.inference_mode():
        torch.testing.assert_close(feats["stage4"], model(x))  # fc is the identity: the model returns its pooled output
        after_stage2 = model.layer2(model.layer1(model.maxpool(model.relu(model.bn1(model.conv1(x))))))
    torch.testing.assert_close(feats["stage2"], after_stage2.mean(dim=(2, 3)))


def published_state():
    """A state dict as the published file has it: 13 input bands, no classifier."""
    model = resnet50(weights=None)
    model.conv1 = torch.nn.Conv2d(13, 64, 7, stride=2, padding=3, bias=False)
    return {name: value for name, value in model.state_dict().items() if not name.startswith("fc.")}


def test_loading_gives_the_files_weights_frozen_and_in_eval_mode(tmp_path):
    state = published_state()
    torch.save(state, tmp_path / "w.pth")
    model = load_resnet50(tmp_path / "w.pth")

    assert not model.training and not any(p.requires_grad for p in model.parameters())
    loaded = model.state_dict()
    assert set(loaded) == set(state) and all(torch.equal(loaded[name], state[name]) for name in state)


def test_a_file_with_a_missing_unknown_or_rgb_weight_is_rejected(tmp_path):
    state = published_state()
    missing = {name: value for name, value in state.items() if name != "layer3.0.conv1.weight"}
    unknown = {**state, "head.weight": torch.zeros(1)}
    rgb = {**state, "conv1.weight": torch.zeros(64, 3, 7, 7)}
    for bad in (missing, unknown, rgb):
        torch.save(bad, tmp_path / "bad.pth")
        with pytest.raises(RuntimeError):
            load_resnet50(tmp_path / "bad.pth")


def test_a_classifier_in_the_file_is_ignored(tmp_path):
    torch.save({**published_state(), "fc.weight": torch.zeros(3, 2048), "fc.bias": torch.zeros(3)}, tmp_path / "w.pth")
    load_resnet50(tmp_path / "w.pth")
