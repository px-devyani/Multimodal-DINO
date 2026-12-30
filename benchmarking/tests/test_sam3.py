"""SAM 3's patch tokens, with a tiny randomly initialised encoder; no weights needed."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarking import sam3
from benchmarking.segmentation import SegmentationTiles
from benchmarking.tests.test_data import FakeGeobenchDataset
from benchmarking.tests.test_probes import load_script
from benchmarking.tests.test_segmentation import TASK, checker, make_tile


@pytest.fixture(scope="module")
def tiny_encoder():
    from transformers.models.sam3.configuration_sam3 import Sam3ViTConfig
    from transformers.models.sam3.modeling_sam3 import Sam3ViTModel

    torch.manual_seed(0)
    config = Sam3ViTConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, global_attn_indexes=[1])
    return Sam3ViTModel(config).eval()


class NumberedTokens(torch.nn.Module):
    """Stands in for the encoder: token i of the 72 x 72 is the number i, twice."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, images):
        tokens = torch.arange(72.0 * 72)[None, :, None].repeat(len(images), 1, 2)
        return SimpleNamespace(last_hidden_state=tokens)


def test_tokens_are_averaged_to_the_grid_row_by_row():
    tokens = sam3.sam3_tokens(NumberedTokens(), torch.zeros(2, 3, 1008, 1008), grid=8)

    assert tokens.shape == (2, 8, 8, 2)
    want = torch.arange(72.0 * 72).reshape(8, 9, 8, 9).mean(dim=(1, 3))  # 9 x 9 tokens per cell
    torch.testing.assert_close(tokens[1, ..., 0], want)


@pytest.mark.parametrize("grid", [16, 32])
def test_the_real_architecture_gives_the_asked_grid_also_if_72_is_no_multiple_of_it(tiny_encoder, grid):
    tokens = sam3.sam3_tokens(tiny_encoder, torch.rand(1, 3, 1008, 1008), grid)

    assert tokens.shape == (1, grid, grid, 32) and tokens.isfinite().all()


def test_the_input_is_rgb_from_minus_1_to_1():
    tiles = FakeGeobenchDataset([make_tile([checker()] * 13, np.ones((256, 256)))])
    x = SegmentationTiles(tiles, TASK, size=sam3.SAM3_SIZE, bands="fixedrgb",
                          rgb_mean=sam3.SAM3_MEAN, rgb_std=sam3.SAM3_STD)[0][0]

    assert x.shape == (3, 1008, 1008)
    assert x.min() == pytest.approx(-1, abs=1e-3) and x.max() == pytest.approx(1, abs=1e-3)


def test_the_loaded_encoder_is_frozen(tiny_encoder, monkeypatch):
    import transformers

    whole = SimpleNamespace(vision_encoder=SimpleNamespace(backbone=tiny_encoder))
    monkeypatch.setattr(transformers.Sam3Model, "from_pretrained", lambda *a, **k: whole)
    model = sam3.load_sam3_encoder("cpu")

    assert not model.training and not any(p.requires_grad for p in model.parameters())


def test_script_caches_sam3_tokens_at_both_scales(tmp_path, monkeypatch):
    script = load_script("diagnose_segmentation")
    tiles = FakeGeobenchDataset([make_tile([checker()] * 13, np.ones((256, 256)))])
    monkeypatch.setattr(script, "find_task", lambda *a: SimpleNamespace(get_dataset=lambda split: tiles))
    monkeypatch.setattr(script, "load_sam3_encoder", lambda device: NumberedTokens())
    common = ["--features", "sam3", "--device", "cpu", "--workers", "0", "--out", str(tmp_path)]
    script.main(common)
    script.main([*common, "--scale", "2"])

    folder = tmp_path / "segmentation" / TASK
    for tag, grid in (("sam3-fixedrgb-size1008-grid16", 16), ("sam3-fixedrgb-size1008-grid32", 32)):
        tokens = np.load(folder / tag / "test.npy")
        assert tokens.shape == (1, grid, grid, 2) and tokens.dtype == np.float16
    assert (folder / "labels" / "test.npz").is_file()
