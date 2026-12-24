import pytest
import torch

from misc.backbone import DEFAULT_DINOV3_REPO, default_device, extract, load_backbone


def test_default_repo_is_vendored_copy():
    assert (DEFAULT_DINOV3_REPO / "hubconf.py").is_file()
    assert DEFAULT_DINOV3_REPO.parent.name == "third_party"


def test_backbone_is_frozen_and_in_eval_mode(tiny_backbone):
    assert not tiny_backbone.training
    assert all(not p.requires_grad for p in tiny_backbone.parameters())


def test_extract_returns_cls_and_patch_mean(tiny_backbone):
    x = torch.rand(2, 3, 32, 32)
    feats = extract(tiny_backbone, x)
    assert set(feats) == {"cls", "patch_mean"}
    assert feats["cls"].shape == (2, 384)
    assert feats["patch_mean"].shape == (2, 384)
    assert torch.isfinite(feats["cls"]).all()


def test_extract_patch_mean_matches_mean_of_patch_tokens(tiny_backbone):
    x = torch.rand(1, 3, 32, 32)
    with torch.inference_mode():
        patches = tiny_backbone.forward_features(x)["x_norm_patchtokens"]
    assert torch.allclose(extract(tiny_backbone, x)["patch_mean"], patches.mean(dim=1))


def test_missing_weights_file_raises_clear_error():
    with pytest.raises(FileNotFoundError, match="nonexistent"):
        load_backbone("dinov3_vitl16", weights="/nonexistent/dinov3_vitl16-eadcf0ff.pth")


def test_vitl_weights_file_without_hash_in_name_raises_clear_error(tmp_path):
    # Upstream picks the SAT architecture variant from the "-eadcf0ff.pth" suffix,
    # so a renamed file must fail early with a helpful message.
    renamed = tmp_path / "my_sat_weights.pth"
    renamed.write_bytes(b"")
    with pytest.raises(ValueError, match="original file name"):
        load_backbone("dinov3_vitl16", weights=str(renamed))


@pytest.mark.parametrize("cuda, mps, expected", [
    (True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu"),
])
def test_default_device_prefers_cuda_then_mps_then_cpu(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)

    assert default_device() == expected


@pytest.mark.parametrize("name, required", [
    ("extract_features", ["--task", "m-eurosat"]),
    ("spectral_probe", ["--weights", "w.pth", "--adapter", "run"]),
])
def test_scripts_use_the_default_device_unless_told_otherwise(monkeypatch, name, required):
    from benchmarking.tests.test_probes import load_script

    script = load_script(name)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert script.parse_args(required).device == "cuda"
    assert script.parse_args([*required, "--device", "cpu"]).device == "cpu"


@pytest.mark.parametrize("name, required", [
    ("extract_features", ["--task", "m-eurosat"]),
    ("spectral_probe", ["--weights", "w.pth", "--adapter", "run"]),
])
def test_scripts_turn_off_reduced_precision_convolutions(monkeypatch, name, required):
    from benchmarking.tests.test_probes import load_script

    def stop(*args, **kwargs):
        raise SystemExit("far enough")

    script = load_script(name)
    monkeypatch.setattr(script, "find_task", stop)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)  # PyTorch's default; restored after the test

    with pytest.raises(SystemExit, match="far enough"):
        script.main(required)

    assert not torch.backends.cudnn.allow_tf32
