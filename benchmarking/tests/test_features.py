import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from benchmarking.features import cached_extract, extract_split, load_features, load_or_compute_stats

ROOT = Path(__file__).resolve().parents[2]


class TinyImages(Dataset):
    """5 random 3x32x32 images with labels 0..4, as GeoBenchRGB would return them."""

    def __init__(self, n=5):
        g = torch.Generator().manual_seed(0)
        self.x = torch.rand(n, 3, 32, 32, generator=g)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], i


def test_extract_split_shapes_and_dtypes(tiny_backbone):
    feats = extract_split(tiny_backbone, TinyImages(), batch_size=2, device="cpu")
    assert feats["cls"].shape == (5, 384) and feats["cls"].dtype == np.float32
    assert feats["patch_mean"].shape == (5, 384) and feats["patch_mean"].dtype == np.float32
    np.testing.assert_array_equal(feats["labels"], np.arange(5))
    assert feats["labels"].dtype == np.int64


def test_extract_split_is_deterministic_and_batch_size_independent(tiny_backbone):
    a = extract_split(tiny_backbone, TinyImages(), batch_size=2, device="cpu")
    b = extract_split(tiny_backbone, TinyImages(), batch_size=5, device="cpu")
    np.testing.assert_allclose(a["cls"], b["cls"], atol=1e-5)
    np.testing.assert_allclose(a["patch_mean"], b["patch_mean"], atol=1e-5)


def test_cached_extract_writes_npz_then_reuses_it(tiny_backbone, tmp_path):
    path = tmp_path / "m-fake" / "train.npz"
    calls = []

    def get_model():
        calls.append(1)
        return tiny_backbone

    first = cached_extract(path, get_model, TinyImages(), batch_size=2, device="cpu")
    assert path.is_file() and len(calls) == 1
    assert set(load_features(path)) == {"cls", "patch_mean", "labels"}

    second = cached_extract(path, get_model, TinyImages(), batch_size=2, device="cpu")
    assert len(calls) == 1  # model not built again
    np.testing.assert_array_equal(first["cls"], second["cls"])


def test_load_or_compute_stats_caches_json(tmp_path):
    path = tmp_path / "stats.json"
    calls = []

    def images():
        calls.append(1)
        return [np.stack([np.full((2, 2), float(v + c)) for c in range(3)]) for v in range(101)]

    lo, hi = load_or_compute_stats(path, images)
    lo2, hi2 = load_or_compute_stats(path, images)
    assert len(calls) == 1
    np.testing.assert_allclose(lo, lo2)
    np.testing.assert_allclose(hi, hi2)
    saved = json.loads(path.read_text())
    assert set(saved) >= {"lo", "hi", "low_percentile", "high_percentile"}


def test_extract_features_cli_help():
    out = subprocess.run(
        [sys.executable, "benchmarking/scripts/extract_features.py", "--help"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    for flag in ("--task", "--weights", "--device", "--batch-size", "--out"):
        assert flag in out.stdout


def test_extract_features_main_end_to_end_on_fake_task(tmp_path, monkeypatch):
    import importlib.util

    from benchmarking.tests.test_data import FakeGeobenchDataset, make_s2_sample

    spec = importlib.util.spec_from_file_location("extract_features", ROOT / "benchmarking" / "scripts" / "extract_features.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    sizes = {"train": 4, "valid": 2, "test": 3}

    class FakeTask:
        dataset_name = "m-fake"

        def get_dataset(self, split):
            return FakeGeobenchDataset(
                [make_s2_sample(label=i % 2, values=list(range(i, i + 13))) for i in range(sizes[split])]
            )

    monkeypatch.setattr(script, "find_task", lambda *a: FakeTask())
    script.main(["--task", "m-fake", "--model", "dinov3_vits16", "--device", "cpu",
                 "--size", "32", "--batch-size", "2", "--out", str(tmp_path)])

    assert (tmp_path / "m-fake" / "stats.json").is_file()
    for split, n in sizes.items():
        feats = load_features(tmp_path / "m-fake" / "dinov3_vits16-random-size32" / f"{split}.npz")
        assert feats["cls"].shape == (n, 384)
        np.testing.assert_array_equal(feats["labels"], np.arange(n) % 2)


# ---- finetuned models (--adapter) and the fixed-scale RGB baseline (--fixed-rgb) ----


def load_extract_script():
    import importlib.util

    path = ROOT / "benchmarking" / "scripts" / "extract_features.py"
    spec = importlib.util.spec_from_file_location("extract_features", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def make_run(tmp_path, lora_blocks=2, patch_size=None):
    """A finished training run of the tiny model, written the way train.py writes it, and the two models in it."""
    import copy

    from finetuning.model import build_model, trainable_state_dict
    from misc.backbone import load_backbone

    torch.manual_seed(0)
    student = build_model(
        load_backbone("dinov3_vits16"), n_extra=9, lora_blocks=range(lora_blocks), patch_size=patch_size
    )
    teacher = copy.deepcopy(student)
    with torch.no_grad():  # stand-in for training: different values in the student and in the teacher
        for model in (student, teacher):
            for p in model.parameters():
                if p.requires_grad:
                    p.normal_(std=0.05)

    run = tmp_path / "run_a"
    run.mkdir()
    band_stats = {"sentinel2_l2a": {"mean": [2000.0] * 13, "std": [1000.0] * 13}}
    (tmp_path / "data_fake_band_stats.json").write_text(json.dumps(band_stats))
    config = {"model": "dinov3_vits16", "weights": None, "seed": 0, "rank": 16, "alpha": 16.0,
              "lora_blocks": lora_blocks, "train_rgb": False, "data": str(tmp_path)}
    if patch_size is not None:  # a run from before --patch-size existed has no such setting
        config["patch_size"] = patch_size
    (run / "config.json").write_text(json.dumps(config))
    checkpoint = {"student": trainable_state_dict(student), "teacher": trainable_state_dict(teacher), "step": 7}
    torch.save(checkpoint, run / "checkpoint.pt")
    return run, student, teacher


def test_load_adapted_rebuilds_the_saved_teacher_or_student(tmp_path):
    script = load_extract_script()
    run, student, teacher = make_run(tmp_path)
    x = torch.randn(2, 12, 32, 32)

    for which, saved in (("teacher", teacher), ("student", student)):
        model, config, step = script.load_adapted(run, which)
        assert step == 7 and config["lora_blocks"] == 2
        assert not any(p.requires_grad for p in model.parameters())
        with torch.no_grad():
            want, got = saved.forward_features(x), model.forward_features(x)
        assert torch.equal(got["x_norm_clstoken"], want["x_norm_clstoken"]), which
        assert torch.equal(got["x_norm_patchtokens"], want["x_norm_patchtokens"]), which


def test_load_adapted_rebuilds_a_run_with_patch_size_8(tmp_path):
    script = load_extract_script()
    run, _, teacher = make_run(tmp_path, patch_size=8)
    x = torch.randn(2, 12, 32, 32)

    model, config, _ = script.load_adapted(run)

    assert config["patch_size"] == 8 and model.patch_size == 8
    with torch.no_grad():
        want, got = teacher.forward_features(x), model.forward_features(x)
    assert got["x_norm_patchtokens"].shape == (2, 4 * 4, 384)  # 32 px at patch 8
    assert torch.equal(got["x_norm_clstoken"], want["x_norm_clstoken"])
    assert torch.equal(got["x_norm_patchtokens"], want["x_norm_patchtokens"])


def test_load_adapted_rejects_settings_that_do_not_match_the_checkpoint(tmp_path):
    import pytest

    script = load_extract_script()
    run, _, _ = make_run(tmp_path)
    config = json.loads((run / "config.json").read_text())
    (run / "config.json").write_text(json.dumps({**config, "lora_blocks": 1}))

    with pytest.raises(ValueError, match="unexpected"):
        script.load_adapted(run)


def fake_eurosat_task(sizes):
    from benchmarking.tests.test_data import FakeGeobenchDataset, make_s2_sample

    class FakeTask:
        dataset_name = "m-eurosat"

        def get_dataset(self, split):
            return FakeGeobenchDataset(
                [make_s2_sample(label=i % 2, values=[500 * (i + k) for k in range(13)]) for i in range(sizes[split])]
            )

    return FakeTask()


def test_adapter_features_use_all_bands_and_are_named_after_run_model_and_step(tmp_path, monkeypatch):
    script = load_extract_script()
    run, _, teacher = make_run(tmp_path)
    sizes = {"train": 4, "valid": 2, "test": 3}
    monkeypatch.setattr(script, "find_task", lambda *a: fake_eurosat_task(sizes))
    out = tmp_path / "features"
    common = ["--task", "m-eurosat", "--device", "cpu", "--size", "32", "--batch-size", "2", "--out", str(out)]

    script.main([*common, "--adapter", str(run)])
    script.main([*common, "--adapter", str(run), "--which", "student"])

    for split, n in sizes.items():
        feats = load_features(out / "m-eurosat" / "run_a-teacher-step7-size32" / f"{split}.npz")
        assert feats["cls"].shape == (n, 384)
        np.testing.assert_array_equal(feats["labels"], np.arange(n) % 2)
    assert not (out / "m-eurosat" / "stats.json").exists()  # no percentile scaling on this path

    # The features are the teacher's on the 12-band image, and they differ from the student's.
    from benchmarking.data_s2 import GeoBenchS2
    from finetuning.data import extra_band_stats

    dataset = GeoBenchS2(fake_eurosat_task(sizes).get_dataset("test"), "m-eurosat", *extra_band_stats(tmp_path), size=32)
    with torch.no_grad():
        want = teacher.forward_features(torch.stack([dataset[i][0] for i in range(3)]))["x_norm_clstoken"]
    teacher_feats = load_features(out / "m-eurosat" / "run_a-teacher-step7-size32" / "test.npz")
    student_feats = load_features(out / "m-eurosat" / "run_a-student-step7-size32" / "test.npz")
    np.testing.assert_allclose(teacher_feats["cls"], want.numpy(), atol=1e-5)
    assert not np.allclose(teacher_feats["cls"], student_feats["cls"], atol=1e-5)


def test_adapter_on_rgb_only_sees_zero_extra_bands_and_gets_its_own_folder(tmp_path, monkeypatch):
    import pytest

    script = load_extract_script()
    run, _, teacher = make_run(tmp_path)
    sizes = {"train": 4, "valid": 2, "test": 3}
    monkeypatch.setattr(script, "find_task", lambda *a: fake_eurosat_task(sizes))
    out = tmp_path / "features"
    common = ["--task", "m-eurosat", "--device", "cpu", "--size", "32", "--batch-size", "2", "--out", str(out)]
    script.main([*common, "--adapter", str(run)])
    script.main([*common, "--adapter", str(run), "--adapter-bands", "rgb"])

    from benchmarking.data_s2 import GeoBenchS2
    from finetuning.data import extra_band_stats

    dataset = GeoBenchS2(fake_eurosat_task(sizes).get_dataset("test"), "m-eurosat", *extra_band_stats(tmp_path), size=32)
    x = torch.stack([dataset[i][0] for i in range(3)])
    x[:, 3:] = 0
    with torch.no_grad():
        want = teacher.forward_features(x)["x_norm_clstoken"]
    rgb = load_features(out / "m-eurosat" / "run_a-teacher-step7-rgbonly-size32" / "test.npz")
    every = load_features(out / "m-eurosat" / "run_a-teacher-step7-size32" / "test.npz")
    np.testing.assert_allclose(rgb["cls"], want.numpy(), atol=1e-5)
    np.testing.assert_array_equal(rgb["labels"], every["labels"])
    assert not np.allclose(rgb["cls"], every["cls"], atol=1e-5)

    with pytest.raises(SystemExit):
        script.parse_args(["--task", "m-eurosat", "--fixed-rgb", "--adapter-bands", "rgb"])


def test_fixed_rgb_runs_the_plain_backbone_on_the_finetuning_rgb(tmp_path, monkeypatch):
    import pytest

    script = load_extract_script()
    run, _, _ = make_run(tmp_path)  # only for the band statistics file in tmp_path
    sizes = {"train": 4, "valid": 2, "test": 3}
    monkeypatch.setattr(script, "find_task", lambda *a: fake_eurosat_task(sizes))
    out = tmp_path / "features"

    script.main(["--task", "m-eurosat", "--model", "dinov3_vits16", "--device", "cpu", "--size", "32",
                 "--batch-size", "2", "--out", str(out), "--fixed-rgb", "--mmearth", str(tmp_path)])

    feats = load_features(out / "m-eurosat" / "dinov3_vits16-random-fixedrgb-size32" / "test.npz")
    assert feats["cls"].shape == (3, 384)
    with pytest.raises(SystemExit):
        script.parse_args(["--task", "m-eurosat", "--adapter", str(run), "--fixed-rgb"])
    with pytest.raises(SystemExit):
        script.parse_args(["--task", "m-eurosat", "--adapter", str(run), "--weights", "w.pth"])


def test_norm_imagenet_gets_its_own_feature_folder_and_only_works_with_fixed_rgb(tmp_path, monkeypatch):
    import pytest

    script = load_extract_script()
    run, _, _ = make_run(tmp_path)  # only for the band statistics file in tmp_path
    sizes = {"train": 4, "valid": 2, "test": 3}
    monkeypatch.setattr(script, "find_task", lambda *a: fake_eurosat_task(sizes))
    out = tmp_path / "features"
    common = ["--task", "m-eurosat", "--model", "dinov3_vits16", "--device", "cpu", "--size", "32",
              "--batch-size", "2", "--out", str(out), "--fixed-rgb", "--mmearth", str(tmp_path)]

    torch.manual_seed(0)  # the same random backbone for both runs
    script.main(common)
    torch.manual_seed(0)
    script.main([*common, "--norm", "imagenet"])

    sat = load_features(out / "m-eurosat" / "dinov3_vits16-random-fixedrgb-size32" / "test.npz")
    imagenet = load_features(out / "m-eurosat" / "dinov3_vits16-random-fixedrgb-imagenetnorm-size32" / "test.npz")
    assert imagenet["cls"].shape == (3, 384)
    assert not np.allclose(sat["cls"], imagenet["cls"], atol=1e-5)  # the input really was normalised differently

    assert script.parse_args(["--task", "m-eurosat", "--fixed-rgb"]).norm == "sat"
    with pytest.raises(SystemExit):
        script.parse_args(["--task", "m-eurosat", "--norm", "imagenet"])  # not on the percentile-scaled path
    with pytest.raises(SystemExit):
        script.parse_args(["--task", "m-eurosat", "--adapter", str(run), "--norm", "imagenet"])


def test_adapter_features_use_the_norm_the_run_was_trained_with(tmp_path, monkeypatch):
    from benchmarking.data import IMAGENET_MEAN, IMAGENET_STD, SAT_MEAN, SAT_STD
    from benchmarking.data_s2 import GeoBenchS2
    from finetuning.data import extra_band_stats

    script = load_extract_script()
    run, _, teacher = make_run(tmp_path)
    config = json.loads((run / "config.json").read_text())
    assert "norm" not in config  # a run from before train.py had --norm
    sizes = {"train": 4, "valid": 2, "test": 3}
    monkeypatch.setattr(script, "find_task", lambda *a: fake_eurosat_task(sizes))

    for saved, mean, std in (({}, SAT_MEAN, SAT_STD), ({"norm": "imagenet"}, IMAGENET_MEAN, IMAGENET_STD)):
        (run / "config.json").write_text(json.dumps({**config, **saved}))
        out = tmp_path / f"features-{len(saved)}"
        script.main(["--task", "m-eurosat", "--device", "cpu", "--size", "32", "--out", str(out), "--adapter", str(run)])

        dataset = GeoBenchS2(fake_eurosat_task(sizes).get_dataset("test"), "m-eurosat", *extra_band_stats(tmp_path),
                             size=32, rgb_mean=mean, rgb_std=std)
        with torch.no_grad():
            want = teacher.forward_features(torch.stack([dataset[i][0] for i in range(3)]))["x_norm_patchtokens"].mean(dim=1)
        got = load_features(out / "m-eurosat" / "run_a-teacher-step7-size32" / "test.npz")
        # The patch mean: the CLS token of the tiny random model hardly reacts to the image.
        np.testing.assert_allclose(got["patch_mean"], want.numpy(), atol=1e-4)


# ---- input size and windows (pixel-scale sweep) ----


def test_extract_split_with_a_window_of_the_image_size_changes_nothing(tiny_backbone):
    plain = extract_split(tiny_backbone, TinyImages(), batch_size=2, device="cpu")
    windowed = extract_split(tiny_backbone, TinyImages(), batch_size=2, device="cpu", window=32)
    np.testing.assert_allclose(windowed["cls"], plain["cls"], atol=1e-5)
    np.testing.assert_allclose(windowed["patch_mean"], plain["patch_mean"], atol=1e-5)


def test_extract_split_with_windows_averages_the_features_of_each_images_windows(tiny_backbone):
    import pytest

    from misc.backbone import extract

    images = TinyImages()
    feats = extract_split(tiny_backbone, images, batch_size=2, device="cpu", window=16)

    assert feats["cls"].shape == (5, 384)
    np.testing.assert_array_equal(feats["labels"], np.arange(5))
    for i in (0, 4):  # the four 16 px quadrants of one image, extracted one by one
        quadrants = torch.stack([images.x[i][:, r : r + 16, c : c + 16] for r in (0, 16) for c in (0, 16)])
        want = extract(tiny_backbone, quadrants)
        np.testing.assert_allclose(feats["cls"][i], want["cls"].mean(dim=0).numpy(), atol=1e-5)
        np.testing.assert_allclose(feats["patch_mean"][i], want["patch_mean"].mean(dim=0).numpy(), atol=1e-5)

    with pytest.raises(ValueError, match="window"):
        extract_split(tiny_backbone, images, batch_size=2, device="cpu", window=24)  # 32 is not a multiple of 24


def test_size_and_window_are_in_the_feature_folder_name_except_at_the_default_size(tmp_path, monkeypatch):
    import pytest

    script = load_extract_script()
    run, _, _ = make_run(tmp_path)  # only for the band statistics file in tmp_path
    sizes = {"train": 4, "valid": 2, "test": 3}
    monkeypatch.setattr(script, "find_task", lambda *a: fake_eurosat_task(sizes))
    out = tmp_path / "features"
    common = ["--task", "m-eurosat", "--model", "dinov3_vits16", "--device", "cpu", "--batch-size", "2",
              "--out", str(out), "--fixed-rgb", "--mmearth", str(tmp_path)]

    torch.manual_seed(0)  # the same random backbone for both runs
    script.main([*common, "--size", "64"])
    torch.manual_seed(0)
    script.main([*common, "--size", "64", "--window", "32"])

    whole = load_features(out / "m-eurosat" / "dinov3_vits16-random-fixedrgb-size64" / "test.npz")
    windows = load_features(out / "m-eurosat" / "dinov3_vits16-random-fixedrgb-size64-win32" / "test.npz")
    assert whole["cls"].shape == windows["cls"].shape == (3, 384)
    assert not np.allclose(whole["cls"], windows["cls"], atol=1e-5)

    # At the default size the folder keeps the name it always had.
    assert script.size_suffix(script.parse_args(["--task", "m-eurosat"])) == ""
    assert script.size_suffix(script.parse_args(["--task", "m-eurosat", "--size", "224"])) == ""
    assert script.size_suffix(script.parse_args(["--task", "m-eurosat", "--window", "112"])) == "-win112"

    with pytest.raises(SystemExit):
        script.parse_args(["--task", "m-eurosat", "--size", "64", "--window", "24"])  # not a multiple of 16
    with pytest.raises(SystemExit):
        script.parse_args(["--task", "m-eurosat", "--size", "64", "--window", "48"])  # does not divide the size


# ---- a second model: Panopticon (--panopticon) ----


def test_extract_split_can_use_another_extract_function(tiny_backbone):
    calls = []

    def half_width(model, images):
        calls.append(len(images))
        return {"cls": images.mean(dim=(2, 3)), "patch_mean": images.amax(dim=(2, 3))}

    images = TinyImages()
    feats = extract_split(tiny_backbone, images, batch_size=2, device="cpu", extract_fn=half_width)

    assert calls == [2, 2, 1]
    np.testing.assert_allclose(feats["cls"], images.x.mean(dim=(2, 3)).numpy(), atol=1e-6)
    np.testing.assert_allclose(feats["patch_mean"], images.x.amax(dim=(2, 3)).numpy(), atol=1e-6)
    np.testing.assert_array_equal(feats["labels"], np.arange(5))


def test_panopticon_features_use_the_tasks_bands_and_their_own_folder(tmp_path, monkeypatch):
    from benchmarking.panopticon import S2_WAVELENGTHS_NM, task_bands
    from benchmarking.tests.test_panopticon import FakePanopticon

    script = load_extract_script()
    sizes = {"train": 4, "valid": 2, "test": 3}
    monkeypatch.setattr(script, "find_task", lambda *a: fake_eurosat_task(sizes))
    loaded = []

    def fake_load(device):
        loaded.append(FakePanopticon())
        return loaded[-1]

    monkeypatch.setattr(script, "load_panopticon", fake_load)
    out = tmp_path / "features"
    argv = ["--task", "m-eurosat", "--panopticon", "--device", "cpu", "--size", "28", "--batch-size", "2",
            "--out", str(out)]

    script.main(argv)

    folder = out / "m-eurosat" / "panopticon_vitb14-allbands-size28"
    for split, n in sizes.items():
        feats = load_features(folder / f"{split}.npz")
        assert feats["cls"].shape == (n, 6) and feats["patch_mean"].shape == (n, 6)
        np.testing.assert_array_equal(feats["labels"], np.arange(n) % 2)
    assert (out / "m-eurosat" / "panopticon_band_stats.json").is_file()
    assert len(loaded) == 1  # one model for the three splits
    # The model saw the task's 12 bands at 28 px, with their wavelengths.
    sent = loaded[0].seen[0]
    assert sent["imgs"].shape == (2, 12, 28, 28)
    np.testing.assert_allclose(sent["chn_ids"][0], [S2_WAVELENGTHS_NM[b] for b in task_bands("m-eurosat")], rtol=1e-6)
    # The fake CLS token is the sum of the wavelengths: the same for every tile.
    np.testing.assert_allclose(feats["cls"][:, 0], sent["chn_ids"][0].sum().item(), rtol=1e-6)

    script.main(argv)  # everything is cached: the model is not loaded again
    assert len(loaded) == 1


def test_panopticon_folder_name_and_the_options_it_cannot_be_combined_with(tmp_path):
    import pytest

    script = load_extract_script()
    assert script.panopticon_tag(script.parse_args(["--task", "m-eurosat", "--panopticon"])) == "panopticon_vitb14-allbands"
    assert script.parse_args(["--task", "benv2", "--panopticon"]).panopticon  # a GEO-Bench-2 task is allowed

    for extra in (["--adapter", str(tmp_path)], ["--fixed-rgb"], ["--weights", "w.pth"], ["--window", "112"],
                  ["--size", "32"]):  # 32 is not a multiple of Panopticon's 14 px patches
        with pytest.raises(SystemExit):
            script.parse_args(["--task", "m-eurosat", "--panopticon", *extra])
    with pytest.raises(SystemExit):
        script.parse_args(["--task", "m-nz-cattle", "--panopticon"])  # not a task with a known band layout


# ---- a convolutional model: ResNet-50, one feature folder per stage (--resnet50) ----


def test_extract_split_returns_whatever_features_the_extract_function_names(tiny_backbone):
    images = TinyImages()
    feats = extract_split(
        tiny_backbone, images, batch_size=2, extract_fn=lambda model, x: {"early": x.mean(dim=(2, 3)), "late": x.amax(dim=(2, 3))}
    )
    assert set(feats) == {"early", "late", "labels"}
    np.testing.assert_allclose(feats["early"], images.x.mean(dim=(2, 3)).numpy(), atol=1e-6)
    assert feats["late"].dtype == np.float32 and feats["labels"].tolist() == [0, 1, 2, 3, 4]


def test_resnet50_writes_one_folder_per_feature_set_and_loads_the_model_once(tmp_path, monkeypatch):
    from benchmarking.resnet import build_resnet50

    script = load_extract_script()
    sizes = {"train": 4, "valid": 2, "test": 3}
    monkeypatch.setattr(script, "find_task", lambda *a: fake_eurosat_task(sizes))
    loaded = []

    def fake_load(weights, device):
        loaded.append(weights)
        return build_resnet50().eval()

    monkeypatch.setattr(script, "load_resnet50", fake_load)
    argv = ["--task", "m-eurosat", "--resnet50", "--device", "cpu", "--size", "32", "--batch-size", "2", "--out", str(tmp_path)]
    script.main(argv)

    def read(name, split):
        return load_features(tmp_path / "m-eurosat" / f"resnet50_ssl4eo_dino-allbands-size32-{name}" / f"{split}.npz")

    for split, n in sizes.items():
        for name, width in {"stage1": 256, "stage2": 512, "stage3": 1024, "stage4": 2048, "stage234": 3584}.items():
            feats = read(name, split)
            assert set(feats) == {"patch_mean", "labels"} and feats["patch_mean"].shape == (n, width)
            np.testing.assert_array_equal(feats["labels"], np.arange(n) % 2)
        joined = np.concatenate([read(f"stage{k}", split)["patch_mean"] for k in (2, 3, 4)], axis=1)
        np.testing.assert_array_equal(read("stage234", split)["patch_mean"], joined)
    assert len(loaded) == 1

    script.main(argv)  # everything is cached: the model is not loaded again
    assert len(loaded) == 1
    # One missing file: that split is extracted again.
    (tmp_path / "m-eurosat" / "resnet50_ssl4eo_dino-allbands-size32-stage3" / "test.npz").unlink()
    script.main(argv)
    assert len(loaded) == 2 and read("stage3", "test")["patch_mean"].shape == (3, 1024)


def test_resnet50_cannot_be_combined_with_another_model_and_needs_a_sentinel2_task(tmp_path):
    import pytest

    script = load_extract_script()
    assert script.parse_args(["--task", "benv2", "--resnet50"]).resnet50  # a GEO-Bench-2 task is allowed
    for extra in (["--adapter", str(tmp_path)], ["--fixed-rgb"], ["--panopticon"], ["--weights", "w.pth"], ["--window", "112"]):
        with pytest.raises(SystemExit):
            script.parse_args(["--task", "m-eurosat", "--resnet50", *extra])
    with pytest.raises(SystemExit):
        script.parse_args(["--task", "m-pv4ger", "--resnet50"])
