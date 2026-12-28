"""ResNet-50 pretrained with DINO on 13-band Sentinel-2 (SSL4EO-S12, arXiv 2211.07044), and the input it expects.

The model is torchvision's ResNet-50 with a 13-channel first layer, as in the authors' code
(github.com/zhu-xlab/SSL4EO-S12). Input: reflectance in 0..1, no mean/std. A band a task does not have is 0, as in
the authors' BigEarthNet and So2Sat evaluation.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.models import resnet50

from benchmarking.data_s2 import MULTILABEL_TASKS, S2_LAYOUTS
from finetuning.data import S2_REFLECTANCE_SCALE

RESNET_BANDS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12")
# Storage index of B10 (cirrus). S2_LAYOUTS leaves it out because no other model here uses it.
B10_INDEX = {"m-eurosat": 9}

STAGE_WIDTHS = {"stage1": 256, "stage2": 512, "stage3": 1024, "stage4": 2048}

# From https://huggingface.co/torchgeo/resnet50_sentinel2_all_dino (CC-BY-4.0); expected in weights/.
WEIGHTS_FILE = "resnet50_sentinel2_all_dino-d6c330e9.pth"


class GeoBenchS2Raw13(Dataset):
    """Wrap a geobench dataset (or a benchmarking.data_gb2 one) of one of the S2_LAYOUTS tasks.

    Returns (tensor (13, size, size) in RESNET_BANDS order, label). The label is an int, or for MULTILABEL_TASKS an
    int64 tensor of 0/1 per class.
    """

    def __init__(self, geobench_dataset, task: str, size: int = 224):
        if task not in S2_LAYOUTS:
            raise ValueError(f"No Sentinel-2 band layout for task {task!r}; known: {sorted(S2_LAYOUTS)}")
        self.ds = geobench_dataset
        self.scale, self.index = S2_LAYOUTS[task]
        if task in B10_INDEX:
            self.index = {**self.index, "B10": B10_INDEX[task]}
        self.multilabel = task in MULTILABEL_TASKS
        self.size = size

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int | torch.Tensor]:
        sample = self.ds[i]
        if self.multilabel:
            if not (isinstance(sample.label, np.ndarray) and sample.label.ndim == 1):
                raise TypeError(f"Expected a 0/1 label vector, got {type(sample.label).__name__}")
            label = torch.as_tensor(sample.label, dtype=torch.int64)
        elif isinstance(sample.label, (int, np.integer)):
            label = int(sample.label)
        else:
            raise TypeError(f"Expected an integer class label, got {type(sample.label).__name__}")

        height, width = np.asarray(sample.bands[0].data).shape
        x = np.zeros((len(RESNET_BANDS), height, width), dtype=np.float32)
        for channel, band in enumerate(RESNET_BANDS):
            if band in self.index:  # a band the task does not have stays zero
                values = np.asarray(sample.bands[self.index[band]].data, dtype=np.float32)
                x[channel] = values * self.scale / S2_REFLECTANCE_SCALE
        x = torch.from_numpy(x.clip(0.0, 1.0)).unsqueeze(0)
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False)
        return x[0], label


def build_resnet50() -> torch.nn.Module:
    """An untrained ResNet-50 for 13 bands. It has no classifier: its output is the pooled last stage."""
    model = resnet50(weights=None)
    model.conv1 = torch.nn.Conv2d(len(RESNET_BANDS), 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = torch.nn.Identity()
    return model


def load_resnet50(weights: Path, device: str = "cpu") -> torch.nn.Module:
    """The pretrained model, frozen. Every weight must be in the file, and nothing else but a classifier."""
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model = build_resnet50()
    model.load_state_dict({name: value for name, value in state.items() if not name.startswith("fc.")})
    return model.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def resnet_extract(model: torch.nn.Module, images: torch.Tensor) -> dict[str, torch.Tensor]:
    """The output of each of the four stages, averaged over the image: {"stage1": (B, 256), ... "stage4": (B, 2048)}."""
    x = model.maxpool(model.relu(model.bn1(model.conv1(images))))
    feats = {}
    for name, stage in zip(STAGE_WIDTHS, (model.layer1, model.layer2, model.layer3, model.layer4)):
        x = stage(x)
        feats[name] = x.mean(dim=(2, 3))
    return feats
