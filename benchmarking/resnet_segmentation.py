"""Segmentation with the Sentinel-2 ResNet-50, its last stages finetuned, and a decoder that also gets an edge map.

The edge map holds one value per pixel, such as DINOv3's edge probability (benchmarking.edge_head). It is not turned into
regions: every step of the decoder gets it as one more channel and learns itself what to do with it. The weights of that channel
start at 0, so training starts from the same model whatever the edges are.
"""

import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from benchmarking.dataset_specs import IGNORE
from benchmarking.edge_head import EdgeTiles
from benchmarking.resnet import RESNET_BANDS

INPUT_SIZE = 256
TRAINED_STAGES = 3  # of the ResNet's four; the first layer and stage 1 stay frozen, torchvision's default for detection


# --- tiles ------------------------------------------------------------------


def flip_and_turn(x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The same random one of the 8 flips and quarter turns for the input (C, H, W) and the mask (H, W)."""
    turns, flip = torch.randint(4, ()).item(), torch.randint(2, ()).item()
    x, mask = (torch.rot90(t, turns, dims=(-2, -1)) for t in (x, mask))
    return (x.flip(-1), mask.flip(-1)) if flip else (x, mask)


class EdgeSegmentationTiles(Dataset):
    """Wrap a segmentation dataset that DATASETS describes.

    Returns (x (14, size, size), mask uint8 at the stored size, place). x holds the 13 RESNET_BANDS as reflectance in 0..1,
    a band the dataset lacks being 0, and then the edge map. edges: (N, H, W) in the dataset's order, or None for a
    channel of zeros.
    """

    def __init__(self, dataset, task: str, edges: np.ndarray | None, size: int = INPUT_SIZE, augment: bool = False):
        if edges is not None and len(edges) != len(dataset):
            raise ValueError(f"{len(edges)} edge maps for {len(dataset)} tiles")
        self.tiles, self.edges, self.augment = EdgeTiles(dataset, task, size=size, model="resnet50"), edges, augment

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        bands, _, mask, place = self.tiles[i]
        edge = torch.zeros(1, *bands.shape[1:])
        if self.edges is not None:
            stored = torch.from_numpy(np.asarray(self.edges[i], dtype=np.float32))[None, None]
            edge = F.interpolate(stored, size=bands.shape[1:], mode="bilinear", antialias=True, align_corners=False)[0]
        x = torch.cat([bands, edge])
        if self.augment:
            x, mask = flip_and_turn(x, mask)
        return x, mask, place


# --- model ------------------------------------------------------------------


def _convolutions(channels_in: int, channels_out: int) -> nn.Sequential:
    layers = []
    for channels in (channels_in, channels_out):
        layers += [nn.Conv2d(channels, channels_out, 3, padding=1, bias=False), nn.BatchNorm2d(channels_out), nn.ReLU()]
    return nn.Sequential(*layers)


def shrink_edges(edge: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """(B, 1, S, S) -> (B, 1, *size), the highest value of each cell: a mean would wash out edges of 1 or 2 pixels."""
    return F.adaptive_max_pool2d(edge, size)


class EdgeResNet(nn.Module):
    """The ResNet-50 with a U-Net decoder: from the last stage back up, joined with each earlier stage and the edge map.

    backbone: a 13-band ResNet-50 (benchmarking.resnet). It is copied. The last trained_stages (1 to 4) of the copy are trained,
    everything before them stays as it is, the running means of its batch norms included.
    """

    def __init__(self, backbone: nn.Module, n_classes: int, trained_stages: int = TRAINED_STAGES):
        super().__init__()
        if trained_stages not in (1, 2, 3, 4):
            raise ValueError(f"The ResNet has 4 stages, cannot train the last {trained_stages}")
        self.encoder = copy.deepcopy(backbone).requires_grad_(True)
        e = self.encoder
        self.frozen = (e.conv1, e.bn1, *(e.layer1, e.layer2, e.layer3)[: 4 - trained_stages])
        for part in self.frozen:
            part.requires_grad_(False)

        # Input: the output of the level below, the encoder's map of this size (stages 3, 2, 1 and the first layer), the edges.
        self.up = nn.ModuleList(
            _convolutions(below + skip + 1, out)
            for below, skip, out in ((2048, 1024, 256), (256, 512, 128), (128, 256, 64), (64, 64, 64))
        )
        with torch.no_grad():
            for block in self.up:
                block[0].weight[:, -1] = 0
        self.classify = nn.Conv2d(64, n_classes, 1)

    def train(self, mode: bool = True):
        super().train(mode)
        for part in self.frozen:
            part.eval()  # else its batch norms would still adapt
        return self

    def forward(self, x: torch.Tensor, size: int) -> torch.Tensor:
        """(B, 14, S, S) -> class scores (B, n_classes, size, size)"""
        x, edge = x[:, : len(RESNET_BANDS)], x[:, len(RESNET_BANDS) :]
        e = self.encoder
        maps = [e.relu(e.bn1(e.conv1(x)))]
        x = e.maxpool(maps[0])
        for stage in (e.layer1, e.layer2, e.layer3, e.layer4):
            x = stage(x)
            maps.append(x)
        x = maps.pop()
        for block in self.up:
            skip = maps.pop()
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip, shrink_edges(edge, skip.shape[-2:])], dim=1))
        return F.interpolate(self.classify(x), size=(size, size), mode="bilinear", align_corners=False)


# --- training ---------------------------------------------------------------


def masked_cross_entropy(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over the labelled pixels; 0, not NaN, for a batch without any."""
    total = F.cross_entropy(scores, mask.long(), ignore_index=IGNORE, reduction="sum")
    return total / (mask != IGNORE).sum().clamp_min(1)


def train_segmenter(
    backbone: nn.Module, tiles: Dataset, n_classes: int, lr: float, epochs: int, seed: int, device: str, batch: int = 16,
    workers: int = 4, trained_stages: int = TRAINED_STAGES,
) -> EdgeResNet:
    """Train the last stages and the decoder: pixel-wise cross-entropy, AdamW, cosine schedule. The seed sets the decoder's first weights, the
    order of the tiles and their flips and turns."""
    torch.manual_seed(seed)
    model = EdgeResNet(backbone, n_classes, trained_stages).to(device).train()
    loader = DataLoader(tiles, batch_size=batch, shuffle=True, num_workers=workers, persistent_workers=workers > 0)
    optimiser = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs * len(loader))
    for _ in range(epochs):
        for x, mask, _ in loader:
            mask = mask.to(device)
            loss = masked_cross_entropy(model(x.to(device), mask.shape[-1]), mask)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
    return model.eval()


@torch.inference_mode()
def predict_classes(model: EdgeResNet, tiles: Dataset, device: str, batch: int = 16, workers: int = 4) -> np.ndarray:
    """(N, H, W) uint8 class per pixel at the stored size, in the order of the tiles."""
    loader = DataLoader(tiles, batch_size=batch, num_workers=workers)
    return np.concatenate(
        [model(x.to(device), mask.shape[-1]).argmax(1).to(torch.uint8).cpu().numpy() for x, mask, _ in loader])
