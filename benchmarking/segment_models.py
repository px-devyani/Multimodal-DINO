"""Three small models that name the crop of a segment, and one training loop for all of them.

- mean, stats:                small network on the mean of each band, or on its mean and spread.
- cnn:                        CNN on the masked crop, with the mask as an extra channel.
- transformer1, transformer2: 1 or 2 transformer layers over random pixels of the segment and a CLS token.
- dates:                      transformer2 on each date of the place, then a transformer layer over the dates.

The inputs come from segment_data.py and should be scaled first: SegmentDates for dates, SegmentInputs for the others.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from benchmarking.segment_data import MAX_DATES, SegmentDates, SegmentInputs, draw_pixels

KINDS = ("mean", "stats", "cnn", "transformer1", "transformer2")  # those that see one date
N_PIXELS = 256


# --- the models -------------------------------------------------------------


def masked_mean(maps: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """(B, D, h, w) and (B, 1, h, w) with 0 or 1 -> (B, D): the mean over the cells of the segment."""
    return (maps * mask).sum(dim=(2, 3)) / mask.sum(dim=(2, 3)).clamp(min=1)


class MaskedCNN(nn.Module):
    """Three convolutions. The last channel of the input is the mask of the segment."""

    def __init__(self, bands: int, n_classes: int, widths=(32, 64, 128)):
        super().__init__()
        sizes = (bands + 1, *widths)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
            for i, o in zip(sizes, sizes[1:])
        )
        self.head = nn.Linear(widths[-1], n_classes)

    def forward(self, crops):
        mask = crops[:, -1:]
        x = torch.cat([crops[:, :-1] * mask, mask], dim=1)
        for i, block in enumerate(self.blocks):
            if i > 0:
                x, mask = F.max_pool2d(x, 2), F.max_pool2d(mask, 2)
            x = block(x)
        return self.head(masked_mean(x, mask))


class PixelTransformer(nn.Module):
    """Each pixel is a token of its band values. It has no position, so the model sees which values occur, not where."""

    def __init__(self, bands: int, n_classes: int, depth: int, width: int = 64, heads: int = 4):
        super().__init__()
        self.embed = nn.Linear(bands, width)
        self.cls = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            width, heads, dim_feedforward=2 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.layers = nn.TransformerEncoder(layer, depth, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.head = nn.Linear(width, n_classes)

    def forward(self, pixels, padding):
        """pixels (B, N, C); padding (B, N) is True where a segment has no pixel."""
        x = torch.cat([self.cls.expand(len(pixels), -1, -1), self.embed(pixels)], dim=1)
        padding = F.pad(padding, (1, 0), value=False)
        return self.head(self.layers(x, src_key_padding_mask=padding)[:, 0])


class DateTransformer(nn.Module):
    """A PixelTransformer reads each date. Its CLS vectors, marked by their order in time, go through another layer."""

    def __init__(self, bands: int, n_classes: int, width: int = 64, heads: int = 4):
        super().__init__()
        self.each_date = PixelTransformer(bands, n_classes, depth=2, width=width, heads=heads)
        self.each_date.head = nn.Identity()  # its CLS vector, not scores
        # As large as the vectors it is added to. Much smaller, it takes long until the order of the dates is used.
        self.time = nn.Parameter(torch.randn(1, MAX_DATES, width))
        self.cls = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            width, heads, dim_feedforward=2 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.over_dates = nn.TransformerEncoder(layer, 1, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.head = nn.Linear(width, n_classes)

    def forward(self, pixels, padding):
        """pixels (B, T, N, C); padding (B, T, N) is True where there is no pixel. A date without pixels is missing."""
        missing = padding.all(dim=2)
        vectors = self.time.expand(len(pixels), -1, -1).clone()
        vectors[~missing] += self.each_date(pixels[~missing], padding[~missing])
        x = torch.cat([self.cls.expand(len(pixels), -1, -1), vectors], dim=1)
        return self.head(self.over_dates(x, src_key_padding_mask=F.pad(missing, (1, 0), value=False))[:, 0])


def build_model(kind: str, bands: int, n_classes: int) -> nn.Module:
    if kind in ("mean", "stats"):
        inputs = bands if kind == "mean" else 2 * bands
        return nn.Sequential(nn.Linear(inputs, 64), nn.ReLU(), nn.Linear(64, n_classes))
    if kind == "cnn":
        return MaskedCNN(bands, n_classes)
    if kind == "dates":
        return DateTransformer(bands, n_classes)
    return PixelTransformer(bands, n_classes, depth={"transformer1": 1, "transformer2": 2}[kind])


# --- training and predicting ------------------------------------------------


def flip_and_turn(crops: torch.Tensor, generator) -> torch.Tensor:
    """Each crop in one of its 8 flips and quarter turns."""
    for change in (lambda x: x.flip(3), lambda x: x.flip(2), lambda x: x.transpose(2, 3)):
        chosen = torch.rand(len(crops), generator=generator, device=crops.device) < 0.5
        crops = torch.where(chosen[:, None, None, None], change(crops), crops)
    return crops


def drop_dates(dates: torch.Tensor, generator) -> torch.Tensor:
    """(B, T) tile numbers -> the same with a random number of dates left, at least one; the others become -1.

    Most train places have fewer dates than valid and test places, so a model must cope with any number.
    """
    order = torch.rand(dates.shape, generator=generator, device=dates.device).masked_fill(dates < 0, -1)
    keep = (torch.rand(len(dates), generator=generator, device=dates.device) * (dates >= 0).sum(1)).long() + 1
    rank = order.argsort(dim=1, descending=True).argsort(dim=1)
    return dates.masked_fill(rank >= keep[:, None], -1)


class Batches:
    """What one kind of model gets to see of the segments, kept on the device."""

    def __init__(self, kind: str, inputs: SegmentInputs | SegmentDates, device: str):
        self.kind = kind
        bands = inputs.bands
        if kind in ("mean", "stats"):
            arrays = [inputs.stats[:, :bands] if kind == "mean" else inputs.stats]
        elif kind == "cnn":
            arrays = [inputs.crops]
        elif kind == "dates":
            arrays = [inputs.positions[:, None], inputs.starts, inputs.table["area"]]
            arrays += [inputs.dates, inputs.images, inputs.empty]
        else:
            arrays = [inputs.pixels, inputs.starts, inputs.table["area"]]
        self.data = [torch.from_numpy(a).to(device) for a in arrays]

    def get(self, rows: torch.Tensor, generator, training: bool) -> tuple:
        """The arguments of the model for these segments. Each call draws new pixels."""
        if self.kind == "cnn":
            crops = self.data[0][rows].float()
            return (flip_and_turn(crops, generator) if training else crops,)
        if self.kind == "dates":
            *segments, dates, images, empty = self.data
            positions, padding = draw_pixels(*segments, rows, N_PIXELS, generator)
            tiles = drop_dates(dates[rows], generator) if training else dates[rows]
            there = tiles[:, :, None].clamp(min=0), positions[:, None, :, 0]  # the same positions on every date
            return images[there].float(), empty[there] | padding[:, None] | (tiles < 0)[:, :, None]
        if self.kind.startswith("transformer"):
            pixels, padding = draw_pixels(*self.data, rows, N_PIXELS, generator)
            return pixels.float(), padding
        return (self.data[0][rows],)


def train(
    kind: str, inputs: SegmentInputs | SegmentDates, rows, n_classes: int, lr: float, epochs: int, seed: int,
    device: str = "cpu", batch_size: int = 256, weight_decay: float = 0.01,
) -> nn.Module:
    """A new model trained on the segments in `rows`. Cross-entropy, AdamW, cosine schedule."""
    torch.manual_seed(seed)
    model = build_model(kind, inputs.bands, n_classes).to(device).train()
    batches = Batches(kind, inputs, device)
    crop = torch.from_numpy(inputs.table["crop"]).to(device)
    rows = torch.as_tensor(rows, device=device)
    steps = epochs * -(-len(rows) // batch_size)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=steps)
    generator = torch.Generator(device).manual_seed(seed)
    for _ in range(epochs):
        for chosen in rows[torch.randperm(len(rows), generator=generator, device=device)].split(batch_size):
            loss = F.cross_entropy(model(*batches.get(chosen, generator, training=True)), crop[chosen])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
    return model.eval()


@torch.no_grad()
def predict(model: nn.Module, kind: str, inputs, rows, device: str = "cpu", batch_size: int = 1024):
    """(len(rows), n_classes) scores. The transformers see one random draw of pixels, the same each time."""
    batches, generator = Batches(kind, inputs, device), torch.Generator(device).manual_seed(0)
    parts = torch.as_tensor(rows, device=device).split(batch_size)
    return torch.cat([model(*batches.get(part, generator, training=False)) for part in parts]).cpu().numpy()
