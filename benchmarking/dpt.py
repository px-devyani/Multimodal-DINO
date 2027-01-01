"""DPT decoder: crops of every pixel from stored tokens of a frozen backbone, from one image or all dates of a place.

Tokens are stored as (N, h, w, D), with the tokens of four depths of the backbone one after the other in D. With several
dates, each one goes through the same decoder up to its last map. At each position, a small layer then gives every date
a weight, and the weighted mean of the maps goes through the last layers.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from benchmarking.dataset_specs import IGNORE
from benchmarking.segment_models import drop_dates

HEADS = 8  # groups of channels that weigh the dates on their own


class Residual(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.ReLU(), nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width),
            nn.ReLU(), nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width),
        )

    def forward(self, x):
        return x + self.layers(x)


class DPT(nn.Module):
    """widths: the number of token channels of each depth, from the first to the last."""

    def __init__(self, widths, n_classes: int, n_dates: int = 1, width: int = 128):
        super().__init__()
        self.widths = tuple(widths)
        self.register_buffer("token_mean", torch.zeros(sum(widths)))
        self.register_buffer("token_std", torch.ones(sum(widths)))
        self.project = nn.ModuleList(nn.Conv2d(w, width, 1) for w in widths)
        self.resize = nn.ModuleList([
            nn.ConvTranspose2d(width, width, 4, 4), nn.ConvTranspose2d(width, width, 2, 2),
            nn.Identity(), nn.Conv2d(width, width, 3, 2, 1),
        ])
        self.smooth = nn.ModuleList(nn.Conv2d(width, width, 3, padding=1) for _ in widths)
        self.join = nn.ModuleList(Residual(width) for _ in widths[1:])
        self.refine = nn.ModuleList(Residual(width) for _ in widths)
        self.out = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in widths)
        if n_dates > 1:
            self.time = nn.Parameter(torch.randn(1, n_dates, width, 1, 1))
            self.weigh = nn.Sequential(nn.Conv2d(width, width // 2, 1), nn.ReLU(), nn.Conv2d(width // 2, HEADS, 1))
        self.head = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(), nn.Dropout(0.1),
            nn.Conv2d(width, n_classes, 1),
        )

    def last_map(self, tokens):
        """(B, h, w, D) -> (B, width, 8 * h, 8 * w)."""
        x = ((tokens - self.token_mean) / self.token_std).permute(0, 3, 1, 2).split(self.widths, dim=1)
        merged = None
        for depth in reversed(range(len(self.widths))):
            level = self.smooth[depth](self.resize[depth](self.project[depth](x[depth])))
            if merged is not None:
                merged = F.interpolate(merged, level.shape[-2:], mode="bilinear", align_corners=False)
                level = merged + self.join[depth](level)
            level = F.interpolate(self.refine[depth](level), scale_factor=2, mode="bilinear", align_corners=False)
            merged = self.out[depth](level)
        return merged

    def over_dates(self, maps, there):
        """maps (K, width, H, W) of the dates that are there; there (B, T) -> (B, width, H, W)."""
        place, date = there.nonzero(as_tuple=True)
        maps = maps + self.time[0, date]
        scores = self.weigh(maps).float()
        weights = scores.new_full((*there.shape, *scores.shape[1:]), -torch.inf)
        weights = weights.index_put((place, date), scores).softmax(dim=1)[place, date]
        weighted = (maps.unflatten(1, (HEADS, -1)) * weights[:, :, None]).flatten(1, 2)
        return weighted.new_zeros(len(there), *maps.shape[1:]).index_add(0, place, weighted)

    def forward(self, tokens, there, size: int):
        """tokens (B, T, h, w, D); there (B, T) False for a missing date, at least one per place is True.

        Returns (B, n_classes, size, size) scores.
        """
        maps = self.last_map(tokens[there])
        if hasattr(self, "time"):
            maps = self.over_dates(maps, there)
        return F.interpolate(self.head(maps), (size, size), mode="bilinear", align_corners=False)


# --- training and predicting ------------------------------------------------


def token_scaling(tokens, rows, every: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of each token channel over every 12th of the tiles in `rows`."""
    n = total = squares = 0
    for row in rows[::every]:
        x = np.asarray(tokens[row], dtype=np.float64).reshape(-1, tokens.shape[-1])
        n, total, squares = n + len(x), total + x.sum(axis=0), squares + (x**2).sum(axis=0)
    mean = total / n
    return mean, np.sqrt(squares / n - mean**2).clip(1e-6)


def _batch(tokens, dates: torch.Tensor, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    there = dates >= 0
    x = torch.zeros(*dates.shape, *tokens.shape[1:])
    x[there] = torch.from_numpy(np.stack([tokens[tile] for tile in dates[there].tolist()])).float()
    return x.to(device), there.to(device)


def train(
    tokens, dates, masks, rows, n_classes: int, lr: float, epochs: int, seed: int, device: str = "cpu",
    batch_size: int = 16, width: int = 128, n_layers: int = 4,
) -> DPT:
    """A decoder trained on the places in `rows`. Cross-entropy, AdamW, one-cycle schedule.

    tokens (N, h, w, D) of all tiles. dates (S, T): the tiles of each place in the order of time, -1 for none; with
    T = 1 every tile counts as a place of its own. masks (S, H, W): the labels of each place.
    """
    rows = np.asarray(rows)[(masks[rows] != IGNORE).any(axis=(1, 2))]
    torch.manual_seed(seed)
    model = DPT([tokens.shape[-1] // n_layers] * n_layers, n_classes, n_dates=dates.shape[1], width=width)
    used = dates[rows]
    for buffer, value in zip((model.token_mean, model.token_std), token_scaling(tokens, np.unique(used[used >= 0]))):
        buffer.copy_(torch.from_numpy(value))
    model = model.to(device).train()
    steps = len(rows) // batch_size
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, lr, total_steps=steps * epochs, pct_start=0.1)
    dates, generator = torch.from_numpy(dates), torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        order = rows[torch.randperm(len(rows), generator=generator).numpy()][: steps * batch_size]
        for chosen in order.reshape(steps, batch_size):
            x, there = _batch(tokens, drop_dates(dates[chosen], generator), device)
            with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device != "cpu"):
                scores = model(x, there, masks.shape[-1])
            target = torch.from_numpy(masks[chosen]).long().to(device)
            loss = F.cross_entropy(scores.float(), target, ignore_index=IGNORE)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
    return model.eval()


@torch.no_grad()
def predict(model: DPT, tokens, dates, size: int, device: str = "cpu", batch_size: int = 16) -> np.ndarray:
    """(S, size, size) uint8: the crop of every pixel of each place, from all its dates."""
    out = []
    for part in torch.from_numpy(dates).split(batch_size):
        with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device != "cpu"):
            out.append(model(*_batch(tokens, part, device), size).argmax(dim=1).to(torch.uint8).cpu().numpy())
    return np.concatenate(out)
