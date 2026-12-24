"""Load a frozen DINOv3 backbone from the vendored copy and extract global features."""

from pathlib import Path
from urllib.parse import urlparse

import torch

# Copy of facebookresearch/dinov3 (commit in third_party/dinov3/UPSTREAM_COMMIT).
DEFAULT_DINOV3_REPO = Path(__file__).resolve().parents[1] / "third_party" / "dinov3"

# For ViT-L, upstream picks the architecture variant (SAT vs web) from the hash in the
# weights file name, e.g. dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth.
_VITL_KNOWN_HASHES = ("-eadcf0ff.pth", "-8aa4cbdd.pth")


def default_device() -> str:
    """The fastest device this machine has: an NVIDIA GPU, the Apple GPU, or the CPU."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def use_full_precision_convolutions() -> None:
    """Make features from an NVIDIA GPU match those from the CPU and the Apple GPU.

    PyTorch lets CUDA convolutions round to TF32 by default. The error starts in the patch embedding and grows
    over the blocks, to about 0.1 on features with a spread of about 1. No effect on other devices.
    """
    torch.backends.cudnn.allow_tf32 = False


def _is_url(weights: str) -> bool:
    return urlparse(weights).scheme in ("https", "http", "file")


def load_backbone(
    name: str = "dinov3_vitl16",
    weights: str | None = None,
    repo: Path = DEFAULT_DINOV3_REPO,
    device: str = "cpu",
) -> torch.nn.Module:
    """Build a DINOv3 backbone in eval mode with all parameters frozen.

    weights: local .pth path or URL; None gives a randomly initialised model (for tests).
    """
    if weights is not None:
        weights = str(weights)
        if not _is_url(weights):
            path = Path(weights).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"Weights file not found: {weights}")
            weights = str(path.resolve())
        if name == "dinov3_vitl16" and not weights.endswith(_VITL_KNOWN_HASHES):
            raise ValueError(
                f"Keep the original file name of the ViT-L weights (ending in one of "
                f"{_VITL_KNOWN_HASHES}); DINOv3 uses it to pick the SAT or web variant. Got: {weights}"
            )

    hub_kwargs = {"pretrained": weights is not None}
    if weights is not None:
        hub_kwargs["weights"] = weights
    model = torch.hub.load(str(repo), name, source="local", **hub_kwargs)
    model.eval().requires_grad_(False)
    return model.to(device)


@torch.inference_mode()
def extract(model: torch.nn.Module, images: torch.Tensor) -> dict[str, torch.Tensor]:
    """Return the normalised CLS token and the mean of the patch tokens, each (B, D)."""
    out = model.forward_features(images)
    return {
        "cls": out["x_norm_clstoken"],
        "patch_mean": out["x_norm_patchtokens"].mean(dim=1),
    }
