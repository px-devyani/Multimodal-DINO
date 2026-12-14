import pytest
import torch

from misc.backbone import load_backbone


@pytest.fixture(scope="session")
def tiny_backbone():
    """Small randomly initialised DINOv3 ViT-S/16; no weights download needed."""
    torch.manual_seed(0)
    return load_backbone("dinov3_vits16", weights=None)
