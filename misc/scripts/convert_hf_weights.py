"""Convert the Hugging Face DINOv3 ViT-L/16 SAT-493M weights to a DINOv3 .pth for load_backbone.

Download first (gated repo; request access on the model page):
    hf download facebook/dinov3-vitl16-pretrain-sat493m --local-dir weights/dinov3-vitl16-sat493m-hf

The output name ends in "-eadcf0ff.pth" because DINOv3 picks the SAT architecture variant from that suffix.
The file is a conversion of the Hub weights, not Meta's original download (outputs match transformers to ~3e-6).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # so `misc` imports when run as a script

from misc.convert_hf import convert_file  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, default=ROOT / "weights" / "dinov3-vitl16-sat493m-hf")
    p.add_argument("--dst", type=Path, default=ROOT / "weights" / "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth")
    args = p.parse_args(argv)
    print(f"converted -> {convert_file(args.src, args.dst)}")


if __name__ == "__main__":
    main()
