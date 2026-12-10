"""DINOv3 ViT-L/16 SAT-493M GEO-Bench results (frozen backbone, RGB), from MODEL_CARD.md / paper Tab. 18.

Keys are geobench dataset directory names (the paper uses short names, e.g. m-BEnet, m-cashew).
Names match the per-task zips in the Hugging Face dataset recursix/geo-bench-1.0.
"""

PAPER_VITL_SAT = {
    # classification_v1.0
    "m-bigearthnet": 73.0,
    "m-brick-kiln": 96.5,
    "m-eurosat": 94.1,
    "m-forestnet": 60.6,
    "m-pv4ger": 96.0,
    "m-so2sat": 57.4,
    # segmentation_v1.0 (m-cashew converted to 6 classes in the paper)
    "m-cashew-plant": 94.2,
    "m-chesapeake": 75.6,
    "m-NeonTree": 61.8,
    "m-nz-cattle": 83.7,
    "m-pv4ger-seg": 95.2,
    "m-SA-crop-type": 36.8,
}
