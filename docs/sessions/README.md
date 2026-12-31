# Session log

- 2026-12-18 — [Satellite vs web DINOv3 backbone](2026-12-18-1007-sat-vs-web-backbone.md) — web ViT-L/16 vs satellite ViT-L/16 on five S2 tasks: mixed result, resolution question still open; new `--norm` option
- 2026-12-18 — [No-anchor ablation run (A9)](2026-12-18-1606-no-anchor-ablation-a9.md) — finetune with anchor weight 0: above the anchor run on all eight numbers of three S2 tasks, m-so2sat +2.9 linear; new ablation table
- 2026-12-20 — [Pixel-scale sweep on the frozen backbone](2026-12-20-1021-pixel-scale-sweep.md) — tiles shown at native size to 448 px, whole and in 112 px windows: gain up to 224 px, flat beyond, mostly a token-count effect; new `--window` option and size in the feature folder name; stopped early
- 2026-12-21 — [Patch-8, trainable-RGB, no-anchor finetuning run (P8)](2026-12-21-1556-patch8-rgb-unfrozen-noanchor-run.md) — new `--patch-size` and `--micro-batch`, anchor off by default; P8 equals A9 on m-eurosat and is below it on m-so2sat and m-bigearthnet
- 2026-12-31 — [Naming the crop of SAM 3 segments from 12 Sentinel-2 bands](2026-12-31-2025-segment-crop-naming.md) — outlines, models and script done; the comparison on the server was cut off and is to be resumed; DINOv3 is ahead of A on whole images
