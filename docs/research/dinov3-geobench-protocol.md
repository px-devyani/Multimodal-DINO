# DINOv3 GEO-Bench evaluation protocol (what the paper says)
- **Date:** 2026-12-10
- **Source:** DINOv3 paper, arXiv 2508.10104 (PDF, 67 pages): Sec. 8.1, Tab. 18, App. D.13 "Geospatial"; and the
  copied DINOv3 code `third_party/dinov3/dinov3/eval/linear.py`.

## Stated in App. D.13
- The backbone stays frozen; only lightweight classifiers or decoders are trained.
- **GEO-Bench classification:** a linear classifier, **2400 iterations, batch size 32, SGD, cosine LR annealing,
  best LR selected between 1e-5 and 1**.
- **GEO-Bench segmentation:** a **DPT decoder** (Ranftl et al., 2021). LR is picked on validation from a grid of
  **{3e-5, 1e-4, 3e-4, 1e-3}**.
- LoveDA / iSAID (not GEO-Bench) use UPerNet for 80k iterations. Canopy height uses DPT; detection uses Faster R-CNN.

## Stated elsewhere
- All DINOv3 rows in Tab. 18 use RGB input only, with a frozen backbone.
- m-cashew is converted to 6 classes, following Szwarcman et al. (2024) (Prithvi-v2).
- The SAT model uses SAT-specific RGB mean/std; the values are in the README, not the paper:
  (0.430, 0.411, 0.296) / (0.213, 0.156, 0.143).

## Not specified (our choices, from DINOv3's ImageNet linear eval in `eval/linear.py`)
- Probe input: CLS token concatenated with the mean patch token of the last block (`use_avgpool=True`, n=1).
- SGD momentum 0.9, weight decay 0, LR scaled by batch_size / 256, head init N(0, 0.01) with zero bias.
- LR grid: their default list (1e-5 … 0.1), extended with 0.2, 0.5 and 1.0 to cover the paper's stated range.
- The metric is not named. We use top-1 accuracy, the standard for single-label GEO-Bench tasks.
  Multi-label m-bigearthnet is still open (GEO-Bench reports F1).
- Input resolution and the raw value → [0,1] scaling are not given.
- Train-time augmentation is not given. DINOv3's ImageNet linear eval uses augmentation; ours trains on
  cached features, so there is none.
