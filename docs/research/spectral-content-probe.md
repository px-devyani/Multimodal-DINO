# Spectral-content probe: do the finetuned features carry extra-band information?

- **Date:** 2026-12-17
- **For:** [multispectral-gain-diagnosis-ablations.md](../plans/multispectral-gain-diagnosis-ablations.md),
  hypothesis H1 (experiment D4 of Phase 3)
- **Code:** `benchmarking/spectral_probe.py`, `benchmarking/scripts/spectral_probe.py`,
  `benchmarking/tests/test_spectral_probe.py`

## Result

**H1 as stated is not supported.** The test said H1 holds if the finetuned model's R² on the residual targets
is no higher than the baseline's. It is higher, at both levels and for every one of the 12 targets:

| Mean R² over 12 targets (test) | RGB statistics, linear | Baseline | Finetuned | Finetuned, bands zeroed |
|---|---|---|---|---|
| Per tile, raw targets | 0.614 | 0.924 | 0.961 | 0.923 |
| Per tile, residual targets | – | 0.755 | 0.819 | 0.753 |
| Per patch, raw targets | 0.576 | 0.828 | 0.912 | 0.828 |
| Per patch, residual targets | – | 0.614 | 0.721 | 0.615 |

Three readings:

1. **The extra bands do reach the output features in a linearly readable form.** The gain is largest per
   patch (residual 0.614 → 0.721) and for B1, B5 and the red-edge and NIR bands.
2. **The baseline already predicts most of the spectrum from RGB.** Plain DINOv3 on RGB explains 92% of the
   tile-level variance of the extra-band statistics and 76% of the part that RGB statistics do not explain
   linearly. What finetuning can add is the remaining few percent. This supports H6 (little headroom).
3. **With the extra bands zeroed, the finetuned model equals the baseline** (0.923 against 0.924, 0.828
   against 0.828). The LoRA has not changed what the RGB path encodes about the spectrum.

## What this does and does not show

- It does not show that the information is useful for the tasks. The patch embedding adds the bands into the
  tokens linearly, so some linear readability of band means is expected from any kernel that is not zero.
  The downstream probes still did not improve.
- The narrower form of H1 is still open: the objective puts band values into the features, but nothing
  shapes them into class-relevant directions. The shift-offset test and the band-swap test (tests 2 and 3
  of the earlier list) address that; this probe does not.
- No interval was computed. The differences (0.04 to 0.11 in mean R²) come from one subset and one split
  (1,000 test tiles, 32,000 test patches).
- "Residual" removes only what a linear model of RGB statistics explains (band means and stds per tile,
  band means per patch). The baseline's 0.755 on it shows how much more RGB texture and context carry.

## Setup

- Task: m-bigearthnet (L2A, all 12 bands). 2,000 train tiles (evenly spaced over 20,000), 1,000 validation,
  1,000 test; 224 px input; 32 random patches per tile, the same positions for all three models.
- Models: baseline = `dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth` on RGB; finetuned =
  `lora3-rgbfrozen-nodrop-anchor`, teacher at step 2000, on 12 bands; the same with extra bands set to zero.
- Features: CLS + mean patch token per tile (2,048 values); the patch token per patch (1,024 values).
- Targets: mean of each z-scored extra band, then NDVI (B8, B4), NDMI (B8A, B11), NBR (B8A, B12). NDVI's red
  comes from the RGB preprocessing, which clips at reflectance 0.286.
- Ridge regression on standardised features; strength picked per target on validation; R² on test.

## Per target (test R²)

### Per tile

| Target | RGB statistics (linear) | Baseline (raw) | Finetuned (raw) | Zeroed (raw) | Baseline (residual) | Finetuned (residual) | Zeroed (residual) |
|---|---|---|---|---|---|---|---|
| B1 | 0.889 | 0.921 | 0.958 | 0.919 | 0.534 | 0.697 | 0.526 |
| B5 | 0.905 | 0.945 | 0.973 | 0.944 | 0.735 | 0.859 | 0.731 |
| B6 | 0.559 | 0.932 | 0.982 | 0.932 | 0.863 | 0.905 | 0.848 |
| B7 | 0.521 | 0.931 | 0.983 | 0.930 | 0.859 | 0.898 | 0.857 |
| B8A | 0.500 | 0.930 | 0.982 | 0.930 | 0.862 | 0.898 | 0.860 |
| B8 | 0.487 | 0.931 | 0.981 | 0.930 | 0.860 | 0.895 | 0.858 |
| B9 | 0.489 | 0.929 | 0.980 | 0.929 | 0.859 | 0.896 | 0.857 |
| B11 | 0.775 | 0.938 | 0.971 | 0.938 | 0.714 | 0.782 | 0.712 |
| B12 | 0.809 | 0.934 | 0.962 | 0.934 | 0.631 | 0.720 | 0.629 |
| NDVI | 0.305 | 0.947 | 0.959 | 0.946 | 0.883 | 0.900 | 0.894 |
| NDMI | 0.585 | 0.875 | 0.901 | 0.872 | 0.618 | 0.655 | 0.615 |
| NBR | 0.544 | 0.872 | 0.908 | 0.869 | 0.648 | 0.719 | 0.645 |
| **mean** | **0.614** | **0.924** | **0.961** | **0.923** | **0.755** | **0.819** | **0.753** |

### Per patch

| Target | RGB statistics (linear) | Baseline (raw) | Finetuned (raw) | Zeroed (raw) | Baseline (residual) | Finetuned (residual) | Zeroed (residual) |
|---|---|---|---|---|---|---|---|
| B1 | 0.838 | 0.809 | 0.911 | 0.810 | 0.407 | 0.649 | 0.409 |
| B5 | 0.881 | 0.881 | 0.937 | 0.882 | 0.601 | 0.784 | 0.605 |
| B6 | 0.565 | 0.838 | 0.958 | 0.839 | 0.716 | 0.833 | 0.718 |
| B7 | 0.521 | 0.831 | 0.958 | 0.832 | 0.706 | 0.819 | 0.707 |
| B8A | 0.499 | 0.834 | 0.957 | 0.835 | 0.709 | 0.821 | 0.711 |
| B8 | 0.495 | 0.832 | 0.957 | 0.833 | 0.707 | 0.817 | 0.708 |
| B9 | 0.477 | 0.834 | 0.950 | 0.835 | 0.719 | 0.823 | 0.721 |
| B11 | 0.744 | 0.871 | 0.919 | 0.871 | 0.517 | 0.605 | 0.519 |
| B12 | 0.785 | 0.865 | 0.904 | 0.865 | 0.429 | 0.532 | 0.430 |
| NDVI | 0.247 | 0.894 | 0.924 | 0.895 | 0.841 | 0.863 | 0.842 |
| NDMI | 0.448 | 0.713 | 0.772 | 0.710 | 0.477 | 0.507 | 0.476 |
| NBR | 0.411 | 0.730 | 0.794 | 0.730 | 0.536 | 0.597 | 0.533 |
| **mean** | **0.576** | **0.828** | **0.912** | **0.828** | **0.614** | **0.721** | **0.615** |

## Reproduce

```bash
python benchmarking/scripts/spectral_probe.py --task m-bigearthnet \
    --benchmark-dir ~/dataset/geobench/classification_v1.0 \
    --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
    --adapter weights/finetuned/lora3-rgbfrozen-nodrop-anchor
```

About 10 minutes on MPS. Cached features: `features/spectral_probe/` (851 MB, not in git). Tables:
`results/spectral_probe/`. Log: `results/logs/m-bigearthnet-spectral-probe.log`.

## Not verified

- Other tasks (m-eurosat, m-so2sat) and the student weights; the script takes `--task` and `--which`.
- Whether the gain survives a non-linear probe of the baseline (it could close the gap further).
