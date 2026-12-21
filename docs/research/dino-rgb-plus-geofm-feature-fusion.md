# Research: DINOv3 RGB features + geospatial foundation model features for the other bands

Date: 2026-12-21. Literature search only, no code or experiments.

## The idea

Instead of fine-tuning DINOv3 to accept non-RGB bands, keep two frozen encoders:

- DINOv3 on RGB gives features F1..Fn.
- A geospatial foundation model (Prithvi or newer) on the remaining bands gives F̂1..F̂n.
- Fuse the two (for example concatenate per patch) and train a probe or decoder on top.

## Short answer

- **The exact pairing (DINOv3 + a multispectral geo model, frozen, fused) was not found as a published, verified result.** Close relatives exist and are listed below.
- **Verdict from the relatives: fusion usually helps, by a modest amount, and only when the two models are complementary.** The gain is concentrated on tasks where spectral information matters (crops, burn scars, floods). On RGB-dominated tasks DINOv3 alone is already at or above the geo models, so little gain should be expected there.
- Confidence is moderate. Several numbers below come from papers that could only be partly read; those are marked.

## Closest prior work

| Paper | What was combined | Fusion | Result | How well verified |
|---|---|---|---|---|
| Chuc, "Foundation Model Composition" (arXiv 2506.20174, Jun 2025) | Hiera 200M (natural-image model, fed RGB only) + Prithvi 300M (multispectral) | Feature concatenation, then linear head or UPerNet | Fused model beat both individual models on 10 of 11 GEO-Bench datasets. Exception: m-pv4ger-seg, where Hiera alone was best. | Text read. Per-dataset numbers are only in boxplots. Not stated whether encoders were frozen. |
| Mixture of Earths (NeurIPS 2026 workshop, Tackling Climate Change with ML) | "Any set of frozen" geo models | Learned top-k router vs similarity-based layer selection | The router collapses onto the single strongest model. Similarity-based selection matches or beats the individual models on all five tasks. Fusion helps when representations are "inherently complementary". | Abstract only. Models and numbers not seen. |
| EoS-FM (arXiv 2511.21523, Dec 2025) | 21 small frozen ConvNeXtV2 specialists, some RGB-only | Top-k selection, then 1x1 conv over concatenated maps | Competitive with much larger single models on Pangaea, but loses to Prithvi on HLS Burn Scars with 10% labels (71.82 vs 77.73). | Tables read. |
| Awais et al. (ICLR 2026 ML4RS workshop) | Six foundation models incl. Prithvi, DOFA, for SAR ship classification | Four strategies compared | Late fusion best: about +5.5% macro F1 over the best single model. | Search summary only. |
| DEO, "Brewing Stronger Features" (arXiv 2602.19863, Feb 2026) | DINOv3 teacher + multispectral teacher, distilled into one student | Training-time distillation, not feature fusion | Multispectral student vs RGB DINOv3-L (sat): PASTIS 28.96 vs 16.45, Sen1Floods11 94.32 vs 88.78, overall segmentation 69.72 vs 63.40. | Table read. Comparison is confounded (different architecture and pretraining). |

Related single-encoder alternatives to the two-encoder idea: DEFLECT (ICCV 2025, splits patch embedding into RGB and spectral parts), SpectraDINO (arXiv 2605.02258, frozen DINOv2 plus per-band adapters), EO-DINO (arXiv 2612.18500, shared encoder with sensor adapters).

## Where the non-RGB bands actually matter

- GEO-Bench-2 (arXiv 2511.15658): DINOv3 sat leads on RGB/NIR and sub-10 m tasks. TerraMind v1 Large, Prithvi-EO-2.0 600 TL and Clay v1 lead the "multispectral-dependent" group. EO models win "on multispectral applications such as agriculture and disaster response".
- Largest reported drops when multispectral bands are removed: NASA Burn Scars and PASTIS. (From an extracted summary of the appendix, not read verbatim.)
- DEO Table 3: on BigEarthNet linear probe, RGB DINOv3-L (58.70) is level with the multispectral student (58.43). So not every Sentinel-2 task benefits.

## Caveats for this project

1. **"Rest of the bands" is not what geo models expect.** Prithvi takes six HLS bands that include blue, green and red. It cannot be fed only the non-RGB bands without changes. In practice the geo model sees all its bands, so the two feature sets overlap on RGB content. That is fine, but the gain comes only from what the geo model adds.
2. **Fair baseline.** Chuc compared the fused model with same-size Prithvi 300M, not with the larger Prithvi 600M, which was best on as many datasets as the fused model. A fused model must be compared with the best single model at similar total size.
3. **Fusion method matters.** Learned routers tend to ignore the weaker model. Plain concatenation with per-model feature normalisation is the safest first test.
4. **Cost.** Two forward passes per image, and patch grids must be aligned (DINOv3 patch 16 vs the geo model's patch size and input resolution).

## Not verified

- GEO-Bench-2 numeric rankings (tables are images).
- Whether GEO-Bench-2 fed DINOv3 only RGB at evaluation.
- Mixture of Earths full text.

## Sources

- https://arxiv.org/abs/2506.20174
- https://neurips.cc/virtual/2026/174563
- https://arxiv.org/abs/2511.21523
- https://arxiv.org/abs/2602.19863
- https://arxiv.org/abs/2511.15658
- https://openaccess.thecvf.com/content/ICCV2025/papers/Thoreau_Parameter-Efficient_Adaptation_of_Geospatial_Foundation_Models_through_Embedding_Deflection_ICCV_2025_paper.pdf
- https://arxiv.org/abs/2605.02258
- https://arxiv.org/abs/2612.18500
- https://arxiv.org/abs/2603.13352

## Candidate models for Sentinel-2 features (all bands, and non-RGB only)

Added 2026-12-21. Requirement: accept all Sentinel-2 bands, and also run on only the non-RGB bands.

### Band-flexible models (meet both requirements)

| Model | Sentinel-2 bands | How a non-RGB subset works | Weights licence | Verified from |
|---|---|---|---|---|
| Panopticon (DINOv2-based, CVPR 2025 EarthVision) | Any; each channel is passed with its wavelength in nm | Cross-attention patch embedding over whatever channels are given | CC-BY-4.0 | Repo README |
| DOFA | Any; wavelengths in µm. Demo uses 9 S2 bands | Hypernetwork generates patch-embedding weights from wavelengths | Not stated (repo MIT) | Repo README |
| Copernicus-FM | "any stack of spectral bands"; wavelength and bandwidth in nm | Same hypernetwork idea as DOFA, plus bandwidth | CC-BY-4.0 | Repo README |
| Galileo | 10 bands: B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12 | Bands are tokenised in groups (RGB, red edge, NIR 10 m, NIR 20 m, SWIR); the RGB group can be masked out | Not stated (repo MIT) | Repo code, one reader's interpretation |
| OlmoEarth v1.1+ | 12-band L2A, fixed order | Trained with band dropout; missing bands are set to 0 after normalisation | OlmoEarth Artifact License (check terms) | Search summary of the package docs |
| TerraMind 1.0 | 12-band L2A | Model card: "you can specify a subset" of bands by name. Mechanism not stated | Apache-2.0 | Model card |

### Fixed-band models (all-band features only, no clean non-RGB mode)

- Prithvi-EO-2.0: six HLS bands (blue, green, red, narrow NIR, SWIR 1, SWIR 2), fixed order. Half its input is RGB.
- CROMA, SpectralGPT: 12 bands. SSL4EO-S12 encoders: 13 bands. (Search summaries only.)
- Clay: band handling not confirmed in this pass.

### Evidence on running with a band subset

- GeoCrossBench (arXiv 2511.02831): "all models suffer significant performance losses when evaluated on unseen bands." Frozen Panopticon is best when train and test bands do not overlap (22.75); DOFA is best in-distribution (61.30). That benchmark changes bands between train and test, which is harsher than this project's case (same subset for probe training and testing).
- Any-Optical-Model (arXiv 2512.17224) claims DOFA degrades when bands are missing. Self-reported, not checked.

### Caveat

A model run on non-RGB bands gives features from those bands, not features "free of RGB information": red edge and NIR are correlated with red, and spatial structure is shared across all bands.

Sources: https://github.com/Panopticon-FM/panopticon, https://github.com/zhu-xlab/DOFA, https://github.com/zhu-xlab/Copernicus-FM, https://github.com/nasaharvest/galileo, https://pypi.org/project/olmoearth-pretrain-minimal/, https://huggingface.co/ibm-esa-geospatial/TerraMind-1.0-base, https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-600M, https://arxiv.org/abs/2511.02831, https://arxiv.org/abs/2512.17224
