# Research: training data for adapting DINOv3 to multispectral imagery

- **Date:** 2026-12-11
- **Context:** `Adapting DINOv3 to Multispectral and Hyperspectral 426a487e444b80c38196c73e22cbc709.pdf` (same folder),
  Option (a): zero-init hypernetwork for extra bands + LoRA on frozen DINOv3 ViT-L/16 SAT.
- **Question:** adapt on the pooled train splits of benchmark tasks (e.g. GEO-Bench-2), or on a separate,
  task-agnostic dataset as Prithvi does? Which is more common, and which follows sound data-science practice?

Naming used here, to avoid clashing with the document's Option (a)/(b):
- **Strategy 1:** pool the train splits of benchmark tasks and adapt on them.
- **Strategy 2:** adapt on separate, task-agnostic data, then fine-tune or probe each task on its own train split.

## Short answer

- **More common:** Strategy 2. Prithvi, DOFA, Copernicus-FM, Panopticon, SatMAE, CROMA, TerraMind and DINOv3 itself
  all use it.
- **Better practice:** Strategy 2. It keeps adaptation and evaluation apart, and Option (a)'s hypernetwork needs
  its sensor variety anyway.
- **Strategy 1** is acceptable only as a clearly labelled multi-task fine-tuning experiment with the safeguards below.
- The document already follows Strategy 2 (the Panopticon six-source mix).

## How published models train

arXiv IDs from the PDF are the document's own. The others are from memory and were not re-checked; verify them before citing.

| Model | Pretraining data | Separate from evaluation tasks? | Training method | Downstream use |
|---|---|---|---|---|
| DINOv3 SAT (Siméoni et al. 2025, arXiv:2508.10104) | 493M Maxar RGB images, 0.6 m | Yes | Self-distillation without labels | Frozen backbone, light head per task |
| Prithvi-EO-1.0 (Jakubik et al. 2023, arXiv:2310.18660) | HLS time series, contiguous USA | Yes | MAE | Fine-tuned per task |
| Prithvi-EO-2.0 (Szwarcman et al. 2024, arXiv:2412.02732) | ~4.2M global HLS time-series samples | Yes | MAE with time and location embeddings | Fine-tuned per task |
| DOFA / DOFA+ (Xiong et al. 2024, arXiv:2403.15356) | Combined existing datasets from several sensors (S1, S2, NAIP, Gaofen, EnMAP, as recalled) | Mostly | MAE + distillation; wavelength hypernetwork | Fine-tuned per task with all bands |
| Copernicus-FM (Wang et al. 2025, arXiv:2503.11849) | Copernicus-Pretrain, ~18.7M Sentinel-1/2/3/5P images | Yes | Masked modelling + continual RGB distillation from DINOv2 | Copernicus-Bench, per task |
| Panopticon (Waldmann et al. 2025, arXiv:2503.10845) | fMoW, fMoW-Sentinel, MMEarth, SatlasPretrain, SpectralEarth | Yes | DINOv2-style self-distillation + band subsampling + cross-sensor views | Frozen and fine-tuned per task |
| SatMAE (Cong et al. 2022, arXiv:2207.08051) | fMoW RGB / fMoW-Sentinel | Partly: also evaluated on fMoW-Sentinel | MAE (temporal and spectral) | Fine-tuned per task |
| Scale-MAE (Reed et al. 2023, arXiv:2212.14532) | fMoW RGB | Yes | MAE with GSD-aware positional encoding | kNN and fine-tuning |
| CROMA (Fuller et al. 2023, arXiv:2311.00566) | SSL4EO-S12 (S1 + S2) | Yes | Contrastive + MAE | Linear probe and fine-tuning |
| SpectralGPT (Hong et al. 2024, arXiv:2311.07113) | fMoW-Sentinel + BigEarthNet-S2 | No for BigEarthNet (also an evaluation set) | 3D spectral MAE | Fine-tuned per task |
| TerraMind (Jakubik et al. 2025, arXiv:2504.11171) | TerraMesh, ~9M multimodal samples | Yes | Generative multimodal pretraining | Fine-tuned per task |
| Galileo (Tseng et al. 2025, arXiv:2502.09356) | Global multimodal data without labels | Yes | Masked modelling, global + local objectives | Frozen and fine-tuned |
| SatlasNet (Bastani et al. 2023, arXiv:2211.15660) | SatlasPretrain labels (~300M) | Yes, but supervised | Supervised multi-task pretraining | Fine-tuned on other datasets |
| MTP (Wang et al. 2024, arXiv:2403.13430) | Self-supervised start, then supervised multi-task segmentation/detection | Yes | Supervised multi-task intermediate stage | Fine-tuned per task |
| SpectralEarth (Braham et al. 2025, arXiv:2408.08447) / HyperSIGMA (Wang et al. 2024, arXiv:2406.11519) | EnMAP / Hyperion + Gaofen-5 hyperspectral | Yes | Self-supervised | Hyperspectral downstream tasks |

What the table shows:
- Every model's main stage uses separate data, almost always without labels.
- Evaluation then fine-tunes or probes on each task's own train split (the standard protocol).
- The closest published relatives of Strategy 1 are SatlasNet and MTP. Both use supervised multi-task training on
  datasets other than the ones they evaluate on.
- SpectralGPT (BigEarthNet) and SatMAE (fMoW-Sentinel) show the risk of pretraining data overlapping evaluation data.

## Assessment

### Strategy 1: pooled benchmark train splits
- **Not strict leakage** if only train splits are used and test sets stay untouched.
- **It measures something different:** multi-task in-domain performance, not transfer. Once LoRA has seen GEO-Bench
  labels, "frozen backbone" numbers are no longer comparable with DINOv3 Table 18 or our frozen baselines.
- **Datasets overlap across tasks**, so one task's train image can be another's test image:
  - m-pv4ger and m-pv4ger-seg share a source.
  - GEO-Bench-2 uses PASTIS twice.
  - BigEarthNet v1 (GEO-Bench) and v2 (GEO-Bench-2) share patches.
  - So2Sat, ForestNet and m-nz-cattle appear in both benchmarks.
  Pooling needs deduplication by location and image ID.
- **Benchmark overfitting:** small test sets (m-cashew-plant 50, m-NeonTree 93) make tuning against them risky.
- **Poor fit for Option (a):** the hypernetwork needs many sensors and wavelengths. The benchmark train splits cover
  few sensors (S2, Landsat-8, NAIP, Planet, aerial RGB) and total around 100k images.

### Strategy 2: separate, task-agnostic data (the document's plan)
- Keeps adaptation, model selection and testing separate, so test sets measure generalisation.
- Provides sensor and wavelength variety: fMoW 4–8 bands, fMoW-Sentinel 13, NAIP RGB + NIR, EnMAP 202.
- Needs no labels, so it scales.
- **Still check** geographic overlap with evaluation test sets, e.g. the SpectralEarth downstream test tiles against
  the pretraining patches, and fMoW-Sentinel locations against So2Sat and EuroSAT test cities. Self-supervised
  overlap is milder than label leakage, but report it.

## Recommendation

1. **Main stage:** Strategy 2, as the document plans: self-distillation on the Panopticon mix, NAIP pilot first,
   then Sentinel-2.
2. **Evaluation:** per-task fine-tuning or probing on each task's own train split; hyperparameters on its validation
   split; test once. Keep frozen and fine-tuned results in separate columns.
3. **Strategy 1, if wanted:** a separate, labelled multi-task fine-tuning experiment:
   - only train splits;
   - deduplicated across tasks;
   - hold out whole tasks to measure transfer;
   - preferably pool GEO-Bench-2 tasks that are not in the GEO-Bench evaluation set (TreeSatAI, FLAIR2,
     Fields of The World, CloudSEN12), following the SatlasNet / MTP pattern.
4. **LogME rank allocation:** the document scores it on GEO-Bench train splits, which uses evaluation-benchmark
   labels for design choices. Cleaner on a separate probe set, such as the non-overlapping GEO-Bench-2 tasks above.

## Licences for commercial fine-tuning (checked 2026-12-11)

Technical reading only, not legal advice; confirm with legal before a commercial release. None of these licences
mentions ML training directly.

| Dataset | Size on disk | Licence | Commercial fine-tuning? | Conditions | How checked |
|---|---|---|---|---|---|
| fMoW (high-res) | ~3.5 TB (fMoW-full, multispectral) / ~200 GB (fMoW-rgb) | FMoW Challenge Public License (DigitalGlobe/Maxar) | **No**, without a separate licence | Non-commercial, share-alike, attribution | Full text read (github.com/fMoW/dataset LICENSE) |
| fMoW-Sentinel | 77.5 GB (tar.gz) | Images: Copernicus Sentinel legal notice. Labels/locations: fMoW licence | **Images yes; labels no** | "Contains modified Copernicus Sentinel data [year]" | Sentinel legal notice read; purl.stanford.edu/vg497cb6002 |
| MMEarth | 597 GB (1.2M, 128 px) / 152 GB (MMEarth64) / 48 GB (MMEarth100k) | CC BY 4.0 | **Yes** | Attribution | LICENSE-data read; source licences from a summary of paper Table A1 |
| SatlasPretrain | ~37 TB total: S2 8.3 TB, S1 1.2 TB, Landsat 2.6 TB, NAIP 2011–2020 24.7 TB, labels + metadata 0.13 TB | Satlas labels ODC-BY; images and other labels keep source licences | **Yes** | Attribution; share-alike for OSM / Microsoft Buildings labels (ODbL) | SatlasPretrain.md only |
| SpectralEarth (EnMAP) | ~3.3 TB (per the adaptation document; not measured) | EnMAP Data License v1.1 (DLR, 19.10.2022) | **Yes** | Registration; no selling, sublicensing or redistribution of the data; mark products "Contains modified EnMAP data ©DLR [year]" | Full text read |

Key points:
- **fMoW:**
  - The grant is to reproduce and share the data, and adapted material, "for NonCommercial purposes only" (§2(a)(1)).
  - §1(a) says adapted material "does not include algorithms that were trained using the Licensed Material", so the
    trained model itself is not bound by the non-commercial or share-alike terms.
  - But copying the data to train a commercial model is a commercial purpose, which is not granted. Royalties are
    reserved for non-NonCommercial use (§2(b)(3)).
  - Options: drop it, get a commercial licence from Maxar, or use it only for internal research models.
- **fMoW-Sentinel:**
  - The Sentinel imagery has "free, full and open access", including adaptation and combination with other data.
  - Self-supervised training without the fMoW category CSVs is low-risk; re-downloading Sentinel-2 at your own
    locations is fully clean.
  - The fMoW ↔ fMoW-Sentinel cross-sensor pairing depends on fMoW, so it inherits fMoW's problem.
- **MMEarth:** its sources are CC BY or open. The ERA5 (Copernicus climate-data licence) text was not read.
- **SatlasPretrain:** Landsat and NAIP are listed as US public domain (not confirmed at USGS/USDA). The ODbL
  share-alike only matters if the OSM-derived labels are used.
- **SpectralEarth:**
  - The licence says "for commercial and non-commercial use" (§B).
  - A trained model is a value-added product, owned by the licensee (§D(iii)).
  - The licences of the downstream label sources (CORINE, CDL, NLCD, EuroCrops, …) were not checked.
- **Also check:**
  - the Meta DINOv3 License on the backbone weights (not read);
  - the licence of each GEO-Bench task if its train split is used for a product.

**Commercial-safe mix:** fMoW-Sentinel images (no labels), MMEarth, SatlasPretrain (Sentinel-2, plus NAIP for the
NIR pilot) and SpectralEarth. Replace high-resolution fMoW with a licensed very-high-resolution multispectral source.
