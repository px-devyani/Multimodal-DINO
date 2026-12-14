# dinov3-geobench

Frozen **DINOv3 ViT-L/16 SAT-493M** on **GEO-Bench v1** with RGB bands only, following the DINOv3 paper's protocol
(App. D.13). Data is loaded with ServiceNow's `geobench` package. The DINOv3 code is copied into
`third_party/dinov3` (upstream commit in `third_party/dinov3/UPSTREAM_COMMIT`).

Status: m-eurosat reproduced (93.9 vs. paper 94.1). The other tasks and segmentation are in
`docs/plans/dinov3-geobench-inference.md`.

## Layout
```
misc/            shared by both pipelines: backbone loader, HF weight converter (+ scripts/, tests/)
benchmarking/    GEO-Bench benchmark: data, features, probes (+ scripts/, tests/)
finetuning/      DINOv3 finetuning pipeline (so far: MMEarth100k download script, + tests/)
third_party/     copied DINOv3 code
weights/ features/ results/ data/   local data, gitignored, at the repo root
docs/            research notes and plans
```
Run all commands from the repo root.

## Setup
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q
```

## 1. Data (one task at a time)
```bash
.venv/bin/python benchmarking/scripts/download_task.py m-eurosat            # ~276 MB zip -> ~450 MB
.venv/bin/python benchmarking/scripts/download_task.py m-NeonTree --benchmark segmentation_v1.0
```
Data goes to `$GEO_BENCH_DIR` (default `~/dataset/geobench`), where `geobench` expects it.

## 2. Weights
**From Hugging Face (what we use):** request access at
https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m, log in (`.venv/bin/hf auth login`), then:
```bash
.venv/bin/hf download facebook/dinov3-vitl16-pretrain-sat493m --local-dir weights/dinov3-vitl16-sat493m-hf
.venv/bin/python misc/scripts/convert_hf_weights.py   # -> weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
```
The Hub file uses `transformers` parameter names. The converter maps it to DINOv3's layout; its outputs match
`transformers` to within 3e-6 (checked in `misc/tests/test_convert.py`).

**From Meta's download form:** put the `.pth` in `weights/` as is.

Either way, **keep the name ending in `-eadcf0ff.pth`**. DINOv3 picks the SAT architecture variant from that
suffix, and `load_backbone` refuses a renamed ViT-L file.

## 3. Extract features (frozen backbone, cached)
```bash
.venv/bin/python benchmarking/scripts/extract_features.py --task m-eurosat \
    --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth --device mps
```
Omit `--weights` for a random-init pipeline check. This writes `features/<task>/stats.json` and
`features/<task>/<model>-<weights>/{train,valid,test}.npz`.

## 4. Evaluate (kNN + linear probe)
```bash
.venv/bin/python benchmarking/scripts/evaluate.py --task m-eurosat \
    --features features/m-eurosat/dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff
```
This writes `results/<task>/<features>.json` (full sweeps) and appends to `results/summary.csv`, next to the paper's number.

## Finetuning data: MMEarth100k
```bash
.venv/bin/python finetuning/scripts/download_mmearth.py                      # 48 GB -> data/mmearth/data_100k_v001/
.venv/bin/python finetuning/scripts/download_mmearth.py --root /workspace/mmearth
```
One HDF5 file plus three JSON files and the licence (CC BY 4.0), from the MMEarth authors' server. The download
resumes: rerun the same command after an interruption. `--files` picks single files and `--max-bytes N` stops
each file after N bytes for a quick check. `MMEARTH_NETWORK_TEST=1 .venv/bin/pytest -q finetuning` runs a test
against the real server (4 KB file plus the first 1 MB of the HDF5 file).

## Protocol
- **Preprocessing:** RGB bands → per-band 2–98 percentile stretch (computed on train) → resize to 224 →
  SAT mean/std.
- **Linear probe (paper App. D.13):** 2400 iterations, batch 32, SGD with cosine LR, LR chosen on valid
  between 1e-5 and 1. Input is CLS + mean patch token.
- **kNN:** cosine, exp(sim/0.07)-weighted votes, k chosen on valid.
- Details and open points are in `docs/research/dinov3-geobench-protocol.md`.

## Results so far (m-eurosat, test top-1 %)
| Backbone | kNN | Linear | Paper (ViT-L SAT) |
|---|---|---|---|
| **ViT-L/16 SAT-493M (converted from HF)** | 88.8 | **93.9** | 94.1 |
| ViT-L/16, random init (pipeline check) | 51.6 | 43.2 | 94.1 |

## Known GEO-Bench quirks
- m-eurosat / m-brick-kiln store wrong band names for channels 5–12 (geo-bench issues #28/#29). RGB
  (B02–B04) is unaffected.
- m-eurosat `class_names` metadata does not match the labels. Labels follow EuroSAT alphabetical order
  (0 AnnualCrop, 1 Forest, 2 HerbaceousVegetation, 3 Highway, 4 Industrial, 5 Pasture, 6 PermanentCrop,
  7 Residential, 8 River, 9 SeaLake), checked visually. Accuracy is unaffected.
