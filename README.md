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
finetuning/      DINOv3 finetuning: MMEarth data, LoRA + extra-band model, objective, training script (+ tests/)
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

The web ViT-L/16 (`dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`, Meta's download form) works the same way.
It expects the ImageNet mean/std, not the SAT ones: use `--fixed-rgb --norm imagenet` to extract its features, and
`--norm imagenet` to finetune it (`train.py`) or for its segmentation tokens (`diagnose_segmentation.py --features dino`).
A finetuned model is always evaluated with the normalisation of its training, which its `config.json` holds.

With a `--size` other than 224 the feature folder name ends in `-size<S>`. `--window W` cuts the resized image
into `W` px windows, runs the model on each and averages the features (folder name ends in `-win<W>`).

## 3. Extract features (frozen backbone, cached)
```bash
.venv/bin/python benchmarking/scripts/extract_features.py --task m-eurosat \
    --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth --device mps
```
Omit `--weights` for a random-init pipeline check. This writes `features/<task>/stats.json` and
`features/<task>/<model>-<weights>/{train,valid,test}.npz`.
`--adapter <run>` extracts a finetuned model's features from all Sentinel-2 bands; `--adapter-bands rgb` sets the
extra bands to 0. `--fixed-rgb` is the baseline to compare with: plain DINOv3 on the same RGB.
`--panopticon` runs the Panopticon foundation model on all bands of the task instead, also on m-forestnet (Landsat 8) and m-pv4ger (RGB) (the first run
downloads its code and weights from GitHub); features go to `features/<task>/panopticon_vitb14-allbands/`.
`--resnet50` runs a ResNet-50 pretrained on 13-band Sentinel-2 (SSL4EO-S12, DINO) and writes one folder per stage,
`features/<task>/resnet50_ssl4eo_dino-allbands-{stage1,stage2,stage3,stage4,stage234}/`. Its weights
(`resnet50_sentinel2_all_dino-d6c330e9.pth`, 94 MB) come from https://huggingface.co/torchgeo/resnet50_sentinel2_all_dino and go in `weights/`.
Results: [docs/results/resnet50-stage-features.md](docs/results/resnet50-stage-features.md).

## 4. Evaluate (kNN + linear probe)
```bash
.venv/bin/python benchmarking/scripts/evaluate.py --task m-eurosat \
    --features features/m-eurosat/dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff
```
This writes `results/<task>/<features>.json` (full sweeps) and appends to `results/summary.csv`, next to the paper's number.
Reported are accuracy and macro-F1, or micro-F1, mAP and macro-F1 with `--multilabel`. The JSON file also has the accuracy
(recall) and F1 of each class.
`--features-b <dir>` scores a second model's features together with the first, side by side, and
`--standardise` z-scores every feature dimension on the train split first. Results of DINOv3 + Panopticon:
[docs/results/panopticon-dinov3-fusion.md](docs/results/panopticon-dinov3-fusion.md).

What each model contributes, for classification (`diagnose_features.py`) and for Sentinel-2 crop segmentation with a
linear head on patch tokens (`diagnose_segmentation.py`, m-SA-crop-type):
[docs/results/dino-panopticon-feature-diagnosis.md](docs/results/dino-panopticon-feature-diagnosis.md).

A finetuned model on segmentation: `diagnose_segmentation.py --task <task> --features adapter --adapter <run>` extracts its
patch tokens (`--adapter-bands rgb`: extra bands at 0; `--gb2-dir`: folder of the GEO-Bench-2 files), `--features dino` those of the DINOv3 it started from, and
`compare_segmentation.py` compares such token folders (mIoU, 95% intervals over places). Results:
[docs/results/finetuned-10ep-vs-dino.md](docs/results/finetuned-10ep-vs-dino.md).

SAM 3's frozen image encoder on the same segmentation tasks: `diagnose_segmentation.py --task <task> --features sam3`. It needs
`facebook/sam3` from Hugging Face (gated: accept Meta's terms first). `--scale 2` gives twice as many tokens per side, for `sam3` and `dino`. Results:
[docs/results/sam3-semantic-segmentation.md](docs/results/sam3-semantic-segmentation.md).

## Finetuning data: MMEarth100k
```bash
.venv/bin/python finetuning/scripts/download_mmearth.py                      # 48 GB -> data/mmearth/data_100k_v001/
.venv/bin/python finetuning/scripts/download_mmearth.py --root /workspace/mmearth
```
One HDF5 file plus three JSON files and the licence (CC BY 4.0), from the MMEarth authors' server. The download
resumes: rerun the same command after an interruption. `--files` picks single files and `--max-bytes N` stops
each file after N bytes for a quick check. `MMEARTH_NETWORK_TEST=1 .venv/bin/pytest -q finetuning` runs a test
against the real server (4 KB file plus the first 1 MB of the HDF5 file).

## Finetuning on MMEarth
Adapts DINOv3 to 12-band Sentinel-2 (RGB + 9 extra bands) with LoRA and a zero-initialised patch-embedding
kernel for the extra bands. At step 0 the model equals plain DINOv3 on RGB exactly.
```bash
.venv/bin/python finetuning/scripts/train.py --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
    --device mps --out weights/finetuned/smoke                 # 300 steps, batch 16, about 2 s per step on MPS
.venv/bin/python finetuning/scripts/train.py --weights weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
    --device mps --out weights/finetuned/smoke --resume        # continue a stopped run (same settings)
```
- **What trains:** only the LoRA matrices (rank 16 on `attn.qkv` and `attn.proj`) and the extra-band kernel:
  4,718,592 values, 1.56% of ViT-L. Every DINOv3 weight stays frozen.
- **Loss** (`finetuning/objective.py`): a moving-average teacher sees the image; the student sees it with some
  patches masked and matches the teacher's CLS token and masked patch tokens; plus DINOv3's KoLeo regulariser.
  An anchor that keeps RGB-only features close to plain DINOv3 is off by default (`--anchor-weight 0`): its
  distance is still logged. `--anchor-weight 1` trains with it.
- `--patch-size 8` uses 8 px patches for RGB and the extra bands instead of DINOv3's 16 px, so a tile gives
  4 times the tokens. The 8 px RGB kernel is the pretrained kernel with each 2 × 2 block of weights summed;
  at step 0 the model then equals plain DINOv3 on the RGB tile enlarged 2× by nearest neighbour.
  `--train-rgb` also trains the RGB patch-embedding kernel and bias.
- `--micro-batch M` runs each batch in passes of M tiles and adds up their gradients before the one update,
  for when the batch does not fit in memory (patch 8 with batch 16 needs about 19 GB). The update is that of
  the whole batch, except that KoLeo compares the M tiles of a pass instead of the whole batch.
- **Outputs** in `--out`: `checkpoint.pt` (student and teacher adapter tensors, optimiser state, step; about
  75 MB), `config.json`, and `log.jsonl` with one line per step. Every `--eval-every` steps a `holdout` line
  gives the loss on held-out regions and `extra_band_effect_*`: how much the features change when the extra
  bands are zeroed (0 = the extra bands are ignored).
- `--monitor-every N` measures the teacher's last-layer features at step 0 and every N steps (`monitor` lines in
  `log.jsonl`, `monitor/*` in MLflow; `finetuning/monitor.py`). `erank_cls` and `erank_patch`: effective rank of
  the CLS and patch tokens on the hold-out tiles; a sharp fall means collapse. With
  `--knn-dir <GEO-Bench>/classification_v1.0` also `knn_val_acc`, the kNN accuracy on m-so2sat's valid split
  (`--knn-task`, `--knn-k`), and `erank_cls_knn` on its train tiles; kNN that stops rising means saturation.
  Each erank also comes as `*_pct`, its percentage of the largest possible value (the feature dimension).
  Compare effective ranks only within the same tiles and features. Off by default.
- `--stop-at N` stops after step N so the run can be resumed later; `--help` lists all settings.

Loading the finetuned model (the teacher's adapter is the one to use, as in DINO):
```python
import torch
from misc.backbone import load_backbone
from finetuning.model import build_model, load_trainable_state_dict

model = build_model(load_backbone("dinov3_vitl16", "weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"))
load_trainable_state_dict(model, torch.load("weights/finetuned/smoke/checkpoint.pt")["teacher"])
features = model.forward_features(x)  # x: (B, 12, H, W) = R, G, B + 9 extra bands, as finetuning.data.MMEarthS2 returns
```
First version, with known limits: one view per image, no band dropout, settings taken from the literature and
not tuned, and no GEO-Bench evaluation of the finetuned model yet. Plans: `docs/plans/finetuning-*.md`.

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
