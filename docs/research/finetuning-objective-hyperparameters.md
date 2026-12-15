# Research: settings used by DINO-family (fine)tuning papers
- **Date:** 2026-12-15
- **For:** `docs/plans/finetuning-phase3-objective.md` (and the optimiser settings of Phase 4)
- **How:** a research subagent read the arXiv HTML full texts and the official repo configs; the DINOv3 config
  values marked (local) were also read directly from `third_party/dinov3/dinov3/configs/`. Values are as
  reported by the subagent; "not found" means the paper does not state it where we looked.

## Sources
- ExPLoRA (LoRA + continued DINOv2 pretraining on satellite data): arxiv.org/html/2406.10973, App. C.1, C.5, Sec. 5–6
- DINOv2: arxiv.org/html/2304.07193 (Table 16, App. B.1); repo `dinov2/configs/ssl_default_config.yaml`
- DINOv3: arxiv.org/html/2508.10104 (App. C, Sec. 8); repo `configs/ssl_default_config.yaml`,
  `configs/train/dinov3_vit7b16_gram_anchor.yaml`, `dinov3_vit7b16_high_res_adapt.yaml`
- iBOT: arxiv.org/html/2111.07832 (Sec. 3.1–3.2); repo `bytedance/ibot` `main_ibot.py`
- Panopticon (DINOv2 extended to any-sensor multispectral): arxiv.org/html/2503.10845 (Sec. 3.2, App. F.1)
- ChannelViT: arxiv.org/html/2309.16108 (Sec. 3.2, App. A.1, E.1, E.3)

## Findings
| Topic | What the papers use |
|---|---|
| Patch masking | All agree: masking is applied to 50% of the images; the masked share is uniform in 0.1–0.5; block-wise shapes (iBOT, DINOv2, DINOv3 (local), ExPLoRA). The teacher sees unmasked images. |
| Patch loss | Computed on masked patches only, averaged per image over its masked patches (DINOv3 `loss/ibot_patch_loss.py:83-94`, local). |
| CLS : patch weight | 1 : 1 in iBOT, DINOv2, DINOv3 (local). Panopticon lowers the patch term to 0.1. KoLeo 0.1 is added in DINOv2/v3/ExPLoRA. |
| Teacher momentum | DINOv2 and ExPLoRA: 0.994 → 1, cosine over the run (DINOv2 repo default 0.992 → 1). DINOv3: constant 0.999 in the Gram and high-res stages (local). iBOT repo: 0.996 → 1 and advises higher for small batches. |
| Channel dropout | Panopticon: draw the number of channels uniformly, then that many channels uniformly; global views keep 4–13 of 13; RGB is not protected. ChannelViT: keep m ~ Uniform{1..C} channels and rescale the rest by C/m; they did **not** use it during DINO pretraining because it was unstable. Others: none. |
| Optimiser | AdamW everywhere. ExPLoRA: base LR 2e-3 at an effective batch of 1024, no weight decay, warmup + cosine, 200k iterations. DINOv3: LR 4e-4, weight decay 0.04; Gram stage 3e-5; high-res stage 1.25e-5. DINOv2/v3 repos: sqrt LR scaling relative to batch 1024, patch-embed LR × 0.2, gradient clip 3.0 (local). iBOT / Panopticon: 5e-4 × batch / 256. |
| LoRA | Only ExPLoRA: rank 64 on attention Q and V, the last block fully unfrozen, all LayerNorms unfrozen; LoRA on the MLP hurt. Alpha not found. |
| Anchor to a frozen model | No paper has an RGB-feature anchor like ours. Closest: DINOv3 Gram anchoring (patch Gram matrices against an earlier teacher), weight 2 (1.5 in the high-res stage). |
| Small data | ExPLoRA (App. C.5) reports modest gains and overfitting risk below about 50k images. We have 26,797 train tiles. |

## What this means for us
- Masking, the patch-loss form and the 1 : 1 weighting have a clear consensus; adopt them.
- Teacher momentum and channel dropout have two schools each; the plan picks one and says why.
- The anchor weight has no precedent; 1.0 remains a guess to be checked in the smoke run.
- Our LoRA choice (rank 16 on qkv + proj, nothing else unfrozen) is smaller than ExPLoRA's. Decided already
  (parent plan, decision 6); noted here as a known difference, not changed.
- Not verified: Panopticon's and ChannelViT's teacher momentum, Panopticon's weight decay, ExPLoRA's alpha and
  warmup length. DINO-MC and SoftCon were not checked.
