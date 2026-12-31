# Naming the crop of SAM 3 segments from 12 Sentinel-2 bands

- **Date:** 2026-12-31 20:25
- **Plan:** [docs/plans/segment-crop-naming.md](../plans/segment-crop-naming.md)
- **Status:** Partially done

## Goal
Outline fields with SAM 3, then compare three small models that name the crop of each outline from the 12 bands: A (band mean and spread), B (masked CNN),
C (pixel transformer). Compare them with DINOv3 on whole images.

## What changed
- SAM 3 can outline the fields of all tiles from a grid of points; the outlines of all 5,000 tiles exist (`3bf3131`).
- Outlines become the inputs of A, B and C; the three models and a script that compares them exist (`e4380e0`).
- The comparison was started on the server but ended when the pod was switched off. Its settings for A, B and C with 1 layer are known.
- Whole-image mIoU and F1 of A and DINOv3 are recorded in the plan. DINOv3 is ahead: test mIoU 31.9 to 37.2, against 27.4 for A.

## Important files edited
| File | What changed and why |
|---|---|
| `benchmarking/sam3.py` | Masks from a grid of points; masks to one segment number per pixel |
| `benchmarking/scripts/predict_sam3_segments.py` | New: outlines all tiles, continues after a stop |
| `benchmarking/segment_data.py` | New: crop of a segment and the three inputs |
| `benchmarking/segment_models.py` | New: the three models, one training loop |
| `benchmarking/scripts/name_segments.py` | New: picks settings, trains, scores, writes tables and maps |
| `docs/plans/segment-crop-naming.md` | Progress, results so far, how to resume |

## Decisions and trade-offs
- The crop of a segment is the most common label inside it; SAM 3's own names from text prompts were almost never right.
- 100 epochs and learning rate 1e-2 were added to the settings tried, for all models, because A learns slowly.
- Whole-image scores come from scripts outside git (`results/segments/image_a.py`, `image_bc.py`), as the user chose not to change `name_segments.py` for now.
- `name_segments.py` writes only at its end, which cost the scores of this run.

## Tests
- New: 10 in `test_sam3.py`, 16 in `test_segment_data.py`, 29 in `test_segment_models.py`, 8 in `test_name_segments.py`.
- `.venv/bin/pytest -q` on `misc/tests`, `benchmarking/tests`, `finetuning/tests`: 571 passed, 7 skipped on the Mac; 575 passed, 2 skipped, 1 failed on the
  server (`test_thinning_a_diagonal_edge_leaves_a_connected_staircase`, failing there since before this session). Only documents changed after that.

## Follow-ups / open issues
- Resume on the server as listed in the plan: settings of C with 2 layers, then whole-image scores of B and C.
- Models chose the longest training tried; more epochs may help.
- Results document and README lines (rest of Phase 4).
- The server's network disk was slow at the end: several minutes to load the libraries.
