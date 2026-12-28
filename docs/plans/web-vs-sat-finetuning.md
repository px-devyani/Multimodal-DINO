# Plan: Finetune from the DINOv3 web weights and compare with the satellite weights
- **Date:** 2026-12-28
- **Research:** [sat-vs-web-backbone.md](../results/sat-vs-web-backbone.md) (the two models without finetuning),
  [ema999-lora-blocks-ablation.md](../results/ema999-lora-blocks-ablation.md) (the satellite run to compare with)
- **Status:** Done (2026-12-28)

## Goal
- A finetuning run that starts from the web weights (LVD-1689M ViT-L/16), with EMA 0.999 and LoRA on the first 3 blocks. Apart from
  the weights and the RGB normalisation that belongs to them, it has the settings of the finished satellite run.
- A comparison of four models on the same 6 classification and 6 segmentation tasks:

| | Not finetuned | Finetuned (EMA 0.999, 3 LoRA blocks) |
|---|---|---|
| Satellite weights | done | done |
| Web weights | **new** | **new** |

It answers two questions: which start is better after finetuning, and which start gains more from it.

## Out of scope
- Other EMA values, numbers of LoRA blocks or training lengths; training the satellite model again.
- Intervals for classification: `evaluate.py` does not save predictions.
- The Panopticon work.

## Approach
**The code needs a small change first.** Each DINOv3 model expects RGB normalised with the mean and std of its own pretraining: SAT
values for the satellite model, ImageNet values for the web model. These parts always use the SAT values:

| Part | Where |
|---|---|
| Training data | `finetuning/data.py`, `MMEarthS2` |
| kNN check during training | `finetuning/monitor.py`, `load_tiles` |
| Classification features of a finetuned model | `extract_features.py` refuses `--norm` with `--adapter` |
| Segmentation input | `benchmarking/segmentation.py`, `SegmentationTiles` |

Starting `train.py` with the web weights today would run without an error, but on wrongly normalised images.

**Design:** a `--norm sat|imagenet` option in `train.py`, the name `extract_features.py` already has. It is saved in the run's
`config.json`, and both feature scripts read it from there, so a finetuned model cannot be evaluated with the wrong one. Runs without
the setting are read as `sat`, so old runs stay the same. `train.py` stops if the web weights are given with `--norm sat`.

*Alternative:* pick the normalisation from the weights' file name without an option. Less typing, but the choice would not be
visible in the command.

**The run:**
```
python -u finetuning/scripts/train.py --weights weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth --norm imagenet \
    --device cuda --out weights/finetuned/lora3-web-rgbfrozen-nodrop-noanchor-ema999-cuda-10ep --lora-blocks 3 --ema 0.999 \
    --batch-size 64 --steps 3880 --eval-every 388 --save-every 388 --workers 16 \
    --monitor-every 388 --knn-dir /workspace/dataset/geobench/classification_v1.0 --mlflow-experiment ablations
```

All code is changed, committed and pushed on the Mac. The server only pulls it and runs it.

## Files to change
| File | Change | Why |
|---|---|---|
| `benchmarking/data.py` | `RGB_NORMS` moves here from `extract_features.py` | used by training and evaluation |
| `finetuning/data.py` | `MMEarthS2(..., norm="sat")` | training input |
| `finetuning/monitor.py` | `norm` in `Monitor` and `load_tiles` | the kNN check |
| `finetuning/scripts/train.py` | `--norm`; saved, fixed on resume; the check against the weights | |
| `benchmarking/scripts/extract_features.py` | with `--adapter`, the norm of the run's config | classification |
| `benchmarking/segmentation.py` | `rgb_mean`, `rgb_std` in `SegmentationTiles`, as in `GeoBenchS2` | segmentation |
| `benchmarking/scripts/diagnose_segmentation.py` | `--norm` for `--features dino` (folder name gets `-imagenetnorm`); the config's norm for `adapter` | segmentation |
| `finetuning/tests/test_data.py`, `test_monitor.py`, `test_train.py` | new tests | |
| `benchmarking/tests/test_features.py`, `test_segmentation.py` | new tests | |
| `benchmarking/scripts/web-vs-sat-eval.sh` | new | runs the evaluation on the server |
| `README.md` | the option | |
| `docs/results/web-vs-sat-finetuning.md` | new | the result |

## Phases
### Phase 1: Normalisation in training
- [x] Tests first:
  - `MMEarthS2(norm="imagenet")` gives RGB with ImageNet values, and the same extra bands as `sat`; the default is unchanged.
  - The monitor's kNN tiles use the given norm.
  - `train.py` writes `norm` to `config.json`; web weights with `--norm sat` stop with an error; resuming with another norm is refused;
    a run from before `--norm` resumes as `sat`.
- [x] Changes: `benchmarking/data.py`, `finetuning/data.py`, `finetuning/monitor.py`, `train.py`.
- [x] Verify: full test suite. On the Mac, 2 steps with the real web weights.

### Phase 2: Normalisation in the evaluation
- [x] Tests first:
  - `extract_features.py --adapter` uses the config's norm, and `sat` for a config without one.
  - The same for `diagnose_segmentation.py`, plus the folder name of the plain web model.
  - A finetuned model's segmentation input still equals its classification input, with either norm.
- [x] Changes: `extract_features.py`, `segmentation.py`, `diagnose_segmentation.py`, `web-vs-sat-eval.sh`, `README.md`.
- [x] Verify: full test suite. With real web weights, an untrained adapter gives the features of the plain web model.

### Phase 3: Training on the server
- [x] Push (after your OK), pull on the server, copy the web weights there (1.2 GB) and compare the checksum.
- [x] Run the full test suite on the server.
- [x] 20-step trial into a separate folder: speed, memory, and a sensible step-0 kNN.
- [x] Start the run in tmux, with the start confirmed.
- [x] Verify: step 3,880 reached; the config differs from the satellite run only in `weights`, `norm` and `out`. Copy the model to the Mac.

### Phase 4: Evaluation and write-up
- [x] Free disk space (done 2026-12-28).
- [x] Extract features of the plain web model, and of the finetuned web model with 12 bands and with RGB only.
- [x] Score them as before: 3 seeds; segmentation together with the saved satellite features, which gives paired intervals.
- [x] Verify: the plain web model's classification scores match the earlier ones within 0.2 points where they exist (for example
  m-eurosat kNN 95.0); no empty or cut-off feature files.
- [x] Results document with the four models, macro-F1, per-class scores, and the gain from finetuning for each start. Copy the results to the Mac.

## Risks
- **Disk space.** The three new segmentation feature sets need about 60 GB. The volume holds 296 GiB and has held 413 GiB before.
- **One training run per start.** Differences of about 1.5 points or less are within noise.
- **Another GPU for training.** The satellite run was trained on an RTX PRO 6000 and this one runs on an A100. Its effect on the result
  should be small, but it was not measured. All scoring is on the A100 for both.
- **The training losses of the two runs cannot be compared,** because each is measured in its own model's features. Only the task scores can.

## Compute
The satellite run took about 33 minutes on the RTX PRO 6000. The A100 was about three times slower in the evaluation, so I expect
1 to 2 hours; the trial will show it. The evaluation should take about 3 to 4 hours, most of it CloudSEN12.

## Decisions
- Panopticon changes committed first, with the outdated test corrected (user, 2026-12-28).
- Server features of the 0, 6 and 24-block runs and the broken files deleted (user, 2026-12-28).

## Progress log
- **Phase 4 (2026-12-28): done.** Results: [web-vs-sat-finetuning.md](../results/web-vs-sat-finetuning.md). 96 of 96 jobs ok, 108 feature files complete.
  - Deviation: one of the 14 earlier web scores differs by more than 0.2 points (m-bigearthnet linear mAP, +0.29). The probe chose another of two nearly equal
    learning rates for one seed; the features are the same to about 5 digits.
- **Phase 3 (2026-12-28): done, on the A100.** Full suite on the server: 417 passed, 2 skipped. Step 3880 reached in 98 minutes, all weights finite;
  the copy on the Mac has the same checksums. The settings differ from the satellite run's only in weights, `norm` and output folder.
  - m-so2sat validation kNN during training: 49.7 at the start, 47.9 at the end, 47.0 to 50.5 in between (satellite run: 43.7 to 44.0,
    43.6 to 47.1 in between). Only a check during training, not a result.
  - Deviation: the trial had 60 steps, not 20, and a time limit stopped it before its checkpoint; the full run's first save was checked instead.
  - On a new pod, read the MMEarth file once before training (`dd`, 8 parts in parallel, 43 s): the first reads of single rows are very slow.
- **Phase 2 (2026-12-28): done, on the Mac.** 412 passed, 7 skipped (before: 408 passed, 7 skipped; 4 new test cases).
  - With the real web weights, an untrained run gives exactly the features of the plain web model on 8 m-eurosat tiles
    (difference 0; the wrong normalisation would change them by up to 1.8).
  - `web-vs-sat-eval.sh` was only tried as a dry run (18 + 18 feature jobs, 54 probes, 6 comparisons). It scores nothing if a feature
    file is missing or cut off; that check was tried on damaged files.
  - No deviation from the plan.
- **Phase 1 (2026-12-28): done, on the Mac.** 408 passed, 7 skipped (before: 403 passed, 7 skipped; 5 new tests).
  - 2 steps with the real web weights ran on the Mac. The model starts equal to the plain web model (distance 0), and web weights
    without `--norm imagenet` are refused.
  - Deviation: the two lines of `extract_features.py` that move `RGB_NORMS` to `benchmarking/data.py` were changed now, not in Phase 2, so
    that the values are not in two places.
  - One existing test in `test_monitor.py` has a stand-in for `MMEarthS2` that now also takes `norm`. Its checks are the same.
- **Preparation (2026-12-28): done.** The two decisions above are carried out. `/workspace` went from 413 to 296 GiB. Tests on the
  Mac: 403 passed, 7 skipped. Next: Phase 1.
