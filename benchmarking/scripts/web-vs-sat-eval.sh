# Evaluate the plain and the finetuned web model on 6 classification and 6 segmentation tasks, on the GPU server.
# usage: bash benchmarking/scripts/web-vs-sat-eval.sh     DRY=1 prints the commands instead of running them.
# Segmentation is compared with the saved features of the satellite models; their classification scores exist already.
# Each job logs to $L. If the features of any job fail or are damaged, nothing is scored.
[ -f /workspace/env.sh ] && source /workspace/env.sh
export GEO_BENCH_DIR=/workspace/dataset/geobench OMP_NUM_THREADS=4 GB2=/workspace/dataset/geobench2
export L=results/logs/web-vs-sat-eval O=results/web-vs-sat FEATURES=features/gpu-fullprecision
RUN=lora3-web-rgbfrozen-nodrop-noanchor-ema999-cuda-10ep STEP=3880
SAT=dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff-fixedrgb
SAT_RUN=lora3-rgbfrozen-nodrop-noanchor-ema999-cuda-10ep-teacher-step3880
export ADAPTER=weights/finetuned/$RUN WEB_WEIGHTS=weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
WEB=dinov3_vitl16-dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd-fixedrgb-imagenetnorm WEB_RUN=$RUN-teacher-step$STEP
CLS="m-eurosat m-brick-kiln m-so2sat treesatai benv2 m-bigearthnet"
SEG="cloudsen12:512 fotw:256 m-SA-crop-type:256 burn_scars:512 m-cashew-plant:256 pastis:128"

job() { # name, command
  name=$1; shift
  if [ -n "$DRY" ]; then echo "$name: $*"; return; fi
  start=$SECONDS; "$@" > $L/$name.log 2>&1 && echo "ok $name $((SECONDS - start))s" || echo "FAIL $name"
}
classification_features() { # task, plain|all|rgb
  if [ $2 = plain ]; then model="--fixed-rgb --norm imagenet --weights $WEB_WEIGHTS"; else model="--adapter $ADAPTER --adapter-bands $2"; fi
  job cls-$1-$2 python benchmarking/scripts/extract_features.py --task $1 $model --device cuda --out $FEATURES --gb2-dir $GB2
}
segmentation_features() { # task, plain|all|rgb
  if [ $2 = plain ]; then model="--features dino --norm imagenet --weights $WEB_WEIGHTS"; else model="--features adapter --adapter $ADAPTER --adapter-bands $2"; fi
  job seg-$1-$2 python benchmarking/scripts/diagnose_segmentation.py --task $1 $model --workers 8 --gb2-dir $GB2
}
probe() { # task, feature folder, seed
  options=""; [ $3 != 0 ] && options=--skip-knn
  case $1 in m-bigearthnet | benv2 | treesatai) options="$options --multilabel" ;; esac
  job probe-$1-$2-$3 python benchmarking/scripts/evaluate.py --task $1 --features $FEATURES/$1/$2 --seed $3 $options --out $O/parts/$1-$2-$3
}
compare() { # task, input size
  tags=""; for model in $SAT $SAT_RUN-rgbonly $SAT_RUN $WEB $WEB_RUN-rgbonly $WEB_RUN; do tags="$tags $model-size$2"; done
  job compare-$1 python benchmarking/scripts/compare_segmentation.py --task $1 --features $tags --results $O/segmentation
}
stop() { echo "STOPPED: $1"; exit 1; }
export -f job classification_features segmentation_features probe

if [ -z "$DRY" ]; then
  [ -e $O/parts ] && stop "$O already has scores"
  mkdir -p $L $O
  python - $ADAPTER $STEP <<'P' || stop "the training run is not finished, or its normalisation is wrong"
import json, sys, torch
run, step = sys.argv[1], int(sys.argv[2])
norm, done = json.load(open(f"{run}/config.json"))["norm"], torch.load(f"{run}/checkpoint.pt", map_location="cpu")["step"]
print(run, "norm", norm, "step", done)
sys.exit(norm != "imagenet" or done != step)
P
fi

echo "$(date) features"
{
  for task in $SEG; do for model in plain all rgb; do echo "segmentation_features ${task%:*} $model"; done; done | xargs -P 2 -I{} bash -c '{}' &
  for task in $CLS; do for model in plain all rgb; do echo "classification_features $task $model"; done; done | xargs -P 6 -I{} bash -c '{}' &
  wait
} | if [ -n "$DRY" ]; then cat; else tee $L/features.txt; fi

if [ -z "$DRY" ]; then
  grep -q ^FAIL $L/features.txt && stop "feature extraction failed"
  # A full disk leaves cut-off files that the scripts above would take for finished ones.
  python - $FEATURES "$WEB $WEB_RUN $WEB_RUN-rgbonly" "$CLS" "$SEG" <<'P' || stop "missing or damaged features"
import sys
import numpy as np
folder, models, cls, seg = sys.argv[1], *(a.split() for a in sys.argv[2:])
bad, good = [], 0
for split in ("train", "valid", "test"):
    paths = [f"{folder}/{task}/{m}/{split}.npz" for task in cls for m in models]
    paths += [f"features/segmentation/{t}/{m}-size{size}/{split}.npy" for t, size in (s.split(":") for s in seg) for m in models]
    for path in paths:
        try:
            data = np.load(path, mmap_mode="r")  # fails on a cut-off .npy
            if path.endswith(".npz"):
                assert all(len(data[k]) for k in data.files)  # reads it, checksums included
            good += 1
        except Exception as error:
            bad.append(f"{path}: {error!r}")
print(good, "feature files are complete;", len(bad), "are not", *bad, sep="\n")
sys.exit(bool(bad))
P
fi

echo "$(date) scores"
for task in $CLS; do for model in $WEB $WEB_RUN $WEB_RUN-rgbonly; do for seed in 0 1 2; do
  echo "$task $model $seed"
done; done; done | xargs -P 5 -L 1 bash -c 'probe "$@"' _ &
compare cloudsen12 512 &
(for task in ${SEG#* }; do compare ${task%:*} ${task#*:}; done) &
wait
[ -n "$DRY" ] && exit
(head -qn 1 $O/parts/*/summary.csv | head -1; tail -qn +2 $O/parts/*/summary.csv) > $O/summary.csv
echo "$(date) $(wc -l < $O/summary.csv) summary lines; $(ls $O/segmentation/*.json | wc -l) of 6 segmentation tasks"
echo ALLDONE
