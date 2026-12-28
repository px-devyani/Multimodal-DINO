# Evaluate the EMA 0.999 runs on 6 classification and 6 segmentation tasks (12 bands and RGB only).
# usage: eval.sh all | trial     Each job logs to $L; a failed job is listed as FAIL and the rest go on.
source /workspace/env.sh; export GEO_BENCH_DIR=/workspace/dataset/geobench OMP_NUM_THREADS=4
export L=results/logs/ema999-eval O=results/ema999-10ep GB2=/workspace/dataset/geobench2 S=teacher-step3880
export B=dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff-fixedrgb OLD=lora3-rgbfrozen-nodrop-noanchor-cuda-10ep
mkdir -p $L $O
RUNS="0 3 6 24"; CLS="m-eurosat m-brick-kiln m-so2sat treesatai benv2 m-bigearthnet"
SEG="cloudsen12:512 fotw:256 m-SA-crop-type:256 burn_scars:512 m-cashew-plant:256 pastis:128"
[ "$1" = trial ] && { RUNS=3; CLS=m-eurosat; SEG=""; }
run(){ echo "lora$1-rgbfrozen-nodrop-noanchor-ema999-cuda-10ep"; }
job(){ n=$1; shift; t0=$SECONDS; "$@" > $L/$n.log 2>&1 && echo "ok $n $((SECONDS-t0))s" || echo "FAIL $n"; }
xc(){ job xc-$1-lora$2-$3 python -u benchmarking/scripts/extract_features.py --task $1 --adapter weights/finetuned/$(run $2) --adapter-bands $3 --device cuda --out features/gpu-fullprecision --gb2-dir $GB2; }
xs(){ job xs-$1-lora$2-$3 python benchmarking/scripts/diagnose_segmentation.py --task $1 --workers 8 --gb2-dir $GB2 --features adapter --adapter weights/finetuned/$(run $2) --adapter-bands $3; }
pr(){ f=$(run $2)-$S$3; X=""; [ $4 != 0 ] && X=--skip-knn; case $1 in m-bigearthnet|benv2|treesatai) X="$X --multilabel";; esac
  rm -rf $O/parts/$1-$f-$4; job pr-$1-lora$2$3-$4 python benchmarking/scripts/evaluate.py --task $1 --features features/gpu-fullprecision/$1/$f --seed $4 $X --out $O/parts/$1-$f-$4; }
cm(){ F="$B-size$2 $OLD-$S-size$2"; for r in 0 3 6 24; do F="$F $(run $r)-$S-rgbonly-size$2 $(run $r)-$S-size$2"; done
  job cm-$1 python benchmarking/scripts/compare_segmentation.py --task $1 --features $F --results $O/segmentation; }
export -f run job xc xs pr cm
echo "$(date) start $1"
if [ "$1" = all ]; then
  while ! grep -q 'end lora24' results/logs/ema999-queue.log && pgrep -f run-ema999-queue.sh > /dev/null; do sleep 10; done; echo "$(date) training ended"
  for r in $RUNS; do python - $(run $r) <<'P' || { echo "FAIL run lora$r not finished"; echo ALLDONE; exit 1; }
import sys, torch; s = torch.load(f"weights/finetuned/{sys.argv[1]}/checkpoint.pt", map_location="cpu")["step"]; print(sys.argv[1], s); sys.exit(s != 3880)
P
  done
fi
for t in $SEG; do for r in $RUNS; do for b in all rgb; do echo "xs ${t%:*} $r $b"; done; done; done | xargs -r -P 2 -I{} bash -c '{}' &
{ for t in $CLS; do for r in $RUNS; do for b in all rgb; do echo "xc $t $r $b"; done; done; done; } | xargs -P 8 -I{} bash -c '{}' &
wait
echo "$(date) features done"
{ for t in $CLS; do for r in $RUNS; do for b in "''" -rgbonly; do for s in 0 1 2; do echo "pr $t $r $b $s"; done; done; done; done; } | xargs -P 5 -d '\n' -I{} bash -c '{}' &
if [ -n "$SEG" ]; then cm cloudsen12 512 & (for t in ${SEG#* }; do cm ${t%:*} ${t#*:}; done) & fi
wait
for t in $CLS; do mkdir -p $O/$t; cp $O/parts/$t-*/$t/*.json $O/$t/; done
(head -qn1 $O/parts/*/summary.csv | head -1; tail -qn+2 $O/parts/*/summary.csv) > $O/summary.csv
echo "$(date) $(wc -l < $O/summary.csv) summary lines"; echo ALLDONE
