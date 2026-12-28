# Re-score plain DINOv3 and the EMA 0.994 run from cached features (Phase 3): 6 tasks x 3 feature sets x 3 seeds = 54 jobs.
source /workspace/env.sh; export OMP_NUM_THREADS=4
export L=results/logs/ema999-baselines O=results/ema999-10ep-baselines
mkdir -p $L $O
pr(){ X=""; [ $3 != 0 ] && X=--skip-knn; case $1 in m-bigearthnet|benv2|treesatai) X="$X --multilabel";; esac
  n=$1-$2-$3; python benchmarking/scripts/evaluate.py --task $1 --features features/gpu-fullprecision/$1/$2 --seed $3 $X --out $O/parts/$n > $L/$n.log 2>&1 && echo "ok $n" || echo "FAIL $n"; }
export -f pr
F=lora3-rgbfrozen-nodrop-noanchor-cuda-10ep-teacher-step3880
for t in m-eurosat m-brick-kiln m-so2sat treesatai benv2 m-bigearthnet; do for f in dinov3_vitl16-dinov3_vitl16_pretrain_sat493m-eadcf0ff-fixedrgb $F $F-rgbonly; do for s in 0 1 2; do echo "pr $t $f $s"; done; done; done | xargs -P 6 -d '\n' -I{} bash -c '{}'
(head -qn1 $O/parts/*/summary.csv | head -1; tail -qn+2 $O/parts/*/summary.csv) > $O/summary.csv
echo BASEDONE
