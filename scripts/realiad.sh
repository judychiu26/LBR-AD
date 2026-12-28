#!/bin/bash
# Real-IAD: main models (three runs each), resolution study, split sweep, kappa, Dinomaly reproduction.
set -e; source scripts/common.sh
D="--dataset realiad --data_root $DATA/Real-IAD"
for s in 1 2 3; do
  train $D --layer_res $U448 --seed $s --save_dir runs/realiad/baseline448_run$s
  train $D --layer_res $U896 --seed $s --save_dir runs/realiad/uniform896_run$s
  train $D --layer_res $LBR  --seed $s --save_dir runs/realiad/lbr_run$s
done
# Split sweep: layers 2..k+1 at 448, the rest at 896 (k = 5 is LBR, k = 0 uniform 896, k = 8 uniform 448)
for s in 1 2 3; do for k in 1 2 3 4 6 7; do
  L=$(python -c "print(','.join(f'{l}:{448 if l <= $k + 1 else 896}' for l in range(2, 10)))")
  train $D --layer_res $L --seed $s --save_dir runs/realiad/split_k${k}_run$s
done; done
# Resolution study (one run): uniform 672; layers 2-5 at 448 with 6-9 at 672 or 896; reversed assignment
# (layers 2-5 at 896, 6-9 at 448). Its uniform 448 and 896 rows are run 1 of the main models.
train $D --layer_res $U672 --seed 1 --save_dir runs/realiad/uniform672_run1
train $D --layer_res 2:448,3:448,4:448,5:448,6:672,7:672,8:672,9:672 --seed 1 --save_dir runs/realiad/shallow448_deep672_run1
train $D --layer_res 2:448,3:448,4:448,5:448,6:896,7:896,8:896,9:896 --seed 1 --save_dir runs/realiad/shallow448_deep896_run1
train $D --layer_res 2:896,3:896,4:896,5:896,6:448,7:448,8:448,9:448 --seed 1 --save_dir runs/realiad/shallow896_deep448_run1
# Evaluation (kappa = 1% and 0.1%)
for r in runs/realiad/*/; do n=$(basename $r)
  python tools/test.py --dataset realiad --data_root $DATA/Real-IAD --checkpoint $r/checkpoint.pth --encoder_weight $W --out results_new/realiad/$n
done
for n in {baseline448,uniform896,lbr}_run{1,2,3}; do
  python tools/test.py --dataset realiad --data_root $DATA/Real-IAD --checkpoint runs/realiad/$n/checkpoint.pth --encoder_weight $W \
    --kappa 0.001 --out results_new/realiad/kappa0.001/$n
done
# Dinomaly with the DINOv3 encoder (448 input, batch 16); run 2 stopped with a NaN loss, runs 1 and 3 are reported
for s in 1 2 3; do
  python baselines/dinomaly_dinov3/train.py --data_root $DATA/Real-IAD --encoder_weight $W --seed $s \
    --save_dir runs/baselines/dinomaly_dinov3_run$s || echo "dinomaly run $s stopped"
done
