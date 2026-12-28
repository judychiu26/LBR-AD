#!/bin/bash
# MVTec AD, VisA, MPDD, BTAD, MVTec AD 2 (20,000 iterations); Real-IAD Variety (50,000);
# ADNet and MANTA-Tiny (100,000). Three runs of the 448 baseline and of LBR.
set -e; source scripts/common.sh
declare -A ROOT=([mvtec]=$DATA/MVTec [visa]=$DATA/VisA_pytorch/1cls [mpdd]=$DATA/MPDD [btad]=$DATA/btad/BTech_Dataset_transformed [mvtec2]=$DATA/mvtec2)
for d in mvtec visa mpdd btad mvtec2; do for s in 1 2 3; do
  train --dataset $d --data_root ${ROOT[$d]} --layer_res $U448 --total_iters 20000 --seed $s --save_dir runs/$d/baseline448_run$s
  train --dataset $d --data_root ${ROOT[$d]} --layer_res $LBR  --total_iters 20000 --seed $s --save_dir runs/$d/lbr_run$s
done; done
for s in 1 2 3; do
  train --dataset variety --data_root $DATA/Real-IAD_Variety --layer_res $U448 --seed $s --save_dir runs/variety/baseline448_run$s
  train --dataset variety --data_root $DATA/Real-IAD_Variety --layer_res $LBR  --seed $s --save_dir runs/variety/lbr_run$s
  train --dataset adnet --data_root $DATA/ADNet --layer_res $U448 --total_iters 100000 --seed $s --save_dir runs/adnet/baseline448_run$s
  train --dataset adnet --data_root $DATA/ADNet --layer_res $LBR  --total_iters 100000 --seed $s --save_dir runs/adnet/lbr_run$s
  train --dataset manta --data_root $DATA/MANTA_tiny_views --layer_res $U448 --total_iters 100000 --seed $s --save_dir runs/manta/baseline448_run$s
  train --dataset manta --data_root $DATA/MANTA_tiny_views --layer_res $LBR  --total_iters 100000 --seed $s --save_dir runs/manta/lbr_run$s
done
# VisA uniform 896 (runs 1-2)
for s in 1 2; do
  train --dataset visa --data_root ${ROOT[visa]} --layer_res $U896 --total_iters 20000 --seed $s --save_dir runs/visa/uniform896_run$s
done
# Real-IAD Variety controls (runs 1-2): uniform 896, reversed assignment (layers 2-6 at 896, 7-9 at 448),
# both views averaged in every layer
for s in 1 2; do
  train --dataset variety --data_root $DATA/Real-IAD_Variety --layer_res $U896 --seed $s --save_dir runs/variety/uniform896_run$s
  train --dataset variety --data_root $DATA/Real-IAD_Variety --layer_res 2:896,3:896,4:896,5:896,6:896,7:448,8:448,9:448 --seed $s --save_dir runs/variety/reversed_split_run$s
  train --dataset variety --data_root $DATA/Real-IAD_Variety --layer_res $U896 --mix_views --seed $s --save_dir runs/variety/mix_run$s
  train --dataset adnet --data_root $DATA/ADNet --layer_res $U896 --total_iters 100000 --seed $s --save_dir runs/adnet/uniform896_run$s
done
# ADNet nested subsets (one run): chain c, n of the 380 categories; iterations scale with n
# so that every category is seen as often as in the full model (100,000 x n / 380)
for c in 1 2; do for n in 47 95 190; do
  it=$(( (100000 * n + 190) / 380 ))
  for L in $U448 $LBR; do tag=$([ $L = $LBR ] && echo lbr || echo baseline448)
    train --dataset adnet --data_root $DATA/ADNet --category_list configs/adnet_subsets/chain${c}_n${n}.txt \
      --layer_res $L --total_iters $it --seed 1 --save_dir runs/adnet_subsets/${tag}_chain${c}_n${n}
  done
done; done
# Evaluation (kappa = 1%) of every model above; the model settings are read from the checkpoint
ev() { python tools/test.py --encoder_weight "$W" "$@"; }
for d in mvtec visa mpdd btad mvtec2; do for r in runs/$d/*/; do
  ev --dataset $d --data_root ${ROOT[$d]} --checkpoint $r/checkpoint.pth --out results_new/benchmarks/$d/$(basename $r)
done; done
for r in runs/variety/*/; do   # maskless defective test images are evaluated as normal (configs/variety_nomask_test.txt)
  ev --dataset variety --data_root $DATA/Real-IAD_Variety --checkpoint $r/checkpoint.pth --out results_new/variety/$(basename $r)
done
for r in runs/adnet/*/; do
  ev --dataset adnet --data_root $DATA/ADNet --checkpoint $r/checkpoint.pth --out results_new/adnet/$(basename $r)
done
for r in runs/manta/*/; do
  ev --dataset manta --data_root $DATA/MANTA_tiny_views --checkpoint $r/checkpoint.pth --out results_new/manta/$(basename $r)
done
for r in runs/adnet_subsets/*/; do n=$(basename $r)   # e.g. lbr_chain1_n47: evaluated on the categories of its subset
  list=configs/adnet_subsets/$(echo $n | sed -E 's/^[a-z0-9]+_(chain[0-9]+_n[0-9]+)$/\1/').txt
  ev --dataset adnet --data_root $DATA/ADNet --category_list $list --checkpoint $r/checkpoint.pth --out results_new/adnet/subsets/$n
done
