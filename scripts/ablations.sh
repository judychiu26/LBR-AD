#!/bin/bash
# Real-IAD ablations, decoder controls, attention-mechanism controls and other controls. Each varies one setting of the default model;
# run them for the 448 baseline and for LBR (seeds 1-3 for the three-run rows, seed 1 otherwise).
set -e; source scripts/common.sh
D="--dataset realiad --data_root $DATA/Real-IAD"
for L in $U448 $LBR; do tag=$([ $L = $LBR ] && echo lbr || echo baseline448)
  for s in 1 2 3; do
    train $D --layer_res $L --seed $s --lambda_mode zero                                   --save_dir runs/ablation/${tag}_lambda0_run$s
    train $D --layer_res $L --seed $s --objective kview --views 1 --hm_factor 0.1          --save_dir runs/ablation/${tag}_views1_factor0.1_run$s
    train $D --layer_res $L --seed $s --objective kview --views 2 --hm_factor 0.01         --save_dir runs/ablation/${tag}_views2_factor0.01_run$s
    train $D --layer_res $L --seed $s --views 2                                            --save_dir runs/ablation/${tag}_views2_factor0.1_dsr_run$s
    train $D --layer_res $L --seed $s --objective kview --views 3 --hm_factor 0.1          --save_dir runs/ablation/${tag}_views3_factor0.1_run$s
    train $D --layer_res $L --seed $s --objective kview --views 1 --hm_factor 0.01 --batch_size 16 --save_dir runs/ablation/${tag}_batch16_run$s
    train $D --layer_res $L --seed $s --objective kview --views 1 --hm_factor 0.1 --batch_size 16 --amsgrad --save_dir runs/ablation/${tag}_dinomaly_recipe_run$s
  done
  train $D --layer_res $L --seed 1 --lambda_mode dynamic  --save_dir runs/ablation/${tag}_lambda_learned_gate_run1
  train $D --layer_res $L --seed 1 --clc after_fusion     --save_dir runs/ablation/${tag}_clc_average_then_ln_run1
  train $D --layer_res $L --seed 1 --clc none             --save_dir runs/ablation/${tag}_clc_no_ln_run1
  # decoder controls (one run each, all four trained on one RTX 5090): attention x {single view, DSR}.
  # dla_single repeats the default configuration on that machine; dla_dsr uses two views (DSR) and, for LBR,
  # is the same run as ablation/lbr_views2_factor0.1_dsr_run1.
  train $D --layer_res $L --seed 1 --attention linear            --save_dir runs/decoder/${tag}_linear_single_run1
  train $D --layer_res $L --seed 1 --attention linear --views 2  --save_dir runs/decoder/${tag}_linear_dsr_run1
  train $D --layer_res $L --seed 1                               --save_dir runs/decoder/${tag}_dla_single_run1
  train $D --layer_res $L --seed 1 --views 2                     --save_dir runs/decoder/${tag}_dla_dsr_run1
done
# DSR with batch 4 (eight reconstructions per step, as many as the default batch of 8 with one view), LBR, three runs
for s in 1 2 3; do
  train $D --layer_res $LBR --seed $s --views 2 --batch_size 4 --save_dir runs/ablation/lbr_views2_factor0.1_dsr_batch4_run$s
done
train $D --layer_res $LBR --seed 1 --groups 0,1,2,3,4/5,6,7 --save_dir runs/ablation/lbr_groups_2-6_7-9_run1
train $D --layer_res 2:448,3:448,4:672,5:672,6:896,7:896,8:896,9:896 --seed 1 --save_dir runs/ablation/lbr_shallow448_2-3_672_4-5_run1
# Attention-mechanism controls (LBR, three runs; results/realiad/mechanism/): context including the token
# itself, full-width context, no per-head RMSNorm, linear attention with per-head RMSNorm
for s in 1 2 3; do
  for v in include_self full_qk no_head_norm; do
    train $D --layer_res $LBR --seed $s --dla_variant $v --save_dir runs/mechanism/lbr_${v}_run$s
  done
  train $D --layer_res $LBR --seed $s --attention linear_rmsnorm --save_dir runs/mechanism/lbr_linear_rmsnorm_run$s
done
# Real-IAD controls (two runs each; results/realiad/controls/)
for s in 1 2; do
  train $D --layer_res $LBR --seed $s --dla_variant self_v    --save_dir runs/controls/dla_self_value_run$s
  train $D --layer_res $LBR --seed $s --dla_variant zero_self --save_dir runs/controls/dla_zero_subtraction_run$s
  # both views (448 and 896, averaged) in every layer
  train $D --layer_res $U896 --mix_views --seed $s --save_dir runs/controls/both_views_every_block_run$s
  # layers 2-6 at 896 and 7-9 at 448 (the LBR assignment reversed)
  train $D --layer_res 2:896,3:896,4:896,5:896,6:896,7:448,8:448,9:448 --seed $s --save_dir runs/controls/reversed_split_run$s
  # 896 only in layers 2-4
  train $D --layer_res 2:896,3:896,4:896,5:448,6:448,7:448,8:448,9:448 --seed $s --save_dir runs/controls/high_res_blocks2to4_run$s
  # all layers at 448, but the 448 view is downsampled from the 896 crop; decoder grid 28 x 28 or 56 x 56
  train $D --layer_res $U448 --input_res 896 --grid_res 448 --seed $s --save_dir runs/controls/crop448_from896_grid28_run$s
  train $D --layer_res $U448 --input_res 896 --grid_res 896 --seed $s --save_dir runs/controls/crop448_from896_grid56_run$s
done
# The HomoAD reproduction (results/realiad/homoad_reproduction/) was trained with a separate
# implementation that is not part of this repository.
# Evaluation (kappa = 1%) of every model above; the model settings are read from the checkpoint
for r in runs/ablation/*/ runs/decoder/*/ runs/mechanism/*/ runs/controls/*/; do
  python tools/test.py $D --checkpoint $r/checkpoint.pth --encoder_weight $W \
    --out results_new/realiad/$(basename $(dirname $r))/$(basename $r)
done
