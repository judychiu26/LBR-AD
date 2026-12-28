# Shared settings; edit the dataset paths. Run every script from the repository root.
export DATA=${DATA:-data}
export W=${W:-weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth}
export LBR="2:448,3:448,4:448,5:448,6:448,7:896,8:896,9:896"     # layers 2-6 at 448, 7-9 at 896
export U448="2:448,3:448,4:448,5:448,6:448,7:448,8:448,9:448"
export U672="2:672,3:672,4:672,5:672,6:672,7:672,8:672,9:672"
export U896="2:896,3:896,4:896,5:896,6:896,7:896,8:896,9:896"
train() { python tools/train.py --encoder_weight "$W" "$@"; }
