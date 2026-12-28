# HiAD baseline

HiAD is run from its official code (https://github.com/cnulab/HiAD), which is not included
here. Its maps are exported and scored with the evaluation protocol used for every other
method (center 448 crop of the 512-resized full image, 256 x 256 maps, 5 x 5 Gaussian with
sigma 4, top-1% image score).

Settings used in the paper: DINOv3 ViT-B/16 (`configs/dinomaly.yaml` / `configs/inpformer.yaml`
with the DINOv3 weight path set), 896 detection resolution, 448 patches, 448 thumbnail,
4 detectors, batch 16, early stopping after 4 epochs, seed 42, all categories trained
together (multi-class).

```bash
# 1. meta files
python baselines/hiad/make_meta.py --dataset realiad --data_root data/Real-IAD --out hiad_data/RealIAD
python baselines/hiad/make_meta.py --dataset folder  --data_root data/MVTec    --out hiad_data/MVTec

# 2. training (inside the HiAD checkout)
#    MVTec AD, VisA, MPDD, BTAD: the official runs/run_dinomaly.py or runs/run_inpformer.py
#    Real-IAD: a train-only copy of run_dinomaly.py (HiAD's built-in test inference on
#    114,585 images is skipped; maps are exported per category in step 3 instead)
python path/to/LBR-AD/baselines/hiad/make_trainonly.py --hiad_dir .
python runs/run_dinomaly_trainonly.py --data_root hiad_data/RealIAD --category uni \
    --image_size 896 --patch_size 448 --thumbnail_size 448 --detector_number 4 \
    --detector_config_path configs/dinomaly.yaml --thumbnail_config configs/dinomaly.yaml \
    --gpus 0 --checkpoint_root hiad_results/dinomaly_RealIAD/ckpt \
    --log_root hiad_results/dinomaly_RealIAD/log --vis_root hiad_results/dinomaly_RealIAD/vis

# 3. map export (inside the HiAD checkout)
python path/to/LBR-AD/baselines/hiad/export_maps.py --method dinomaly \
    --meta hiad_data/RealIAD/uni/test.jsonl --ckpt hiad_results/dinomaly_RealIAD/ckpt/uni \
    --out hiad_results/dinomaly_RealIAD/maps512 --gpus 0

# 4. scoring (from LBR-AD)
python baselines/hiad/eval_maps.py --maps path/to/HiAD/hiad_results/dinomaly_RealIAD/maps512 \
    --out results/hiad/dinomaly_realiad_run1.csv
```

The reported Real-IAD run was scored category by category with the same evaluator and the
per-category values were rounded to two decimals before averaging, which is why
[`results/hiad/dinomaly_realiad_run1.csv`](../../results/hiad/dinomaly_realiad_run1.csv) lists four decimals. HiAD with INP-Former was not
run on Real-IAD.
