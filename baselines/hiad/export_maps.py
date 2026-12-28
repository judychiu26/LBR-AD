"""Export HiAD anomaly maps, one npz per category, for scoring with eval_maps.py.

Run from the HiAD checkout (it imports the `hiad` package):

    cd path/to/HiAD
    python path/to/LBR-AD/baselines/hiad/export_maps.py --method dinomaly \
        --meta hiad_data/RealIAD/uni/test.jsonl --ckpt hiad_results/dinomaly_RealIAD/ckpt/uni \
        --out hiad_results/dinomaly_RealIAD/maps512 --gpus 0 --chunk 400

Inference is HiAD's own trainer.inference(return_results_only=True): no
normalization and no metrics; each map is HiAD's final full-image output
(patch and thumbnail fused, HiAD's own smoothing) at the detection size. Maps
are resized to 512 x 512 (the first resize of the 448 protocol) and stored as
float16. Images are processed in chunks so that host memory stays bounded;
since nothing is normalized across images, chunking does not change any map.
Finished categories are skipped, so the export can be resumed.
"""

import argparse
import copy
import gc
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from easydict import EasyDict

sys.path.insert(0, os.getcwd())
from hiad.detectors import HRDinomaly, HRINPFormer  # noqa: E402
from hiad.trainer import HRTrainer  # noqa: E402
from hiad.utils.base import read_meta_file  # noqa: E402
from hiad.utils.split_and_gather import HRSample  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=["dinomaly", "inpformer"])
    ap.add_argument("--meta", required=True, help="test.jsonl of the multi-class split")
    ap.add_argument("--ckpt", required=True, help="checkpoint folder of the trained model (contains tasks.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--save_size", default=512, type=int)
    ap.add_argument("--chunk", default=400, type=int)
    a = ap.parse_args()
    assert os.path.isfile(os.path.join(a.ckpt, "tasks.json")), f"{a.ckpt}/tasks.json not found (training not finished?)"
    os.makedirs(a.out, exist_ok=True)

    targs = json.load(open(os.path.join(a.ckpt, "args.json")))

    def load_cfg(p):
        return EasyDict(yaml.load(open(os.path.join(a.ckpt, os.path.basename(p))), Loader=yaml.FullLoader))
    patch_cfg = load_cfg(targs["detector_config_path"])
    if targs.get("use_thumbnail", True):
        th_cfg = load_cfg(targs["thumbnail_config"]) if targs.get("thumbnail_config") else copy.deepcopy(patch_cfg)
        th_cfg.thumbnail_size = targs["thumbnail_size"] if targs.get("thumbnail_size") is not None else targs["patch_size"]
        config = EasyDict(patch=patch_cfg, thumbnail=th_cfg)
    else:
        config = EasyDict(patch=patch_cfg)
    config.patch.patch_size = targs["patch_size"]

    meta = read_meta_file(a.meta)
    root = os.path.dirname(os.path.dirname(os.path.abspath(a.meta)))
    cats = sorted(set(s["clsname"] for s in meta))
    print(f"[{a.method}] test images {len(meta)}, categories {len(cats)}, image_size {targs['image_size']}, chunk {a.chunk}", flush=True)
    detector = {"dinomaly": HRDinomaly, "inpformer": HRINPFormer}[a.method]
    for ci, c in enumerate(cats):
        out = os.path.join(a.out, f"maps{a.save_size}_{c}.npz")
        if os.path.exists(out):
            print(f"[skip] {c}: {out} exists", flush=True)
            continue
        cm = [s for s in meta if s["clsname"] == c]
        samples = [HRSample(image=os.path.join(root, s["filename"]),
                            mask=os.path.join(root, s["mask"]) if "mask" in s else None,
                            image_size=targs["image_size"], clsname=s["clsname"],
                            label=s["label"], label_name=s["label_name"]) for s in cm]
        n = 0
        while os.path.exists(os.path.join(a.out, "log", f"{c}_try{n}")):
            n += 1
        log_root = os.path.join(a.out, "log", f"{c}_try{n}")
        all_m, all_s, orig = [], [], None
        for k, i in enumerate(range(0, len(samples), a.chunk)):
            part = samples[i:i + a.chunk]
            lr = os.path.join(log_root, f"part{k:02d}")
            os.makedirs(lr)
            trainer = HRTrainer(batch_size=targs["batch_size"], tasks=None, checkpoint_root=a.ckpt, log_root=lr, vis_root=None,
                                seed=targs["seed"], detector_class=detector, config=config,
                                early_stop_epochs=targs["early_stop_epochs"])
            scores, maps = trainer.inference(test_samples=part, gpu_ids=[int(g) for g in a.gpus.split(",")],
                                             return_results_only=True)
            assert len(maps) == len(part) and len(scores) == len(part), f"{c} part {k}: {len(maps)} maps for {len(part)} images"
            if orig is None:
                orig = np.asarray(maps[0]).shape
            for x in maps:
                all_m.append(F.interpolate(torch.as_tensor(np.asarray(x, dtype=np.float32))[None, None], size=a.save_size,
                                           mode="bilinear", align_corners=False)[0, 0].numpy().astype(np.float16))
            all_s.extend(np.asarray(scores, dtype=np.float32).tolist())
            del trainer, scores, maps
            gc.collect()
            torch.cuda.empty_cache()
        m = np.stack(all_m)
        np.savez(out + ".tmp.npz", maps=m, hiad_score=np.asarray(all_s, dtype=np.float32),
                 filename=np.array([s["filename"] for s in cm]), mask=np.array([s.get("mask", "") for s in cm]),
                 clsname=np.array([s["clsname"] for s in cm]), label=np.array([s["label"] for s in cm]),
                 orig_map_size=np.array(orig))
        os.rename(out + ".tmp.npz", out)
        print(f"[saved {ci + 1}/{len(cats)}] {c}  maps {m.shape}  original map size {orig}", flush=True)
        del all_m, m
        gc.collect()
    print("[export done]", flush=True)


if __name__ == "__main__":
    main()
