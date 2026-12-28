"""Evaluate a trained model under the common protocol.

Every model reads its own input (448 or 896 crop), and every anomaly map is
compared with the same ground truth: the mask resized to 512, center-cropped
to 448 and resized to 256 x 256.

    python tools/test.py --dataset realiad --data_root data/Real-IAD \
        --checkpoint runs/realiad_lbr_run1/checkpoint.pth --out results/realiad/lbr_run1

writes <out>.csv (one row per category and a MEAN row; metrics in [0, 1]) and
<out>_perimage.csv (image score, defect area and peak scores per test image).
`--kappa 0.001` gives the 0.1% image score. Checkpoints written by the earlier
training scripts load directly; pass their resolution assignment with
--layer_res (and --lambda_mode etc. for the controls).
"""

import argparse
import csv
import os
import re
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lbr.data import CONFIG_DIR, TestSet, category_list, get_transforms, load_nomask  # noqa: E402
from lbr.evaluation import (METRICS, anomaly_map, category_metrics, gaussian_kernel, image_score,  # noqa: E402
                            mask_to_map_grid)
from lbr.model import build_model, load_checkpoint, parse_layer_res  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True,
                   choices=["realiad", "variety", "mvtec", "visa", "mpdd", "btad", "mvtec2", "adnet", "manta"])
    p.add_argument("--data_root", required=True)
    p.add_argument("--category_list", default=None)
    p.add_argument("--nomask_list", default=None,
                   help="Real-IAD Variety: defective test images without a mask, evaluated as normal "
                        "(default: configs/variety_nomask_test.txt)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--encoder_weight", default="weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth")
    p.add_argument("--out", required=True, help="output prefix")
    p.add_argument("--kappa", type=float, default=0.01, help="top fraction of the map used as image score")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--categories", default=None, help="comma-separated subset")
    p.add_argument("--no_pro", action="store_true", help="skip AUPRO (slow)")
    # model description for checkpoints that do not store it
    p.add_argument("--layer_res", default=None)
    p.add_argument("--input_res", type=int, default=None)
    p.add_argument("--grid_res", type=int, default=None)
    p.add_argument("--mix_views", action="store_true")
    p.add_argument("--attention", default=None, choices=["dla", "linear", "linear_rmsnorm"])
    p.add_argument("--lambda_mode", default=None, choices=["fixed", "dynamic", "zero"])
    p.add_argument("--dla_variant", default=None)
    p.add_argument("--clc", default=None, choices=["per_layer", "after_fusion", "none"])
    p.add_argument("--no_recenter", action="store_true")
    p.add_argument("--groups", default=None)
    return p.parse_args(argv)


def resolve_config(args, ck):
    cfg = dict(ck.get("config", {})) if isinstance(ck, dict) and "layer_res" in ck.get("config", {}) else {}
    over = dict(layer_res=args.layer_res, input_res=args.input_res, grid_res=args.grid_res,
                attention=args.attention, lambda_mode=args.lambda_mode, dla_variant=args.dla_variant, clc=args.clc)
    cfg.update({k: v for k, v in over.items() if v is not None})
    if args.mix_views:
        cfg["mix_views"] = True
    if args.no_recenter:
        cfg["use_recenter"] = False
    if args.groups:
        cfg["groups"] = [[int(i) for i in g.split(",")] for g in args.groups.split("/")]
    assert cfg.get("layer_res"), "--layer_res is required for this checkpoint"
    cfg["layer_res"] = parse_layer_res(cfg["layer_res"])
    # Recipe of the network (see lbr/model.py): checkpoints of the Real-IAD code path
    # contain the identity projections of the calibrators and/or an unused gate MLP.
    if "recipe" not in cfg:
        sd = ck["model"] if "model" in ck else ck
        has_proj = any(re.match(r"^(adapters|clc)\.\d+\.1\.", k) for k in sd)
        unused_gate = cfg.get("lambda_mode", "fixed") != "dynamic" and any(".attn.lambda_proj." in k for k in sd)
        cfg["recipe"] = "realiad" if has_proj or unused_gate else "folder"
    return cfg


@torch.no_grad()
def evaluate(model, dataset, root, cats, input_res, kappa, batch_size, num_workers, nomask=None, with_pro=True,
             device="cuda:0"):
    image_tf, _ = get_transforms(input_res * 8 // 7, input_res)
    smoother = gaussian_kernel(5, 4).to(device)
    per_cat, per_img = [], []
    for cat in cats:
        ds = TestSet(dataset, root, cat, image_tf, nomask)
        maps, scores, labels, gts, idxs = [], [], [], [], []
        for img, gt, lab, i in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers):
            img = img.to(device)
            en, de = model(img)
            am = anomaly_map(en, de, img.shape[-1], smoother)
            scores.append(image_score(am, kappa).cpu().numpy())
            maps.append(am[:, 0].cpu().numpy())
            # copies: views of tensors received from worker processes would keep their
            # shared-memory file descriptors open until the end of the category
            labels.append(lab.numpy().copy())
            gts.append(mask_to_map_grid(gt)[:, 0].numpy())
            idxs.append(i.numpy().copy())
            del img, gt, lab, i
        maps, scores = np.concatenate(maps), np.concatenate(scores)
        labels, gts, idxs = (np.concatenate(labels) > 0).astype(int), np.concatenate(gts), np.concatenate(idxs)
        m = category_metrics(labels, scores, gts, maps, with_pro)
        per_cat.append([cat] + m)
        print(f"{cat:28s} " + " ".join(f"{k} {v:.4f}" for k, v in zip(METRICS, m)), flush=True)
        for q in range(len(labels)):
            g = gts[q]
            per_img.append([cat, os.path.relpath(ds.split.img_paths[idxs[q]], root), int(labels[q]),
                            ds.split.types[idxs[q]], f"{scores[q]:.6f}", int(g.sum()),
                            f"{maps[q][g].max():.6f}" if g.any() else "", f"{maps[q].max():.6f}"])
    return per_cat, per_img


def write_results(out, per_cat, per_img):
    """Write <out>.csv (per category + MEAN) and <out>_perimage.csv; return the mean row."""
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category"] + METRICS)
        for row in per_cat:
            w.writerow([row[0]] + [f"{v:.6f}" for v in row[1:]])
        mean = np.mean([r[1:] for r in per_cat], axis=0)
        w.writerow(["MEAN"] + [f"{v:.6f}" for v in mean])
    with open(out + "_perimage.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "image", "label", "defect_type", "image_score", "defect_area_256", "max_in_defect",
                    "max_map"])
        w.writerows(per_img)
    return mean


def main(argv=None):
    args = parse_args(argv)
    for suffix in (".csv", "_perimage.csv"):
        assert not os.path.exists(args.out + suffix), f"{args.out + suffix} exists"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = resolve_config(args, ck)
    model = build_model({**cfg, "encoder_weight": args.encoder_weight}, device)
    load_checkpoint(model, args.checkpoint)
    model.eval()
    cats = (args.categories.split(",") if args.categories
            else category_list(args.dataset, args.data_root, args.category_list))
    nomask = None
    if args.dataset == "variety":
        nomask = load_nomask(args.data_root, args.nomask_list or os.path.join(CONFIG_DIR, "variety_nomask_test.txt"))
    per_cat, per_img = evaluate(model, args.dataset, args.data_root, cats, model.input_res, args.kappa,
                                args.batch_size, args.num_workers, nomask, not args.no_pro, device)
    mean = write_results(args.out, per_cat, per_img)
    print("MEAN " + " ".join(f"{k} {v:.4f}" for k, v in zip(METRICS, mean)), flush=True)


if __name__ == "__main__":
    main()
