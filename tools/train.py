"""Train one unified model on all categories of a dataset.

Examples (run from the repository root):

    # Real-IAD, LBR: layers 2-6 read the 448 view, layers 7-9 the 896 view
    python tools/train.py --dataset realiad --data_root data/Real-IAD \
        --layer_res 2:448,3:448,4:448,5:448,6:448,7:896,8:896,9:896 \
        --seed 1 --save_dir runs/realiad_lbr_run1

    # MVTec AD, 448 baseline
    python tools/train.py --dataset mvtec --data_root data/MVTec \
        --layer_res 2:448,3:448,4:448,5:448,6:448,7:448,8:448,9:448 \
        --total_iters 20000 --seed 1 --save_dir runs/mvtec_448_run1

See scripts/ for the exact command of every reported run.
"""

import argparse
import json
import logging
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lbr.data import category_list, get_transforms, train_dataset  # noqa: E402
from lbr.losses import reconstruction_loss  # noqa: E402
from lbr.model import build_model, init_trainable, parse_layer_res  # noqa: E402
from lbr.optim import StableAdamW  # noqa: E402
from lbr.schedule import WarmCosineScheduler  # noqa: E402


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_logger(save_dir):
    logger = logging.getLogger("lbr")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s - %(message)s")
    for h in (logging.StreamHandler(), logging.FileHandler(os.path.join(save_dir, "log.txt"))):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger.info


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True,
                   choices=["realiad", "variety", "mvtec", "visa", "mpdd", "btad", "mvtec2", "adnet", "manta"])
    p.add_argument("--data_root", required=True)
    p.add_argument("--category_list", default=None, help="text file, one category per line (ADNet, MANTA-Tiny)")
    p.add_argument("--save_dir", required=True)
    p.add_argument("--encoder_weight", default="weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth")
    # resolution assignment
    p.add_argument("--layer_res", required=True, help="e.g. 2:448,3:448,4:448,5:448,6:448,7:896,8:896,9:896")
    p.add_argument("--input_res", type=int, default=None, help="input crop side (decoder-grid controls only)")
    p.add_argument("--grid_res", type=int, default=None, help="decoder token grid in pixels (decoder-grid controls only)")
    p.add_argument("--mix_views", action="store_true", help="every layer averages the 448 and the input view")
    p.add_argument("--mix_low_res", type=int, default=448, help=argparse.SUPPRESS)
    # architecture controls (defaults = reported model)
    p.add_argument("--attention", default="dla", choices=["dla", "linear", "linear_rmsnorm"])
    p.add_argument("--lambda_mode", default="fixed", choices=["fixed", "dynamic", "zero"])
    p.add_argument("--lambda_value", type=float, default=0.5)
    p.add_argument("--dla_variant", default="default",
                   choices=["default", "include_self", "self_v", "full_qk", "no_head_norm", "zero_self"])
    p.add_argument("--clc", default="per_layer", choices=["per_layer", "after_fusion", "none"])
    p.add_argument("--no_recenter", action="store_true")
    p.add_argument("--groups", default="0,1,2,3/4,5,6,7", help="reconstruction groups as indices into layers 2..9")
    p.add_argument("--recipe", default=None, choices=["realiad", "folder"],
                   help="network recipe (default: realiad for Real-IAD layouts, folder otherwise; see lbr/model.py)")
    # objective and optimization
    p.add_argument("--objective", default="dsr", choices=["dsr", "kview"])
    p.add_argument("--views", type=int, default=1)
    p.add_argument("--hm_factor", type=float, default=0.1, help="mining factor of the kview objective")
    p.add_argument("--amsgrad", action="store_true")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--total_iters", type=int, default=50000)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lr_final", type=float, default=2e-4)
    p.add_argument("--warmup_iters", type=int, default=100)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--categories", default=None, help="comma-separated subset (for quick tests)")
    p.add_argument("--max_iters_debug", type=int, default=None, help=argparse.SUPPRESS)
    return p.parse_args(argv)


def model_config(args):
    layer_res = parse_layer_res(args.layer_res)
    recipe = args.recipe or ("realiad" if args.dataset in ("realiad", "variety") else "folder")
    return dict(encoder_name="dinov3_vitb16", layer_res=layer_res, input_res=args.input_res, grid_res=args.grid_res,
                mix_views=args.mix_views, mix_low_res=args.mix_low_res, attention=args.attention, lambda_mode=args.lambda_mode,
                lambda_value=args.lambda_value, dla_variant=args.dla_variant, clc=args.clc,
                use_recenter=not args.no_recenter,
                groups=[[int(i) for i in g.split(",")] for g in args.groups.split("/")], recipe=recipe)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.save_dir, exist_ok=False)
    log = get_logger(args.save_dir)
    cfg = model_config(args)
    input_res = cfg["input_res"] or max(cfg["layer_res"].values())
    resize = input_res * 8 // 7                     # 448 -> 512, 896 -> 1024
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "model": {**cfg, "layer_res": {str(k): v for k, v in cfg["layer_res"].items()}},
                   "resize": resize, "crop": input_res}, f, indent=2)

    setup_seed(args.seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cats = (args.categories.split(",") if args.categories
            else category_list(args.dataset, args.data_root, args.category_list))
    image_tf, _ = get_transforms(resize, input_res)
    data = ConcatDataset([train_dataset(args.dataset, args.data_root, c, image_tf) for c in cats])
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True)
    log(f"dataset={args.dataset} categories={len(cats)} train images={len(data)} input {resize}->{input_res} "
        f"layer_res={cfg['layer_res']} recipe={cfg['recipe']} seed={args.seed}")

    model = build_model({**cfg, "encoder_weight": args.encoder_weight}, device, checkpointing=True)
    trainable = nn.ModuleList([model.bottleneck, model.decoder])
    model.encoder.eval()
    for p in model.encoder.parameters():
        p.requires_grad = False
    if model.clc is not None:
        for p in model.clc.parameters():
            p.requires_grad = False
    model.layer_weights.requires_grad = False
    init_trainable(trainable, cfg["recipe"])

    optimizer = StableAdamW([{"params": trainable.parameters()}], lr=args.lr, betas=(0.9, 0.999),
                            weight_decay=args.weight_decay, amsgrad=args.amsgrad, eps=1e-10)
    scheduler = WarmCosineScheduler(optimizer, base_value=args.lr, final_value=args.lr_final,
                                    total_iters=args.total_iters, warmup_iters=args.warmup_iters)

    total = args.max_iters_debug or args.total_iters
    it, t0 = 0, time.time()
    for epoch in range(int(np.ceil(args.total_iters / len(loader)))):
        model.train()
        model.encoder.eval()
        if model.clc is not None:
            model.clc.eval()
        for img in loader:
            img = img.to(device)
            _, loss = reconstruction_loss(model, img, it, args.objective, args.views, args.hm_factor)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable.parameters(), max_norm=0.1)
            optimizer.step()
            scheduler.step()
            it += 1
            if it % 1000 == 0 or it == 1 or it == total:
                log(f"iter {it}/{args.total_iters} loss {loss.item():.6f} lr {optimizer.param_groups[0]['lr']:.6e} "
                    f"elapsed {time.time() - t0:.0f}s")
            if it % 100 == 0 and not np.isfinite(loss.item()):
                raise FloatingPointError(f"loss is {loss.item()} at iteration {it}")
            if it >= total:
                break
        if it >= total:
            break
    log(f"training finished in {(time.time() - t0) / 3600:.2f} h")
    weights = {k: v for k, v in model.state_dict().items() if not k.startswith("encoder.")}   # the encoder is frozen
    torch.save({"model": weights, "config": cfg, "iters": it}, os.path.join(args.save_dir, "checkpoint.pth"))
    log(f"saved {os.path.join(args.save_dir, 'checkpoint.pth')}")


if __name__ == "__main__":
    main()
