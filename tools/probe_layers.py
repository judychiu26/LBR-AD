"""Training-free per-layer, per-resolution probe on Real-IAD (frozen encoder).

For every category: 200 training images form the normal reference set, and
100 defective plus 100 normal test images are scored. Each image is resized to
r * 8/7 and center-cropped to r (the same central region at every resolution).
At every encoder block the class token is subtracted from the patch tokens and
a parameter-free LayerNorm is applied. Each test token is scored by its
Euclidean distance to the nearest of `40000 * T(r) / T(448)` reference tokens
of the same block (T = number of tokens). The masks follow the 512 -> 448
path and are stored at 128 x 128.

Output: one .npz per category with
    y        image labels (1 = defective) of the 200 scored images
    gt128    masks at 128 x 128
    R{r}_L{l}  nearest-neighbour distances [200, T(r)] at resolution r, block l
    patch    patch size of the backbone
which tools/probe_report.py turns into the tables and the assignment search.

    python tools/probe_layers.py --data_root data/Real-IAD --out_dir probes/dinov3 \
        --resolutions 224,336,448,672,896
    python tools/probe_layers.py --data_root data/Real-IAD --out_dir probes/dinov2 \
        --backbone dinov2_vitb14_reg4 --weights weights/dinov2_vitb14_reg4_pretrain.pth \
        --resolutions 224,336,448,672,896
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lbr.data import ImageList as Images, RealIADSplit, get_transforms  # noqa: E402

N_TRAIN, N_DEFECT, N_NORMAL, BANK_AT_448 = 200, 100, 100, 40000
LAYERS_PER_PASS = {224: 6, 336: 6, 448: 6, 672: 3, 896: 2}       # memory only; results do not depend on it
BATCH = {"dinov3_vitb16": {}, "dinov2_vitb14_reg4": {672: 4, 896: 2}}


def load_backbone(name, weights, device):
    if name == "dinov3_vitb16":
        from dinov3.hub.backbones import load_dinov3_model
        return load_dinov3_model(name, layers_to_extract_from=list(range(12)), pretrained_weight_path=weights).to(device).eval(), 16
    if name == "dinov2_vitb14_reg4":
        from dinov2.models import vision_transformer as v2vit
        m = v2vit.vit_base(patch_size=14, img_size=518, block_chunks=0, init_values=1e-8, num_register_tokens=4,
                           interpolate_antialias=False, interpolate_offset=0.1)
        r = m.load_state_dict(torch.load(weights, map_location="cpu"), strict=False)
        assert len(r.missing_keys) <= 2, r.missing_keys
        return m.to(device).eval(), 14
    raise ValueError(name)


def center_crop(x, r):
    o = (r * 8 // 7 - r) // 2
    return x[..., o:o + r, o:o + r]


@torch.no_grad()
def features(model, paths, r, layers, batch, device, workers, pool_to=None):
    tf = get_transforms(r * 8 // 7, r * 8 // 7)[0]                   # resize only; the crop is taken below
    out = {l: [] for l in layers}
    for x in DataLoader(Images(paths, tf), batch_size=batch, num_workers=workers):
        x = center_crop(x.to(device), r)
        for l, (p, c) in zip(layers, model.get_intermediate_layers(x, n=layers, norm=False, return_class_token=True)):
            f = (p - c.unsqueeze(1)).float()
            if pool_to is not None:                                   # average-pool the token grid (pooled-896 control)
                B, N, C = f.shape
                s = int(round(N ** 0.5))
                f = F.avg_pool2d(f.transpose(1, 2).reshape(B, C, s, s), s // pool_to)
                f = f.reshape(B, C, pool_to * pool_to).transpose(1, 2)
            out[l].append(F.layer_norm(f, (f.shape[-1],)).half())
    return {l: torch.cat(v) for l, v in out.items()}


@torch.no_grad()
def nn_distance(q, bank):
    N, T, C = q.shape
    q = q.reshape(-1, C)
    bn = (bank.float() ** 2).sum(1)
    res = []
    for i in range(0, q.shape[0], 2048):
        qc = q[i:i + 2048]
        d2 = (qc.float() ** 2).sum(1, keepdim=True) + bn[None] - 2 * (qc @ bank.T).float()
        res.append(d2.min(1)[0].clamp_min(0).sqrt())
    return torch.cat(res).view(N, T)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--backbone", default="dinov3_vitb16", choices=["dinov3_vitb16", "dinov2_vitb14_reg4"])
    ap.add_argument("--weights", default="weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth")
    ap.add_argument("--resolutions", default="448,672,896")
    ap.add_argument("--categories", default=None)
    ap.add_argument("--pooled896", action="store_true",
                    help="also store P896_L{l}: the 896 view average-pooled to the 28 x 28 grid")
    ap.add_argument("--num_workers", type=int, default=6)
    a = ap.parse_args()
    device = torch.device("cuda:0")
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    res = [int(r) for r in a.resolutions.split(",")]
    os.makedirs(a.out_dir, exist_ok=False)
    model, patch = load_backbone(a.backbone, a.weights, device)
    assert all(r % patch == 0 for r in res)
    jd = os.path.join(a.data_root, "realiad_jsons", "realiad_jsons")
    cats = sorted(f[:-5] for f in os.listdir(jd) if f.endswith(".json"))
    if a.categories:
        cats = [c for c in cats if c in a.categories.split(",")]
    _, gt_tf = get_transforms(512, 512)
    for cat in cats:
        train, test = RealIADSplit(a.data_root, cat, "train"), RealIADSplit(a.data_root, cat, "test")
        lab = np.asarray(test.labels).astype(int)
        ng, ok = np.where(lab == 1)[0], np.where(lab == 0)[0]
        itr = rng.choice(len(train.img_paths), min(N_TRAIN, len(train.img_paths)), replace=False)
        ite = np.concatenate([rng.choice(ng, min(N_DEFECT, len(ng)), replace=False),
                              rng.choice(ok, min(N_NORMAL, len(ok)), replace=False)])
        save = {"y": lab[ite], "patch": np.array(patch)}
        tr_paths = [train.img_paths[i] for i in itr]
        te_paths = [test.img_paths[i] for i in ite]
        G = []
        gts = Images(te_paths, get_transforms(512, 512)[0], [test.gt_paths[i] for i in ite], gt_tf)
        for _, g in DataLoader(gts, batch_size=16, num_workers=a.num_workers):
            g = (center_crop(g, 448) > 0).float().amax(1, keepdim=True)
            G.append(F.interpolate(g, size=128, mode="nearest")[:, 0].bool().numpy())
        save["gt128"] = np.concatenate(G)
        for r in res:
            nb = BANK_AT_448 * (r // patch) ** 2 // (448 // patch) ** 2   # reference set grows with the token count
            step = LAYERS_PER_PASS.get(r, 2)
            bs = BATCH[a.backbone].get(r, 8)
            for i in range(0, 12, step):
                layers = list(range(12))[i:i + step]
                ftr = features(model, tr_paths, r, layers, bs, device, a.num_workers)
                fte = features(model, te_paths, r, layers, bs, device, a.num_workers)
                for l in layers:
                    b = ftr[l].reshape(-1, ftr[l].shape[-1])
                    g = torch.Generator(device=device).manual_seed(l)
                    b = b[torch.randperm(b.shape[0], device=device, generator=g)[:nb]]
                    save[f"R{r}_L{l}"] = nn_distance(fte[l], b).half().cpu().numpy()
                del ftr, fte
                torch.cuda.empty_cache()
        if a.pooled896:
            for i in range(0, 12, 2):
                layers = list(range(12))[i:i + 2]
                ftr = features(model, tr_paths, 896, layers, 8, device, a.num_workers, pool_to=28)
                fte = features(model, te_paths, 896, layers, 8, device, a.num_workers, pool_to=28)
                for l in layers:
                    b = ftr[l].reshape(-1, ftr[l].shape[-1])
                    g = torch.Generator(device=device).manual_seed(l)
                    b = b[torch.randperm(b.shape[0], device=device, generator=g)[:BANK_AT_448]]
                    save[f"P896_L{l}"] = nn_distance(fte[l], b).half().cpu().numpy()
                del ftr, fte
                torch.cuda.empty_cache()
        np.savez_compressed(os.path.join(a.out_dir, f"{cat}.npz"), **save)
        print(cat, "done", flush=True)


if __name__ == "__main__":
    main()
