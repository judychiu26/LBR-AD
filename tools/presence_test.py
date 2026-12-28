"""Information-presence test for small Real-IAD defects (no training).

Asks whether a defect covering at most four tokens of the 448 grid is visible
in three descriptors computed from the 448 crop:
    T  frozen DINOv3 tokens (mean over blocks 2-9 of recentered, LayerNorm-ed tokens; 28 x 28)
    E  the patch-embedding convolution applied with stride 8 (55 x 55)
    R  mean-centered raw 8 x 8 pixel patches (56 x 56)
Each descriptor is L2-normalized and scored by 1 - (max cosine similarity) to
a bank of 60,000 descriptors from 200 normal training images. Separation of a
defect = maximum score inside its mask divided by the 95th percentile of the
per-image maxima of 100 normal test images. Up to 60 small defects are taken
per category from at most 800 sampled defective images.

    python tools/presence_test.py --data_root data/Real-IAD --out results/analysis/presence
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lbr.data import REALIAD_CATEGORIES, ImageList, RealIADSplit, get_transforms  # noqa: E402

N_REF, N_NORMAL, N_DEFECT, MAX_TRY, BANK = 200, 100, 60, 800, 60000
LAYERS = [2, 3, 4, 5, 6, 7, 8, 9]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--weights", default="weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth")
    ap.add_argument("--out", required=True, help="output prefix (<out>.txt, <out>_rows.csv)")
    ap.add_argument("--categories", default=None)
    a = ap.parse_args()
    from dinov3.hub.backbones import load_dinov3_model
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    assert not os.path.exists(a.out + ".txt"), a.out + ".txt exists"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    enc = load_dinov3_model("dinov3_vitb16", layers_to_extract_from=LAYERS, pretrained_weight_path=a.weights).to(dev).eval()
    pe = enc.patch_embed.proj
    tf, gtf = get_transforms(512, 448)
    log = open(a.out + ".txt", "w")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")

    @torch.no_grad()
    def desc(x):
        o = enc.get_intermediate_layers(x, n=LAYERS, norm=False, return_class_token=True)
        T = torch.stack([F.layer_norm(p - c.unsqueeze(1), (p.shape[-1],)) for p, c in o], 1).mean(1).view(-1, 28, 28, 768)
        E = F.conv2d(x, pe.weight, pe.bias, stride=8).permute(0, 2, 3, 1)
        R = F.unfold(x, 8, stride=8).transpose(1, 2).view(-1, 56, 56, 192)
        R = R - R.mean(-1, keepdim=True)
        return {k: F.normalize(v.float(), dim=-1) for k, v in (("T", T), ("E", E), ("R", R))}

    @torch.no_grad()
    def nn_dist(q, bank):
        return torch.cat([1 - (q[i:i + 2048] @ bank.T).amax(1) for i in range(0, q.shape[0], 2048)])

    def batches(ds, idx, bs=8):
        yield from DataLoader(Subset(ds, idx), batch_size=bs, num_workers=4)

    rng = np.random.default_rng(0)
    rows = []
    cats = a.categories.split(",") if a.categories else REALIAD_CATEGORIES
    for cat in cats:
        tr, te = RealIADSplit(a.data_root, cat, "train"), RealIADSplit(a.data_root, cat, "test")
        tr_ds = ImageList(tr.img_paths, tf, [None] * len(tr.img_paths), gtf)
        te_ds = ImageList(te.img_paths, tf, te.gt_paths, gtf)
        lab = (np.array(te.labels).reshape(-1) > 0).astype(int)
        bank = {k: [] for k in "TER"}
        for x, _ in batches(tr_ds, rng.choice(len(tr_ds), min(N_REF, len(tr_ds)), replace=False).tolist()):
            for k, v in desc(x.to(dev)).items():
                bank[k].append(v.reshape(-1, v.shape[-1]))
        for k in bank:
            v = torch.cat(bank[k])
            bank[k] = v[torch.randperm(v.shape[0], device=dev)[:BANK]]
        nmax = {k: [] for k in "TER"}
        normals = rng.choice(np.where(lab == 0)[0], min(N_NORMAL, int((lab == 0).sum())), replace=False).tolist()
        for x, _ in batches(te_ds, normals):
            for k, v in desc(x.to(dev)).items():
                B, H, W, C = v.shape
                nmax[k].append(nn_dist(v.reshape(-1, C), bank[k]).view(B, -1).amax(1).cpu())
        q95 = {k: torch.cat(v).quantile(0.95).item() for k, v in nmax.items()}
        n = 0
        defects = rng.choice(np.where(lab == 1)[0], min(MAX_TRY, int((lab == 1).sum())), replace=False).tolist()
        for x, gt in batches(te_ds, defects):
            gt = (gt > 0).float().amax(1, keepdim=True).to(dev)
            area = gt.sum((1, 2, 3)) / 256.0                              # in 448-grid tokens (16 x 16 px)
            keep = ((area > 0) & (area <= 4)).nonzero().flatten()
            if len(keep) == 0:
                continue
            dd = desc(x.to(dev)[keep])
            g = gt[keep]
            r = {}
            for k, v in dd.items():
                B, H, W, C = v.shape
                s = F.interpolate(nn_dist(v.reshape(-1, C), bank[k]).view(B, 1, H, W), size=448, mode="nearest")
                r[k] = ((s * g).flatten(1).amax(1) / q95[k]).cpu()
            for i in range(len(keep)):
                rows.append((area[keep[i]].item(), r["T"][i].item(), r["E"][i].item(), r["R"][i].item()))
                n += 1
            if n >= N_DEFECT:
                break
        P(f"{cat:18s} small defects {n:3d} | q95 T {q95['T']:.3f} E {q95['E']:.3f} R {q95['R']:.3f}")

    arr = np.array(rows)
    np.savetxt(a.out + "_rows.csv", arr, delimiter=",", header="area_tokens,sep_T,sep_E,sep_R")
    P(f"\nsmall defects (<= 4 tokens): {len(arr)}")
    for name, sel in [("<= 4 tokens", arr[:, 0] <= 4), ("<= 1 token", arr[:, 0] <= 1),
                      ("1-4 tokens", (arr[:, 0] > 1) & (arr[:, 0] <= 4))]:
        s = arr[sel]
        if len(s) == 0:
            continue
        P(f"\n[{name}] n={len(s)}")
        P(f"  separation > 1:       T {np.mean(s[:, 1] > 1):.1%}  E {np.mean(s[:, 2] > 1):.1%}  R {np.mean(s[:, 3] > 1):.1%}")
        P(f"  median separation:    T {np.median(s[:, 1]):.3f}  E {np.median(s[:, 2]):.3f}  R {np.median(s[:, 3]):.3f}")
        P(f"  > 1 where T <= 1:     E {np.mean((s[:, 1] <= 1) & (s[:, 2] > 1)):.1%}  R {np.mean((s[:, 1] <= 1) & (s[:, 3] > 1)):.1%}")


if __name__ == "__main__":
    main()
