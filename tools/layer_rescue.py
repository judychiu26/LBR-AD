"""Per-layer loss and rescue of small Real-IAD defects when the input grows from
448 to 896 (frozen DINOv3, no training).

Each image is resized to 1024 and center-cropped to 896; the 448 view is
downsampled from that crop. Per block (and for the shallow 2-5 / deep 6-9
averages) the recentered, LayerNorm-ed, L2-normalized tokens are scored by
1 - (max cosine similarity) to a bank of 40,000 tokens from 200 normal training
images. Separation of a defect = maximum score inside its mask divided by the
95th percentile of the per-image maxima of 100 normal test images. Defects of
at most four 448-grid tokens (32 x 32 pixels at 896) are kept, up to 60 per
category. Loss = P(sep at 896 <= 1 | sep at 448 > 1);
rescue = P(sep at 896 > 1 | sep at 448 <= 1).

    python tools/layer_rescue.py --data_root data/Real-IAD --out results/analysis/layer_rescue
    python tools/layer_rescue.py --plot results/analysis/layer_rescue_rows.csv --fig figs/layer_rescue.pdf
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

N_REF, N_NORMAL, N_DEFECT, MAX_TRY, BANK = 200, 100, 60, 800, 40000
LAYERS = [2, 3, 4, 5, 6, 7, 8, 9]
KEYS = ["S448", "S896", "D448", "D896"] + [f"L{l}_{r}" for l in LAYERS for r in (448, 896)]


def run(a):
    from dinov3.hub.backbones import load_dinov3_model
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    assert not os.path.exists(a.out + ".txt"), a.out + ".txt exists"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    enc = load_dinov3_model("dinov3_vitb16", layers_to_extract_from=LAYERS, pretrained_weight_path=a.weights).to(dev).eval()
    tf, gtf = get_transforms(1024, 1024)
    log = open(a.out + ".txt", "w")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")

    @torch.no_grad()
    def tokens(x):
        o = enc.get_intermediate_layers(x, n=LAYERS, norm=False, return_class_token=True)
        g = int(x.shape[-1] // 16)
        return [F.normalize(F.layer_norm(p - c.unsqueeze(1), (p.shape[-1],)).float(), dim=-1).view(-1, g, g, p.shape[-1])
                for p, c in o]

    @torch.no_grad()
    def desc(img):
        x896 = img[..., 64:960, 64:960]
        x448 = F.interpolate(x896, size=448, mode="bilinear", align_corners=False, antialias=True)
        lo, hi = tokens(x448), tokens(x896)
        d = {"S448": F.normalize(torch.stack(lo[:4]).mean(0), dim=-1), "S896": F.normalize(torch.stack(hi[:4]).mean(0), dim=-1),
             "D448": F.normalize(torch.stack(lo[4:]).mean(0), dim=-1), "D896": F.normalize(torch.stack(hi[4:]).mean(0), dim=-1)}
        for i, l in enumerate(LAYERS):
            d[f"L{l}_448"], d[f"L{l}_896"] = lo[i], hi[i]
        return d

    @torch.no_grad()
    def nn_dist(q, bank):
        return torch.cat([1 - (q[i:i + 2048] @ bank.T).amax(1) for i in range(0, q.shape[0], 2048)])

    def batches(ds, idx, bs=4):
        yield from DataLoader(Subset(ds, idx), batch_size=bs, num_workers=4)

    rng = np.random.default_rng(0)
    rows = []
    cats = a.categories.split(",") if a.categories else REALIAD_CATEGORIES
    for cat in cats:
        tr, te = RealIADSplit(a.data_root, cat, "train"), RealIADSplit(a.data_root, cat, "test")
        tr_ds = ImageList(tr.img_paths, tf, [None] * len(tr.img_paths), gtf)
        te_ds = ImageList(te.img_paths, tf, te.gt_paths, gtf)
        lab = (np.array(te.labels).reshape(-1) > 0).astype(int)
        bank = {k: [] for k in KEYS}
        ridx = rng.choice(len(tr_ds), min(N_REF, len(tr_ds)), replace=False).tolist()
        per = -(-BANK * 4 // len(ridx))                                     # tokens kept per batch of four images
        for x, _ in batches(tr_ds, ridx):
            for k, v in desc(x.to(dev)).items():
                v = v.reshape(-1, v.shape[-1])
                bank[k].append(v[torch.randperm(v.shape[0], device=dev)[:per]])
        for k in bank:
            bank[k] = torch.cat(bank[k])[:BANK]
        torch.cuda.empty_cache()
        nmax = {k: [] for k in KEYS}
        normals = rng.choice(np.where(lab == 0)[0], min(N_NORMAL, int((lab == 0).sum())), replace=False).tolist()
        for x, _ in batches(te_ds, normals):
            for k, v in desc(x.to(dev)).items():
                B, H, W, C = v.shape
                nmax[k].append(nn_dist(v.reshape(-1, C), bank[k]).view(B, -1).amax(1).cpu())
        q95 = {k: torch.cat(v).quantile(0.95).item() for k, v in nmax.items()}
        n = 0
        defects = rng.choice(np.where(lab == 1)[0], min(MAX_TRY, int((lab == 1).sum())), replace=False).tolist()
        for x, gt in batches(te_ds, defects):
            gt = (gt[..., 64:960, 64:960] > 0).float().amax(1, keepdim=True).to(dev)   # mask on the 896 crop
            area = gt.sum((1, 2, 3)) / 1024.0                                        # in 448-grid tokens
            keep = ((area > 0) & (area <= 4)).nonzero().flatten()
            if len(keep) == 0:
                continue
            dd = desc(x.to(dev)[keep])
            g = gt[keep]
            r = {}
            for k, v in dd.items():
                B, H, W, C = v.shape
                s = F.interpolate(nn_dist(v.reshape(-1, C), bank[k]).view(B, 1, H, W), size=896, mode="nearest")
                r[k] = ((s * g).flatten(1).amax(1) / q95[k]).cpu()
            for i in range(len(keep)):
                rows.append([area[keep[i]].item()] + [r[k][i].item() for k in KEYS])
                n += 1
            if n >= N_DEFECT:
                break
        P(f"{cat:18s} small defects {n:3d}")
    arr = np.array(rows)
    np.savetxt(a.out + "_rows.csv", arr, delimiter=",", header="area_tokens," + ",".join(KEYS))
    report(arr, P)


def rates(c, sel, lo, hi):
    m_r, m_l = sel & (c[lo] <= 1), sel & (c[lo] > 1)
    rescue = (c[hi][m_r] > 1).mean() if m_r.sum() else float("nan")
    loss = (c[hi][m_l] <= 1).mean() if m_l.sum() else float("nan")
    return rescue, int(m_r.sum()), loss


def report(arr, P):
    c = {k: arr[:, i + 1] for i, k in enumerate(KEYS)}
    P(f"\n{len(arr)} small defects (<= 4 tokens at 448)")
    for name, sel in [("<= 4 tokens", arr[:, 0] <= 4), ("<= 1 token", arr[:, 0] <= 1),
                      ("1-4 tokens", (arr[:, 0] > 1) & (arr[:, 0] <= 4))]:
        P(f"\n[{name}] n={sel.sum()}")
        for g in ("S", "D"):
            r, n, l = rates(c, sel, f"{g}448", f"{g}896")
            P(f"  {'shallow' if g == 'S' else 'deep':7s} rescue {r:.1%} (n={n})  loss {l:.1%}")
    P("\nper layer, <= 4 tokens")
    sel = arr[:, 0] <= 4
    for l in LAYERS:
        r, n, lo = rates(c, sel, f"L{l}_448", f"L{l}_896")
        P(f"  layer {l}: rescue {r:.1%} (n={n})  loss {lo:.1%}")


def plot(rows_csv, fig):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    head = open(rows_csv).readline().lstrip("# ").strip().split(",")
    arr = np.loadtxt(rows_csv, delimiter=",", skiprows=1)
    c = {k: arr[:, i] for i, k in enumerate(head)}
    sel = c["area_tokens"] <= 4
    res, los = [], []
    for l in LAYERS:
        lo, hi = c[f"L{l}_448"][sel], c[f"L{l}_896"][sel]
        res.append(100 * np.mean(hi[lo <= 1] > 1))
        los.append(100 * np.mean(hi[lo > 1] <= 1))
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    f, ax = plt.subplots(figsize=(3.4, 2.0))
    ax.axvspan(1.5, 5.5, color="#eeeeec", lw=0)
    ax.text(3.5, 62, "shallow", ha="center", color="#555")
    ax.text(7.5, 62, "deep", ha="center", color="#555")
    ax.plot(LAYERS, los, "-s", color="#d4691b", lw=1.6, ms=4, label="Loss")
    ax.plot(LAYERS, res, "-o", color="#2563c9", lw=1.6, ms=4, label="Rescue")
    ax.set_xticks(LAYERS)
    ax.set_xlabel("DINOv3 layer")
    ax.set_ylabel("Small defects (%)")
    ax.set_ylim(0, 66)
    ax.set_xlim(1.5, 9.5)
    ax.grid(axis="y", color="#dddddd", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.92), fontsize=7)
    f.tight_layout(pad=0.3)
    f.savefig(fig)
    for l, r, s in zip(LAYERS, res, los):
        print(f"layer {l}: rescue {r:.1f}%  loss {s:.1f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root")
    ap.add_argument("--weights", default="weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth")
    ap.add_argument("--out")
    ap.add_argument("--categories", default=None)
    ap.add_argument("--plot", default=None, help="rows csv to plot instead of running the test")
    ap.add_argument("--fig", default="figs/layer_rescue.pdf")
    args = ap.parse_args()
    if args.plot:
        plot(args.plot, args.fig)
    else:
        run(args)
