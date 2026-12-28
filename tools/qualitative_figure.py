"""Qualitative comparison on Real-IAD: uniform 448, uniform 896 and LBR.

Per category, 100 normal test images set the statistics of each model: maps
are z-scored with their mean and standard deviation, and the detection
threshold is the 95th percentile of the image scores (mean of the top 655
z-scores) of these normal images. Up to 100 defective images per category and
50 further images from normal-object (OK) folders are then scored. The figure
shows one example per case, each the median of its candidate pool:
    small defect     <= 4 tokens, detected only by LBR (median area)
    medium / large   5-16 / > 16 tokens, detected by all, LBR AP > 448 AP (median AP gain)
    448-only         detected by 448 but not by LBR (median area)
    normal           held-out normal image on which LBR raises a false alarm (median margin)
Every heat map uses the same z range (0-4).

    python tools/qualitative_figure.py --data_root data/Real-IAD --out figs/qualitative \
        --ckpt_448 runs/realiad/baseline448_run1/checkpoint.pth \
        --ckpt_896 runs/realiad/uniform896_run1/checkpoint.pth \
        --ckpt_lbr runs/realiad/lbr_run1/checkpoint.pth
"""

import argparse
import csv
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lbr.data import IMAGENET_MEAN, IMAGENET_STD, REALIAD_CATEGORIES, RealIADSplit, get_transforms  # noqa: E402
from lbr.evaluation import gaussian_kernel  # noqa: E402
from lbr.model import build_model, load_checkpoint  # noqa: E402

LAYERS = [2, 3, 4, 5, 6, 7, 8, 9]
ASSIGN = {"448": {l: 448 for l in LAYERS}, "896": {l: 896 for l in LAYERS},
          "lbr": {**{l: 448 for l in range(2, 7)}, **{l: 896 for l in (7, 8, 9)}}}
TOP = 655                                      # 1% of 256 x 256


class Model:
    def __init__(self, ckpt, assign, weights, dev, gk):
        self.m = build_model(dict(layer_res=assign, encoder_weight=weights, recipe="realiad")).to(dev).eval()
        load_checkpoint(self.m, ckpt)
        self.res = max(assign.values())
        self.tf = get_transforms(self.res * 8 // 7, self.res)[0]
        self.dev, self.gk, self.cache = dev, gk, {}

    @torch.no_grad()
    def map256(self, path):
        x = self.tf(Image.open(path).convert("RGB"))[None].to(self.dev)
        en, de = self.m(x)
        e = torch.stack([1 - F.cosine_similarity(a, b, dim=1) for a, b in zip(en, de)], 1).mean(1, keepdim=True)
        return self.gk(F.interpolate(e, size=256, mode="bilinear", align_corners=False))[0, 0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ckpt_448", required=True)
    ap.add_argument("--ckpt_896", required=True)
    ap.add_argument("--ckpt_lbr", required=True)
    ap.add_argument("--weights", default="weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_defective", type=int, default=100)
    ap.add_argument("--n_normal", type=int, default=100)
    ap.add_argument("--n_heldout", type=int, default=50)
    ap.add_argument("--zmax", type=float, default=4.0)
    ap.add_argument("--categories", default="", help="comma-separated subset (default: all 30)")
    a = ap.parse_args()
    assert not os.path.exists(a.out), f"{a.out} exists"
    os.makedirs(a.out)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42, "mathtext.fontset": "custom",
                         "mathtext.it": "serif:italic:bold", "mathtext.rm": "serif:bold"})
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    gk = gaussian_kernel(5, 4).to(dev)
    ms = [Model(c, ASSIGN[k], a.weights, dev, gk) for c, k in ((a.ckpt_448, "448"), (a.ckpt_896, "896"), (a.ckpt_lbr, "lbr"))]
    _, gt_tf = get_transforms(512, 448)

    def gt256(split, i):
        g = (gt_tf(Image.open(split.gt_paths[i])) > 0).float().amax(0)
        return g, F.interpolate(g[None, None], size=256, mode="nearest")[0, 0]

    rec, nrec, stats, splits = [], [], {}, {}
    cats = a.categories.split(",") if a.categories else REALIAD_CATEGORIES
    for cat in sorted(cats):                         # alphabetical (u_block before usb)
        te = splits[cat] = RealIADSplit(a.data_root, cat, "test")
        lab = np.array(te.labels).reshape(-1) > 0
        rng = np.random.default_rng(0)
        norm_idx = rng.choice(np.where(~lab)[0], min(a.n_normal, int((~lab).sum())), replace=False)
        st = []
        for mo in ms:
            mp = torch.stack([mo.map256(te.img_paths[int(i)]) for i in norm_idx])
            mu, sd = mp.mean().item(), mp.std().item()
            thr = float(np.percentile(((mp - mu) / sd).flatten(1).topk(TOP, 1)[0].mean(1).cpu().numpy(), 95))
            st.append((mu, sd, thr))
        stats[cat] = st
        rest = np.setdiff1d(np.where(~lab)[0], norm_idx)
        rng2 = np.random.default_rng(1)
        rest = np.array([j for j in rest if "/OK/" in te.img_paths[int(j)].replace(os.sep, "/")], dtype=int)
        for i in rng2.choice(rest, min(a.n_heldout, len(rest)), replace=False):
            r = {"cat": cat, "idx": int(i)}
            for k, (mo, (mu, sd, thr)) in enumerate(zip(ms, st)):
                z = (mo.map256(te.img_paths[int(i)]) - mu) / sd
                r[f"s{k}"] = z.flatten().topk(TOP)[0].mean().item()
                r[f"t{k}"] = thr
                r[f"d{k}"] = int(r[f"s{k}"] > thr)
            nrec.append(r)
        for i in np.where(lab)[0][:a.n_defective]:
            g, g256 = gt256(te, int(i))
            area = g.sum().item() / 256.0
            if area == 0:
                continue
            g256 = (g256 > 0).cpu().numpy().ravel()
            r = {"cat": cat, "idx": int(i), "area": area}
            for k, (mo, (mu, sd, thr)) in enumerate(zip(ms, st)):
                z = (mo.map256(te.img_paths[int(i)]) - mu) / sd
                r[f"s{k}"] = z.flatten().topk(TOP)[0].mean().item()
                r[f"t{k}"] = thr
                r[f"d{k}"] = int(r[f"s{k}"] > thr)
                r[f"ap{k}"] = float(average_precision_score(g256, z.cpu().numpy().ravel())) if g256.any() else float("nan")
            rec.append(r)
        print(cat, "done,", sum(1 for r in rec if r["cat"] == cat), "defective images", flush=True)
    for name, rows in (("records.csv", rec), ("normals.csv", nrec)):
        with open(os.path.join(a.out, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    def med(lst, key):
        lst = sorted(lst, key=key)
        return lst[len(lst) // 2] if lst else None
    pools = {"A": [r for r in rec if r["area"] <= 4 and r["d2"] and not r["d0"] and not r["d1"]],
             "B": [r for r in rec if 4 < r["area"] <= 16 and r["d0"] and r["d1"] and r["d2"] and r["ap2"] > r["ap0"]],
             "C": [r for r in rec if r["area"] > 16 and r["d0"] and r["d1"] and r["d2"] and r["ap2"] > r["ap0"]],
             "D": [r for r in rec if r["d0"] and not r["d2"]],
             "E": [r for r in nrec if r["d2"]]}
    A = med([r for r in pools["A"] if not (r["cat"] == "pcb" and r["idx"] == 147)], lambda r: r["area"])
    B = med(pools["B"], lambda r: r["ap2"] - r["ap0"])
    C = med(pools["C"], lambda r: r["ap2"] - r["ap0"])
    D = med(pools["D"], lambda r: r["area"])
    E = med(pools["E"], lambda r: r["s2"] - r["t2"])
    if E is not None:
        E = dict(E, area=0.0, normal=True)
    cases = [(n, c) for n, c in [("Small defect", A), ("Medium defect", B), ("Large defect", C),
                                 ("448-only detection", D), ("Normal false alarm", E)] if c is not None]

    def sid(cat, i):
        p = splits[cat].img_paths[i]
        cam = re.search(r"_C(\d)_", os.path.basename(p))
        return os.path.relpath(p, a.data_root), os.path.basename(os.path.dirname(p)) + (f" C{cam.group(1)}" if cam else "")
    with open(os.path.join(a.out, "selection.txt"), "w") as fh:
        fh.write(f"{a.n_defective} defective and {a.n_normal} normal test images per category, "
                 f"{len(cats)} categories, {len(rec)} defective images scored\n")
        for n, pool in pools.items():
            fh.write(f"pool {n}: {len(pool)} candidates\n")
        fh.write(f"held-out normal images from OK folders ({a.n_heldout} per category): {len(nrec)} scored, false-alarm rate "
                 f"448 / 896 / LBR = {[round(100 * np.mean([r[f'd{k}'] for r in nrec]), 1) for k in range(3)]}%\n")
        for n, c in cases:
            fh.write(f"{n}: {c}  path={sid(c['cat'], c['idx'])[0]}\n")

    if not cases:
        print("no case found; records written to", a.out)
        return
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
    f, ax = plt.subplots(len(cases), 4, figsize=(7.2, 2.2 * len(cases)), dpi=300,
                         gridspec_kw=dict(hspace=0.42, wspace=0.06, left=0.08, right=0.995, top=0.95, bottom=0.01))
    ax = np.atleast_2d(ax)
    sb = 64 * 256 / 448                       # scale bar: 64 px of the 448 input (four tokens)
    for row, (name, c) in enumerate(cases):
        cat, i = c["cat"], c["idx"]
        x = ms[2].tf(Image.open(splits[cat].img_paths[i]).convert("RGB"))[None].to(dev)
        rgb = (x * std + mean).clamp(0, 1)[0]
        rgb256 = F.interpolate(rgb[None].cpu(), size=256, mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()
        if c.get("normal"):
            g256 = np.zeros((256, 256))
            mu2, sd2, _ = stats[cat][2]
            zz = ((ms[2].map256(splits[cat].img_paths[i]) - mu2) / sd2).cpu().numpy()
            cy, cx = np.unravel_index(np.argmax(zz), zz.shape)
            h = 64
        else:
            g256 = gt256(splits[cat], i)[1].numpy()
            ys, xs = np.where(g256 > 0)
            cy, cx = int(ys.mean()), int(xs.mean())
            h = int(min(128, max(32, 0.75 * max(ys.max() - ys.min(), xs.max() - xs.min()) + 16)))
        y0, x0 = max(0, min(cy - h, 256 - 2 * h)), max(0, min(cx - h, 256 - 2 * h))
        sl = (slice(y0, y0 + 2 * h), slice(x0, x0 + 2 * h))
        a0 = ax[row, 0]
        a0.imshow(rgb256)
        if g256.any():
            a0.contour(g256, levels=[0.5], colors="red", linewidths=0.6)
        a0.plot([8, 8 + sb], [246, 246], color="white", lw=1.6)
        a0.text(8 + sb / 2, 240, "64 px", color="white", fontsize=5, ha="center", va="bottom")
        a0.add_patch(Rectangle((x0, y0), 2 * h, 2 * h, fill=False, ec="yellow", lw=0.7))
        sub = "normal image" if c.get("normal") else f"{c['area']:.1f} tok."
        a0.set_ylabel(f"{name}\n{cat.replace('_', ' ')}, {sub}\n{sid(cat, i)[1]}", fontsize=8, fontweight="bold", labelpad=8)
        for k, mo in enumerate(ms):
            mu, sd, thr = stats[cat][k]
            z = ((mo.map256(splits[cat].img_paths[i]) - mu) / sd).cpu().numpy()
            ak = ax[row, k + 1]
            ak.imshow(rgb256[sl])
            ak.imshow(z[sl], cmap="jet", alpha=0.5, vmin=0, vmax=a.zmax)
            if g256[sl].any():
                ak.contour(g256[sl], levels=[0.5], colors="white", linewidths=0.6)
            if k == 0:
                ak.plot([4, 4 + sb], [2 * h - 6, 2 * h - 6], color="white", lw=1.6)
            hit = c[f"d{k}"]
            if c.get("normal"):
                word, good = ("False alarm" if hit else "No alarm"), not hit
            else:
                word, good = ("Detected" if hit else "Missed"), bool(hit)
            ak.set_xlabel(word + f" ({c[f's{k}']:.2f} / {thr:.2f})", fontsize=8, fontweight="bold",
                          color="#1a7f37" if good else "#b42318", labelpad=6)
        for k in range(4):
            ax[row, k].set_xticks([])
            ax[row, k].set_yticks([])
    cax = f.add_axes([0.40, -0.035, 0.40, 0.012])
    cb = f.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, a.zmax), cmap="jet"), cax=cax, orientation="horizontal")
    cb.set_label(f"Anomaly z-score (fixed range 0-{a.zmax:g} in every panel)", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    for k, t in enumerate(["Input (GT in red)", r"Uniform $R_\mathrm{s}$", r"Uniform $R_\mathrm{d}$",
                           r"Layer-wise ($R_\mathrm{s}$/$R_\mathrm{d}$)"]):
        ax[0, k].set_title(t, fontsize=10, fontweight="bold", pad=8)
    f.savefig(os.path.join(a.out, "qualitative.pdf"), bbox_inches="tight", pad_inches=0.02)
    f.savefig(os.path.join(a.out, "qualitative.png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("saved", a.out, [(n, c["cat"], c["idx"]) for n, c in cases])


if __name__ == "__main__":
    main()
