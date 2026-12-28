"""Tables and assignment search from the per-layer probe (tools/probe_layers.py).

    python tools/probe_report.py native  probes/dinov3 results/probes/dinov3_native
    python tools/probe_report.py fused   probes/dinov3 results/probes/dinov3_fused --search
    python tools/probe_report.py pooled  probes/dinov3 results/probes/dinov3_pooled

Every distance map is standardized with the mean and standard deviation of its
category's 200 scored images.

native: each layer on its own token grid; image score = mean of the top 1% of
    tokens (at least one); P-AP = pixel AP after bilinear resizing to 128 x 128.
fused: maps resized to 128 x 128 and averaged over layers 2-9 for a given
    assignment of a resolution to each layer; image score = mean of the top 164
    pixels (1%). `--search` evaluates all 3^8 assignments of {448, 672, 896} and
    reports the marginal P-AP gain of each layer and the resolutions used by the
    100 best assignments.
pooled: per-layer P-AP of the 448 view versus the 896 view average-pooled to the
    28 x 28 grid (requires `--pooled896` at extraction), and fused 4:4 splits.
"""

import csv
import glob
import itertools
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

LAYERS = [2, 3, 4, 5, 6, 7, 8, 9]


def load(d):
    fs = sorted(glob.glob(os.path.join(d, "*.npz")))
    z0 = np.load(fs[0])
    patch = int(z0["patch"]) if "patch" in z0.files else 16
    res = sorted({int(k.split("_")[0][1:]) for k in z0.files if k.startswith("R")})
    return fs, patch, res


def guard(prefix, exts):
    for e in exts:
        assert not os.path.exists(prefix + e), prefix + e + " exists"
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)


# ------------------------------------------------------------------------ native
def native(d, prefix):
    guard(prefix, ("_layers.csv", "_summary.txt"))
    fs, patch, res = load(d)

    def up(x, T):
        return F.interpolate(torch.from_numpy(x).view(-1, 1, T, T), size=128, mode="bilinear",
                             align_corners=False)[:, 0].numpy()

    R = {(l, r): [] for l in LAYERS for r in res}
    for f in fs:
        z = np.load(f)
        y, gt = z["y"], z["gt128"]
        for r in res:
            T = r // patch
            k = max(1, round(0.01 * T * T))
            for l in LAYERS:
                x = z[f"R{r}_L{l}"].astype(np.float32)
                s = (x - x.mean()) / (x.std() + 1e-6)
                img = np.sort(s, 1)[:, -k:].mean(1)
                R[(l, r)].append([roc_auc_score(y, img), average_precision_score(gt.ravel(), up(s, T).ravel())])
    lines = [f"{d}: patch {patch}, {len(fs)} categories; native token grid, top-1% image score",
             "layer " + " ".join(f"{r:>7d}" for r in res) + "  | " + " ".join(f"{r:>7d}" for r in res)]
    with open(prefix + "_layers.csv", "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["layer", "res", "I_AUROC", "P_AP"])
        for l in LAYERS:
            m = {r: 100 * np.mean(R[(l, r)], 0) for r in res}
            bi, bp = max(res, key=lambda r: m[r][0]), max(res, key=lambda r: m[r][1])
            lines.append(f"L{l:<4d} " + " ".join(f"{m[r][0]:6.2f}{'*' if r == bi else ' '}" for r in res) + "  | "
                         + " ".join(f"{m[r][1]:6.2f}{'*' if r == bp else ' '}" for r in res))
            for r in res:
                w.writerow([l, r, f"{m[r][0]:.3f}", f"{m[r][1]:.3f}"])
    finish(prefix, lines)


# ------------------------------------------------------------------------- fused
def ap_torch(score, lab):
    """Average precision as in sklearn (ties share one threshold), on the GPU."""
    s, idx = torch.sort(score, descending=True)
    l = lab[idx].double()
    last = torch.ones_like(s, dtype=torch.bool)
    last[:-1] = s[1:] != s[:-1]
    tp = torch.cumsum(l, 0)[last]
    n = torch.nonzero(last).squeeze(1).double() + 1
    prec, rec = tp / n, tp / tp[-1]
    drec = torch.diff(rec, prepend=torch.zeros(1, dtype=rec.dtype, device=rec.device))
    return float((drec * prec).sum())


def fused(d, prefix, search):
    guard(prefix, ("_layers.csv", "_summary.txt"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fs, patch, res = load(d)

    def zmap(z, l, r):
        x = torch.from_numpy(z[f"R{r}_L{l}"].astype(np.float32)).to(dev)
        x = (x - x.mean()) / (x.std(unbiased=False) + 1e-6)
        T = r // patch
        return F.interpolate(x.view(-1, 1, T, T), size=128, mode="bilinear", align_corners=False)[:, 0]

    def ev(maps, y, gt):
        s = torch.stack(maps).mean(0)
        img = torch.sort(s.reshape(len(s), -1), 1)[0][:, -164:].mean(1).cpu().numpy()
        return roc_auc_score(y, img), ap_torch(s.reshape(-1), gt)

    combos = {f"all {r}": {l: r for l in LAYERS} for r in res}
    if 448 in res and 896 in res:
        combos["layers 2-5 at 448, 6-9 at 896"] = {l: (448 if l <= 5 else 896) for l in LAYERS}
        combos["layers 2-5 at 896, 6-9 at 448"] = {l: (896 if l <= 5 else 448) for l in LAYERS}
    sr = [r for r in (448, 672, 896) if r in res]
    allas = list(itertools.product(sr, repeat=8)) if search and len(sr) == 3 else []
    per = {(l, r): [] for l in LAYERS for r in res}
    com = {c: [] for c in combos}
    acc = {a: [] for a in allas}
    for i, f in enumerate(fs):
        z = np.load(f)
        y = z["y"]
        gt = torch.from_numpy(z["gt128"].reshape(-1) > 0).to(dev)
        Z = {(l, r): zmap(z, l, r) for l in LAYERS for r in res}
        for k in per:
            per[k].append(ev([Z[k]], y, gt))
        for c, a in combos.items():
            com[c].append(ev([Z[(l, a[l])] for l in LAYERS], y, gt))
        for a in allas:
            acc[a].append(ev([Z[(l, r)] for l, r in zip(LAYERS, a)], y, gt))
        print(f"{i + 1}/{len(fs)} {os.path.basename(f)}", flush=True)
    lines = [f"{d}: patch {patch}, {len(fs)} categories; maps fused at 128 x 128, top-164-pixel image score",
             "", "per layer: I-AUROC | P-AP", "layer " + " ".join(f"{r:>7d}" for r in res) + "  | " +
             " ".join(f"{r:>7d}" for r in res)]
    with open(prefix + "_layers.csv", "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["layer", "res", "I_AUROC", "P_AP"])
        for l in LAYERS:
            m = {r: 100 * np.mean(per[(l, r)], 0) for r in res}
            lines.append(f"L{l:<4d} " + " ".join(f"{m[r][0]:7.2f}" for r in res) + "  | " +
                         " ".join(f"{m[r][1]:7.2f}" for r in res))
            for r in res:
                w.writerow([l, r, f"{m[r][0]:.3f}", f"{m[r][1]:.3f}"])
    lines += ["", "fused assignments"]
    for c in combos:
        m = 100 * np.mean(com[c], 0)
        lines.append(f"{c:32s} I-AUROC {m[0]:6.2f}  P-AP {m[1]:6.2f}")
    if allas:
        M = {a: 100 * np.mean(acc[a], 0) for a in allas}
        with open(prefix + "_search.csv", "w", newline="") as fo:
            w = csv.writer(fo)
            w.writerow([f"L{l}" for l in LAYERS] + ["I_AUROC", "P_AP"])
            for a in allas:
                w.writerow(list(a) + [f"{M[a][0]:.3f}", f"{M[a][1]:.3f}"])
        items = sorted(allas, key=lambda a: -M[a][1])
        split = (448,) * 4 + (896,) * 4
        lines += ["", f"{len(allas)} assignments: 4:4 split P-AP {M[split][1]:.2f} (rank {items.index(split) + 1}), "
                      f"best {M[items[0]][1]:.2f}; I-AUROC range {min(m[0] for m in M.values()):.2f}-"
                      f"{max(m[0] for m in M.values()):.2f}",
                  "marginal P-AP gain per layer (mean over the other layers' assignments); share of the top 100 using 448"]
        top = items[:100]
        for j, l in enumerate(LAYERS):
            g = {r: np.mean([M[a][1] for a in allas if a[j] == r]) for r in sr}
            lines.append(f"L{l}: 672-448 {g[672] - g[448]:+.2f}  896-448 {g[896] - g[448]:+.2f}  "
                         f"top-100 at 448 {100 * np.mean([a[j] == 448 for a in top]):3.0f}%")
    finish(prefix, lines)


# ------------------------------------------------------------------------ pooled
def pooled(d, prefix):
    guard(prefix, ("_summary.txt",))
    fs, patch, _ = load(d)

    def up(x, T):
        return F.interpolate(torch.from_numpy(x).view(-1, 1, T, T), size=128, mode="bilinear",
                             align_corners=False)[:, 0].numpy()

    S, D = [2, 3, 4, 5], [6, 7, 8, 9]
    cfgs = {"layers 2-5 at 448, 6-9 at 896 (two passes)": [("R448", l) for l in S] + [("R896", l) for l in D],
            "layers 2-5 pooled 896, 6-9 at 896 (one pass)": [("P896", l) for l in S] + [("R896", l) for l in D],
            "all 448": [("R448", l) for l in S + D],
            "all pooled 896 (28 x 28)": [("P896", l) for l in S + D]}
    per, R = {}, {c: [] for c in cfgs}
    for f in fs:
        z = np.load(f)
        y, gt, cache = z["y"], z["gt128"], {}

        def zmap(k, l):
            if (k, l) not in cache:
                x = z[f"{k}_L{l}"].astype(np.float32)
                cache[(k, l)] = up((x - x.mean()) / (x.std() + 1e-6), 56 if k == "R896" else 28)
            return cache[(k, l)]
        for l in range(12):
            for k in ("R448", "P896"):
                per.setdefault((k, l), []).append(average_precision_score(gt.ravel(), zmap(k, l).ravel()))
        for c, kl in cfgs.items():
            s = np.mean([zmap(k, l) for k, l in kl], 0)
            img = np.sort(s.reshape(len(s), -1), 1)[:, -164:].mean(1)
            R[c].append([roc_auc_score(y, img), average_precision_score(gt.ravel(), s.ravel())])
    lines = ["per-layer P-AP: 448 view vs 896 view pooled to 28 x 28 (784 tokens each)"]
    for l in range(12):
        lines.append(f"L{l:<3d} 448 {100 * np.mean(per[('R448', l)]):6.2f}   pooled896 {100 * np.mean(per[('P896', l)]):6.2f}")
    lines += ["", f"{'assignment':48s} {'I-AUROC':>8s} {'P-AP':>8s}"]
    for c in cfgs:
        m = 100 * np.mean(R[c], 0)
        lines.append(f"{c:48s} {m[0]:8.2f} {m[1]:8.2f}")
    finish(prefix, lines)


def finish(prefix, lines):
    txt = "\n".join(lines)
    print(txt)
    open(prefix + "_summary.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    mode, d, prefix = sys.argv[1], sys.argv[2], sys.argv[3]
    {"native": lambda: native(d, prefix), "fused": lambda: fused(d, prefix, "--search" in sys.argv),
     "pooled": lambda: pooled(d, prefix)}[mode]()
