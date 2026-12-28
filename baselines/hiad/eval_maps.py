"""Score exported HiAD maps with the evaluation protocol used for every method.

    python baselines/hiad/eval_maps.py --maps hiad_results/dinomaly_RealIAD/maps512 \
        --out results/hiad/dinomaly_realiad_run1.csv

Each map (full image at 512) is center-cropped to 448, resized bilinearly to
256 and smoothed with a 5 x 5 Gaussian (sigma 4). Each mask is resized to
512 x 512, center-cropped to 448 and resized to 256 with nearest neighbor.
The image score is the mean of the top 1% of map values. Metrics are computed
per category and averaged. If the meta files used absolute paths from another
machine, --from/--to rewrites the mask paths.
"""

import argparse
import csv
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from lbr.evaluation import METRICS, category_metrics, gaussian_kernel  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", required=True, help="folder of maps512_<category>.npz, or one npz with all categories")
    ap.add_argument("--out", required=True)
    ap.add_argument("--from", dest="src", default="")
    ap.add_argument("--to", dest="dst", default="")
    ap.add_argument("--size", default=512, type=int)
    ap.add_argument("--crop", default=448, type=int)
    ap.add_argument("--map_size", default=256, type=int)
    ap.add_argument("--kappa", default=0.01, type=float)
    ap.add_argument("--check", action="store_true", help="only check that every mask path exists")
    a = ap.parse_args()
    assert a.check or not os.path.exists(a.out), f"{a.out} exists"
    files = sorted(f for f in glob.glob(os.path.join(a.maps, "*.npz")) if not f.endswith(".tmp.npz")) \
        if os.path.isdir(a.maps) else [a.maps]
    assert files, f"no npz found in {a.maps}"

    def remap(p):
        if not a.src:
            return p
        assert p.startswith(a.src), f"path does not start with --from: {p}"
        return a.dst + p[len(a.src):]
    data = []
    for fp in files:
        z = np.load(fp)
        assert z["maps"].shape[-1] == a.size, f"{fp}: maps are {z['maps'].shape[-1]}, expected {a.size}"
        lab = z["label"].astype(int)
        mp = [remap(str(m)) if l == 1 else None for m, l in zip(z["mask"], lab)]
        miss = [p for p in mp if p is not None and not os.path.isfile(p)]
        assert not miss, f"{fp}: {len(miss)} masks not found, e.g. {miss[:3]}"
        data.append((fp, z, lab, mp))
    print(f"{len(files)} files, {sum(len(d[2]) for d in data)} images, all masks found")
    if a.check:
        return

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gk = gaussian_kernel(5, 4).to(dev)
    gtf = transforms.Compose([transforms.Resize((a.size, a.size)), transforms.CenterCrop(a.crop), transforms.ToTensor()])
    o = (a.size - a.crop) // 2
    rows = []
    for fp, z, lab, mp in data:
        cls = z["clsname"]
        for c in sorted(set(cls)):
            idx = np.where(cls == c)[0]
            gts, prs, sps = [], [], []
            for i in idx:
                m = torch.as_tensor(z["maps"][i].astype(np.float32))[None, None, o:o + a.crop, o:o + a.crop].to(dev)
                m = gk(F.interpolate(m, size=a.map_size, mode="bilinear", align_corners=False))
                g = torch.zeros(1, 1, a.crop, a.crop) if mp[i] is None else gtf(Image.open(mp[i]))[None]
                g = F.interpolate(g, size=a.map_size, mode="nearest").bool()
                if g.shape[1] > 1:
                    g = torch.max(g, dim=1, keepdim=True)[0]
                flat = m.flatten(1)
                k = int(flat.shape[1] * a.kappa)
                sps.append(torch.sort(flat, dim=1, descending=True)[0][:, :k].mean(1).item())
                gts.append(g[0, 0].numpy())
                prs.append(m[0, 0].cpu().numpy())
            r = category_metrics(lab[idx], np.array(sps), np.stack(gts), np.stack(prs))
            rows.append([str(c)] + [float(v) for v in r])
            print(f"{c:20s} " + " ".join(f"{100 * v:6.2f}" for v in r[0:]), flush=True)
    rows.sort(key=lambda r: r[0])
    mean = np.mean([r[1:] for r in rows], axis=0)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["category"] + METRICS)
        for r in rows + [["MEAN"] + list(mean)]:
            w.writerow([r[0]] + [f"{v:.6f}" for v in r[1:]])
    print("MEAN " + " ".join(f"{100 * v:.2f}" for v in mean))


if __name__ == "__main__":
    main()
