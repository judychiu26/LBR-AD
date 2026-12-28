"""Per-image analyses of the three Real-IAD models (448, uniform 896, LBR).

Input: the per-image files written by tools/test.py, nine in total, ordered
448 x 3 runs, 896 x 3 runs, LBR x 3 runs.

    python tools/analyze_per_image.py size   F1 ... F9   # detection / localization by defect size
    python tools/analyze_per_image.py scores F1 ... F9   # image-score statistics

size: a defective image counts as detected when its image score exceeds the
95th percentile of the image scores of the normal test images of its
category; a defect counts as localized when its peak score inside the mask
exceeds the 95th percentile of the per-image map maxima of those normal
images. Areas are in tokens of the 448 grid (one token = (256/28)^2 pixels of
the 256 x 256 map). "rescued" is the share of defects found at 448 but missed
at 896 that LBR finds.

scores: I-AUROC with the top-1% image score and with the map maximum; the
normal 95th percentile and the defective median of the image score, both in
standard deviations of the normal scores of each category.

Each quantity is computed per run; the table lists the three runs, their mean,
minimum and maximum.
"""

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

NAMES = ["448", "896", "LBR"]
TOKEN = (256 / 28) ** 2


def size_bin(a):
    return "a) <=1 token" if a <= TOKEN else ("b) 1-4 tokens" if a <= 4 * TOKEN else "c) >4 tokens")


def size_run(paths):
    frames = [pd.read_csv(p) for p in paths]
    keep = ("category", "image", "label", "defect_type", "defect_area_256")
    for d, n in zip(frames, NAMES):
        d.columns = [c if c in keep else f"{c}_{n}" for c in d.columns]
    m = frames[0]
    for d in frames[1:]:
        m = m.merge(d.drop(columns=["category", "label", "defect_type", "defect_area_256"]), on="image",
                    validate="one_to_one")
    assert len(m) == len(frames[0])
    nor = m[m.label == 0]
    ano = m[(m.label == 1) & (m.defect_area_256 > 0)].copy()
    ano["size"] = ano.defect_area_256.map(size_bin)
    for n in NAMES:
        tp = nor.groupby("category")[f"max_map_{n}"].quantile(0.95)
        ti = nor.groupby("category")[f"image_score_{n}"].quantile(0.95)
        ano[f"px_{n}"] = ano[f"max_in_defect_{n}"].values > ano.category.map(tp).values
        ano[f"im_{n}"] = ano[f"image_score_{n}"].values > ano.category.map(ti).values
    r = {"n_defect": len(ano), "n_normal": len(nor)}
    for lv in ("im", "px"):
        for s, x in ano.groupby("size"):
            for n in NAMES:
                r[f"{lv} {s} {n}"] = 100 * x[f"{lv}_{n}"].mean()
        for t, x in ano.groupby("defect_type"):
            for n in NAMES:
                r[f"{lv} type {t} {n}"] = 100 * x[f"{lv}_{n}"].mean()
        miss = ano[f"{lv}_448"] & ~ano[f"{lv}_896"]
        r[f"{lv} rescued % (448 yes, 896 no)"] = 100 * (miss & ano[f"{lv}_LBR"]).sum() / miss.sum()
        r[f"{lv} n(448 yes, 896 no)"] = int(miss.sum())
        c = ano.groupby("category")[[f"{lv}_448", f"{lv}_896"]].mean()
        r[f"{lv} categories 896<448"] = int((c[f"{lv}_896"] < c[f"{lv}_448"]).sum())
    sep = {}
    for cat, x in m.groupby("category"):
        for n in NAMES:
            nn, aa = x[x.label == 0][f"image_score_{n}"], x[x.label == 1][f"image_score_{n}"]
            sep[(cat, n)] = (aa.median() - nn.quantile(0.95)) / nn.std()
    cats = sorted({k[0] for k in sep})
    r["sep categories 896<448"] = sum(sep[(c, "896")] < sep[(c, "448")] for c in cats)
    for n in NAMES:
        r[f"sep mean {n}"] = float(np.mean([sep[(c, n)] for c in cats]))
    return r


def scores_run(paths):
    r = {}
    for n, p in zip(NAMES, paths):
        d = pd.read_csv(p)
        a1, a2, tail, dmed = [], [], [], []
        for _, x in d.groupby("category"):
            y = (x.label > 0).astype(int).values
            a1.append(roc_auc_score(y, x.image_score.values))
            a2.append(roc_auc_score(y, x.max_map.values))
            nn, aa = x[x.label == 0].image_score, x[x.label > 0].image_score
            tail.append((nn.quantile(0.95) - nn.mean()) / nn.std())
            dmed.append((aa.median() - nn.mean()) / nn.std())
        r[f"1) I-AUROC top-1% score {n}"] = 100 * np.mean(a1)
        r[f"2) I-AUROC map maximum {n}"] = 100 * np.mean(a2)
        r[f"3a) normal 95th percentile (sd) {n}"] = np.mean(tail)
        r[f"3b) defective median (sd) {n}"] = np.mean(dmed)
        r[f"3c) separation = 3b - 3a {n}"] = np.mean(dmed) - np.mean(tail)
    return r


def main():
    mode, paths = sys.argv[1], sys.argv[2:]
    assert mode in ("size", "scores") and len(paths) == 9, __doc__
    fn = size_run if mode == "size" else scores_run
    runs = [fn([paths[k], paths[3 + k], paths[6 + k]]) for k in range(3)]
    t = pd.DataFrame(runs).T
    t.columns = ["run1", "run2", "run3"]
    t["mean"] = t[["run1", "run2", "run3"]].mean(axis=1)
    t["min"] = t[["run1", "run2", "run3"]].min(axis=1)
    t["max"] = t[["run1", "run2", "run3"]].max(axis=1)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 300)
    print((t.sort_index() if mode == "scores" else t).round(2).to_string())


if __name__ == "__main__":
    main()
