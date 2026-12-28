"""Validation-based choice of the split k (number of leading layers, from layer
2, that read the 448 view; k = 0 is uniform 896, k = 8 uniform 448, k = 5 LBR).

The 30 Real-IAD categories are split into 15 validation and 15 test categories
(fixed permutation, seed 20261222). On the validation categories, among the
splits whose small-defect recall Q_k stays within delta points of uniform 448
(Q_k - Q_8 >= -delta) and, if a latency file is given, whose latency is at most
1.5 x that of uniform 896, the split with the highest mean P-AP is chosen; it is
then reported on the test categories. Q is the recall of defects covering at
most one 448-grid token at a 1% false-positive rate, the threshold being set
on half of the normal objects of each category (split by object, seed
20261222) and the false-positive rate measured on the other half. A secondary
analysis repeats the choice over 200 random halvings.

Inputs: the per-category results in results/realiad (main/ and split/) and the
per-image files written by tools/test.py for the same 27 models, named like
the per-category files with the suffix _perimage.csv:

    python tools/assignment_validation.py --perimage_dir runs/perimage --out results/analysis/assignment_validation
"""

import argparse
import hashlib
import json
import os
import sys
import zlib

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "realiad")
MODELS = {0: "main/uniform896", 1: "split/k1", 2: "split/k2", 3: "split/k3", 4: "split/k4", 5: "main/lbr",
          6: "split/k6", 7: "split/k7", 8: "main/baseline448"}
KS = list(range(9))
MET = ["I_AUROC", "I_AP", "P_AP", "P_F1", "AUPRO"]
REQ = ["I_AUROC", "I_AP", "P_AP"]
SEED, FPR, TOKEN = 20261222, 0.01, (256 / 28) ** 2
DELTAS = [0.0, 1.0, 2.0, 5.0, np.inf]


def per_class(k, run):
    r = pd.read_csv(os.path.join(ROOT, f"{MODELS[k]}_run{run}.csv"))
    r = r[r["category"] != "MEAN"].set_index("category")[MET].astype(float)
    assert len(r) == 30 and not r[REQ].isna().any().any()
    return r


def per_image(d, k, run):
    f = os.path.join(d, f"{MODELS[k]}_run{run}_perimage.csv")
    x = pd.read_csv(f, usecols=["category", "image", "label", "image_score", "defect_area_256"])
    assert x["category"].nunique() == 30, f
    return x


def calibration_objects(d):
    """Half of the normal objects of each category (fixed, independent of the model)."""
    cal = {}
    for c, g in d[d["label"] == 0].groupby("category"):
        objs = sorted(set(os.path.dirname(p) for p in g["image"]))
        np.random.default_rng([SEED, zlib.crc32(c.encode())]).shuffle(objs)
        cal[c] = set(objs[: len(objs) // 2])
    return cal


def counts(d, cal):
    out = {}
    for c, g in d.groupby("category"):
        nor = g[g["label"] == 0]
        inc = nor["image"].map(lambda p: os.path.dirname(p) in cal[c]).values
        thr = np.quantile(nor["image_score"].values[inc], 1 - FPR)
        ev = nor["image_score"].values[~inc]
        s = g[(g["label"] == 1) & (g["defect_area_256"] / TOKEN <= 1)]
        out[c] = ((s["image_score"].values > thr).sum(), len(s), (ev > thr).sum(), len(ev))
    return out


def small_recall(cc, cats):
    h, n, f, m = (sum(cc[c][i] for c in cats) for i in range(4))
    return 100 * h / n, n, 100 * f / m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perimage_dir", required=True)
    ap.add_argument("--latency", default=None, help='json {"0": ms, ..., "8": ms}')
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert not os.path.exists(a.out + "_main.csv"), a.out + "_main.csv exists"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    PC = {k: [per_class(k, r) for r in (1, 2, 3)] for k in KS}
    PI = {k: [per_image(a.perimage_dir, k, r) for r in (1, 2, 3)] for k in KS}
    cats = sorted(PC[0][0].index)
    cal = calibration_objects(PI[0][0])
    lat = json.load(open(a.latency)) if a.latency else None
    budget = 1.5 * lat["0"] if lat else None
    within = {k: (lat is None) or (lat[str(k)] <= budget) for k in KS}
    CC = {k: [counts(PI[k][r], cal) for r in range(3)] for k in KS}

    perm = np.random.default_rng(SEED).permutation(cats)
    V, T = sorted(perm[:15]), sorted(perm[15:])
    vh = hashlib.sha256(",".join(V).encode()).hexdigest()
    print(f"validation categories {V}\ntest categories {T}\nSHA-256 of the validation list {vh}")

    def select(r, cv, delta):
        P = {k: PC[k][r].loc[cv, "P_AP"].mean() for k in KS}
        Q = {k: small_recall(CC[k][r], cv)[0] for k in KS}
        feas = [k for k in KS if Q[k] - Q[8] >= -delta and within[k]]
        return (max(feas, key=lambda k: P[k]) if feas else None), P, Q

    rows = []
    for r in range(3):
        _, Pv, Qv = select(r, V, np.inf)
        print(f"\nrun {r + 1}, validation P_k / Q_k (%): " + "  ".join(f"k={k}: {100 * Pv[k]:.2f}/{Qv[k]:.1f}" for k in KS))
        test = {}
        for k in KS:
            m = PC[k][r].loc[T, MET].mean() * 100
            q, nq, fpr = small_recall(CC[k][r], T)
            test[k] = dict(m, Q_small=q, n_small=nq, FPR_real=fpr)
        for dl in DELTAS:
            kh, _, _ = select(r, V, dl)
            rec = dict(run=r + 1, delta=dl, k_selected=kh)
            for name, k in [("sel", kh), ("k8_448", 8), ("k0_896", 0), ("k5_LBR", 5)]:
                for mm, v in (test[k].items() if k is not None else []):
                    rec[f"{name}_{mm}"] = v
            rows.append(rec)
            if kh is None:
                print(f"  delta={dl:g}: no feasible split")
            else:
                t = test[kh]
                print(f"  delta={dl:g}: k={kh} | test P-AP {t['P_AP']:.2f} (448 {test[8]['P_AP']:.2f}, 896 {test[0]['P_AP']:.2f}, "
                      f"k5 {test[5]['P_AP']:.2f}) | I-AUROC {t['I_AUROC']:.2f} | Q {t['Q_small']:.1f} "
                      f"(448 {test[8]['Q_small']:.1f}, 896 {test[0]['Q_small']:.1f}, k5 {test[5]['Q_small']:.1f})")
    pd.DataFrame(rows).to_csv(a.out + "_main.csv", index=False)
    json.dump({"V": V, "T": T, "V_sha256": vh, "seed": SEED, "budget_ms": budget, "latency": lat},
              open(a.out + "_split.json", "w"), indent=1)

    rng = np.random.default_rng(1)
    sec = []
    for i in range(200):
        p = rng.permutation(cats)
        Vi, Ti = sorted(p[:15]), sorted(p[15:])
        for r in range(3):
            for dl in DELTAS:
                kh, _, _ = select(r, Vi, dl)
                dP = None if kh is None else 100 * (PC[kh][r].loc[Ti, "P_AP"].mean() - PC[5][r].loc[Ti, "P_AP"].mean())
                sec.append(dict(split=i, run=r + 1, delta=dl, k=kh, dPAP_vs_k5=dP))
    S = pd.DataFrame(sec)
    S.to_csv(a.out + "_secondary.csv", index=False)
    print("\n200 random halvings")
    for dl in DELTAS:
        x = S[S["delta"] == dl]
        print(f"  delta={dl:g}: " + "  ".join(f"k={k}:{100 * (x['k'] == k).mean():.1f}%" for k in KS if (x['k'] == k).any())
              + f" | none {100 * x['k'].isna().mean():.1f}% | test P-AP vs k5 {x['dPAP_vs_k5'].mean():+.2f}")


if __name__ == "__main__":
    sys.exit(main())
