"""Draw Fig. 1 (resolution.pdf) and Fig. 3 (transfer.pdf) of the paper from the files in results/.

Fig. 1(a): pixel AP of the training-free per-layer probe, 896 minus 448, for frozen DINOv3 and DINOv2
           (results/analysis/probe_dinov3/layers_448_672_896.txt, results/analysis/probe_dinov2/layers.txt).
Fig. 1(b): image AUROC and pixel AP of the trained Real-IAD models uniform 448, uniform 896 and LBR
           (three-run means, results/realiad/main/).
Fig. 3:    LBR minus uniform 448 on the nine datasets (three-run means of the main tables).

Means over runs follow tools/make_tables.py (each run's category mean rounded to two decimals).

    python tools/paper_figures.py --out figs
"""

import argparse
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.make_tables import ROOT, mean  # noqa: E402

LAYERS = list(range(2, 10))
NAVY, TEAL, RED, GRAY = "#193650", "#00786F", "#B14B22", "#63798C"
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "Nimbus Roman No9 L", "TeX Gyre Termes",
                                    "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.unicode_minus": True,
                     "font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "xtick.major.size": 0, "ytick.major.size": 0})


def probe_pap(path):
    """Pixel AP per layer at each resolution from a probe table (right block of each row)."""
    res, out = None, {}
    for line in open(path):
        if line.startswith("Layer"):
            res = [int(x) for x in line.split("|")[1].split()]
        m = re.match(r"^L(\d+)\s", line)
        if m and res:
            vals = [float(x.rstrip("*")) for x in line.split("|")[1].split()[:len(res)]]
            out[int(m.group(1))] = dict(zip(res, vals))
    return out


def figure1(out):
    v3 = probe_pap(os.path.join(ROOT, "analysis/probe_dinov3/layers_448_672_896.txt"))
    v2 = probe_pap(os.path.join(ROOT, "analysis/probe_dinov2/layers.txt"))
    fig, (a, b) = plt.subplots(2, 1, figsize=(4.4, 4.6), gridspec_kw={"height_ratios": [1, 1.1]})
    fig.subplots_adjust(hspace=.74)
    for probe, color, marker, label in [(v3, TEAL, "o", "DINOv3"), (v2, RED, "s", "DINOv2")]:
        a.plot(LAYERS, [probe[l][896] - probe[l][448] for l in LAYERS], marker + "-", color=color, label=label, ms=4)
    a.axhline(0, color=GRAY, lw=.7)
    a.set_xticks(LAYERS)
    a.set_yticks([-8, -4, 0, 4, 8])
    a.set_ylim(-9, 10)
    a.legend(frameon=False, loc="lower right", fontsize=8)
    a.set_title("(a)   Frozen layers: 896 minus 448", loc="left", fontsize=9, weight="bold")
    a.set_xlabel("Encoder layer (zero-based)", labelpad=1)
    a.set_ylabel("Δ P-AP (points)")

    pts = [mean(f"realiad/main/{k}", (1, 2, 3)) for k in ("baseline448", "uniform896", "lbr")]
    pts = [(p["I_AUROC"], p["P_AP"]) for p in pts]
    b.set_title("(b)   Trained models: detection and localization", loc="left", fontsize=9, weight="bold")
    b.set_xlim(90.32, 91.68)
    b.set_ylim(46.5, 62.6)
    b.set_xticks([90.5, 90.75, 91, 91.25, 91.5])
    b.set_yticks([48, 52, 56, 60])
    b.grid(color="#e2e7ee", lw=.6)
    b.set_axisbelow(True)
    b.set_xlabel("Image AUROC (%)")
    b.set_ylabel("Pixel AP (%)")
    for i, (pt, name, color, offset) in enumerate(zip(pts, ["Uniform 448", "Uniform 896", "LBR"], [NAVY, RED, TEAL],
                                                      [(-76, -5), (-21, 6), (-9, 6)])):
        b.scatter(*pt, s=40, marker=["o", "s", "D"][i], color=color, zorder=3)
        b.annotate(name, pt, xytext=offset, textcoords="offset points", color=color, weight="bold", fontsize=8.5)
        if i:
            b.annotate("", pt, pts[i - 1], arrowprops=dict(arrowstyle="-|>", color=color, lw=1.65, shrinkA=5, shrinkB=5))
    b.text(90.34, 50.25, "Higher resolution", color=RED, fontsize=8.5)
    b.text(91.05, 56.35, "Layer selection", color=TEAL, fontsize=8.5)
    fig.savefig(os.path.join(out, "resolution.pdf"), bbox_inches="tight", pad_inches=.05)
    plt.close(fig)


def figure3(out):
    sets = [("Real-IAD", "realiad/main"), ("VisA", "benchmarks/visa"), ("MVTec AD 2", "benchmarks/mvtec2"),
            ("MVTec AD", "benchmarks/mvtec"), ("MPDD", "benchmarks/mpdd"), ("BTAD", "benchmarks/btad"),
            ("MANTA-Tiny", "manta"), ("Real-IAD Variety", "variety"), ("ADNet", "adnet")]
    rows = []
    for name, pre in sets:
        a, b = mean(f"{pre}/baseline448", (1, 2, 3)), mean(f"{pre}/lbr", (1, 2, 3))
        rows.append((name, round(b["P_AP"], 2) - round(a["P_AP"], 2), round(b["I_AUROC"], 2) - round(a["I_AUROC"], 2)))
    rows.sort(key=lambda r: -r[1])                          # ordered by the change in pixel AP
    fig, a = plt.subplots(figsize=(4, 2.8))
    for i, (_, dp, di) in enumerate(rows):
        a.plot([dp, di], [i, i], color="#b1c1cd")
        a.plot(dp, i, "o", color=TEAL, label="Pixel AP" if not i else "")
        a.plot(di, i, "D", ms=4, color=RED, label="Image AUROC" if not i else "")
    a.axvline(0, c=NAVY, lw=.8)
    a.set_yticks(range(len(rows)), [r[0] for r in rows])
    a.invert_yaxis()
    a.set_xticks([-5, 0, 5, 10])
    a.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.48, 1.19), fontsize=8)
    a.set_xlabel("LBR minus uniform 448 (points)")
    fig.savefig(os.path.join(out, "transfer.pdf"), bbox_inches="tight", pad_inches=.05)
    plt.close(fig)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="figs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from matplotlib import font_manager
    used = font_manager.findfont(font_manager.FontProperties(family="serif"))
    print("font:", os.path.basename(used))
    figure1(a.out)
    for name, dp, di in figure3(a.out):
        print(f"{name:18s} pixel AP {dp:+.2f}  image AUROC {di:+.2f}")


if __name__ == "__main__":
    main()
