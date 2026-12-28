"""Recompute the result tables of the paper from the files in results/.

    python tools/make_tables.py                 # all tables, Markdown
    python tools/make_tables.py --table main    # one table

All values are percentages. Multi-run entries are means over runs; per run the
category-mean is taken from the MEAN row of each file. `--rounding per_run`
(default) rounds each run's mean to two decimals before averaging, as in the
paper; `--rounding none` averages at full precision (the two differ by at most
0.01).
"""

import re
import argparse
import csv
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
METRICS = ["I_AUROC", "I_AP", "I_F1", "P_AUROC", "P_AP", "P_F1", "AUPRO"]
ROUNDING = "per_run"


def run_mean(rel):
    with open(os.path.join(ROOT, rel)) as f:
        row = [r for r in csv.DictReader(f) if r["category"] == "MEAN"][0]
    return {k: 100 * float(row[k]) for k in METRICS}


def mean(prefix, runs):
    vals = [run_mean(f"{prefix}_run{i}.csv") for i in runs]
    if ROUNDING == "per_run":
        vals = [{k: round(v[k], 2) for k in METRICS} for v in vals]
    return {k: sum(v[k] for v in vals) / len(vals) for k in METRICS}


def rng(prefix, runs, key="I_AUROC"):
    v = [run_mean(f"{prefix}_run{i}.csv")[key] for i in runs]
    return min(v), max(v)


def fmt(d, keys=METRICS):
    return [f"{d[k]:.2f}" for k in keys]


# display names: result files use short identifiers (baseline448, lbr, ...); tables use the names below
NAMES = {
    "baseline448": "Uniform 448", "uniform448": "Uniform 448", "uniform672": "Uniform 672", "uniform896": "Uniform 896",
    "lbr": "LBR", "Ours, baseline448": "Ours, uniform 448", "Ours, 448 (all layers)": "Ours, uniform 448", "Ours, lbr": "Ours, LBR",
    "mix": "Both views in every layer", "reversed_split": "Reversed (layers 2-6 at 896, 7-9 at 448)",
    "shallow448_deep672": "Layers 2-5 at 448, 6-9 at 672", "shallow448_deep896": "Layers 2-5 at 448, 6-9 at 896",
    "shallow896_deep448": "Layers 2-5 at 896, 6-9 at 448",
    "default": "Default (1 view, mining factor 0.01, batch 8)", "default (run 1)": "Default (run 1)",
    "lambda0": "λ = 0", "lambda_learned_gate": "Learned λ gate",
    "views1_factor0.1": "1 view, mining factor 0.1", "views2_factor0.01": "2 views, mining factor 0.01",
    "views2_factor0.1_dsr": "2 views, mining factor 0.1 (DSR)",
    "views2_factor0.1_dsr_batch4": "2 views, mining factor 0.1 (DSR), batch 4", "views3_factor0.1": "3 views, mining factor 0.1",
    "batch16": "Batch 16", "dinomaly_recipe": "Dinomaly recipe (batch 16, AMSGrad, factor 0.1)",
    "clc_average_then_ln": "CLC: average before LayerNorm", "clc_no_ln": "CLC: no LayerNorm",
    "groups_2-6_7-9": "Targets: layers 2-6 / 7-9", "shallow448_2-3_672_4-5": "Layers 2-3 at 448, 4-5 at 672, 6-9 at 896",
    "layers 2-5 at 448": "Layers 2-5 at 448, 6-9 at 896",
    "linear_single": "Linear attention, 1 view", "linear_dsr": "Linear attention, DSR",
    "dla_single": "DLA, 1 view", "dla_dsr": "DLA, DSR",
    "HiAD + dinomaly": "HiAD + Dinomaly", "HiAD + inpformer": "HiAD + INP-Former", "HiAD + dinomaly (one run)": "HiAD + Dinomaly (one run)",
}


def show_header(h):
    h = h.replace("448 ", "Uniform 448 ", 1) if h.startswith("448 ") else h
    for a, b in (("I_AUROC", "I-AUROC"), ("I_AP", "I-AP"), ("I_F1", "I-F1"), ("P_AUROC", "P-AUROC"), ("P_AP", "P-AP"),
                 ("P_F1", "P-F1"), ("delta", "δ (points)")):
        h = h.replace(a, b)
    return h


def table(title, header, rows, note=None):
    print(f"\n### {title}\n")
    if note:
        print(note + "\n")
    body = []
    for r in rows:
        cells = []
        for c in r:
            cells += c if isinstance(c, list) else [c]
        body.append([NAMES.get(c, c) for c in cells])
    print("| " + " | ".join(show_header(h) for h in header) + " |")
    print("|" + "|".join([":---:"] * len(header)) + "|")
    for cells in body:
        print("| " + " | ".join(cells) + " |")



R3, R2, R1 = (1, 2, 3), (1, 2), (1,)
I, P = ["I_AUROC"], ["P_AP"]


def t_main():
    rows = [["Ours, 448 (all layers)", fmt(mean("realiad/main/baseline448", R3))],
            ["Ours, LBR", fmt(mean("realiad/main/lbr", R3))],
            ["Dinomaly (our reproduction with DINOv3 ViT-B/16; mean of two runs)", fmt(mean("realiad/dinomaly_reproduction/dinomaly", (1, 3)))]]
    table("Real-IAD (mean over three runs; κ = 1%)", ["Model"] + METRICS, rows,
          note="κ (kappa): fraction of the highest anomaly-map values averaged into the image score.")
    rows = []
    for k in ("baseline448", "uniform896", "lbr"):
        runs = tuple(i for i in R3 if os.path.exists(os.path.join(ROOT, f"realiad/kappa0.001/{k}_run{i}.csv")))
        lo, hi = rng(f"realiad/kappa0.001/{k}", runs)
        rows.append([k, str(len(runs)), fmt(mean(f"realiad/kappa0.001/{k}", runs), ["I_AUROC", "I_AP", "I_F1"]),
                     f"{lo:.2f}-{hi:.2f}"])
    table("Real-IAD with κ = 0.1% (mean over the listed runs; pixel metrics do not depend on κ)",
          ["Model", "Runs", "I_AUROC", "I_AP", "I_F1", "I_AUROC range"], rows)


def t_tradeoff():
    rows = [[k, fmt(mean(f"realiad/main/{k}", R3), I + P)] for k in ("baseline448", "uniform896", "lbr")]
    table("Resolution trade-off on Real-IAD (mean over three runs)", ["Model", "I_AUROC", "P_AP"], rows)


def t_resolution():
    rows = [[k, fmt(run_mean(f"realiad/resolution/{k}_run1.csv"), I + P)]
            for k in ("uniform448", "uniform672", "uniform896", "shallow448_deep672", "shallow448_deep896",
                      "shallow896_deep448")]
    table("Resolution study on Real-IAD (one run; shallow = layers 2-5, deep = layers 6-9)", ["Model", "I_AUROC", "P_AP"], rows)


def t_split():
    rows = [["k=0 (uniform 896)", fmt(mean("realiad/main/uniform896", R3), I + P)]]
    for k in (1, 2, 3, 4):
        rows.append([f"k={k}", fmt(mean(f"realiad/split/k{k}", R3), I + P)])
    rows.append(["k=5 (LBR)", fmt(mean("realiad/main/lbr", R3), I + P)])
    for k in (6, 7):
        rows.append([f"k={k}", fmt(mean(f"realiad/split/k{k}", R3), I + P)])
    rows.append(["k=8 (uniform 448)", fmt(mean("realiad/main/baseline448", R3), I + P)])
    table("Split sweep on Real-IAD (mean over three runs)", ["k", "I_AUROC", "P_AP"], rows,
          note="k: number of layers, starting from layer 2, that read the 448 view; the other layers read the 896 view.")


def t_benchmarks():
    rows = []
    for d, name in [("mvtec", "MVTec AD"), ("visa", "VisA"), ("mpdd", "MPDD"), ("btad", "BTAD"), ("mvtec2", "MVTec AD 2"),
                    ("variety", "Real-IAD Variety"), ("adnet", "ADNet"), ("manta", "MANTA-Tiny")]:
        pre = f"benchmarks/{d}" if d in ("mvtec", "visa", "mpdd", "btad", "mvtec2") else d
        for k in ("baseline448", "lbr"):
            rows.append([name, k, fmt(mean(f"{pre}/{k}", R3))])
    table("Benchmarks (mean over three runs)", ["Dataset", "Model"] + METRICS, rows)
    rows = [[k, fmt(mean(f"variety/{k}", R2))] for k in ("mix", "baseline448", "uniform896", "lbr", "reversed_split")]
    table("Real-IAD Variety (mean over runs 1-2)", ["Model"] + METRICS, rows)


def t_decoder():
    rows = []
    for k in ("linear_single", "linear_dsr", "dla_single", "dla_dsr"):
        a, b = run_mean(f"realiad/decoder/baseline448_{k}_run1.csv"), run_mean(f"realiad/decoder/lbr_{k}_run1.csv")
        rows.append([k, fmt(a, ["I_AUROC", "P_AP", "AUPRO"]), fmt(b, ["I_AUROC", "P_AP", "AUPRO"])])
    table("Decoder controls on Real-IAD (one run)", ["Attention / training", "448 I_AUROC", "448 P_AP", "448 AUPRO", "LBR I_AUROC", "LBR P_AP", "LBR AUPRO"], rows,
          note="DLA: differential linear attention. DSR: dual-view stochastic reconstruction (two dropout masks per image). All four models of each column were trained on one RTX 5090.")


def t_ablation():
    rows = [["default", fmt(mean("realiad/main/baseline448", R3), I + P), fmt(mean("realiad/main/lbr", R3), I + P)]]
    for k in ("lambda0", "views1_factor0.1", "views2_factor0.01", "views2_factor0.1_dsr", "views3_factor0.1", "batch16",
              "dinomaly_recipe"):
        rows.append([k, fmt(mean(f"realiad/ablation/baseline448_{k}", R3), I + P),
                     fmt(mean(f"realiad/ablation/lbr_{k}", R3), I + P)])
    rows.append(["views2_factor0.1_dsr_batch4", "--", "--", fmt(mean("realiad/ablation/lbr_views2_factor0.1_dsr_batch4", R3), I + P)])
    table("Ablations on Real-IAD (mean over three runs)", ["Setting", "448 I_AUROC", "448 P_AP", "LBR I_AUROC", "LBR P_AP"], rows,
          note="Mining factor: fraction of the gradient kept for easy tokens in the hard-mined loss. DSR: dual-view stochastic reconstruction.")
    rows = [["default (run 1)", fmt(run_mean("realiad/main/baseline448_run1.csv"), I + P),
             fmt(run_mean("realiad/main/lbr_run1.csv"), I + P)]]
    for k in ("lambda_learned_gate", "clc_average_then_ln", "clc_no_ln"):
        rows.append([k, fmt(run_mean(f"realiad/ablation/baseline448_{k}_run1.csv"), I + P),
                     fmt(run_mean(f"realiad/ablation/lbr_{k}_run1.csv"), I + P)])
    for k in ("groups_2-6_7-9", "shallow448_2-3_672_4-5"):
        rows.append([k, "--", "--", fmt(run_mean(f"realiad/ablation/lbr_{k}_run1.csv"), I + P)])
    rows.append(["layers 2-5 at 448", "--", "--", fmt(run_mean("realiad/resolution/shallow448_deep896_run1.csv"), I + P)])
    table("Exploratory controls on Real-IAD (one run)", ["Setting", "448 I_AUROC", "448 P_AP", "LBR I_AUROC", "LBR P_AP"], rows)


def t_mechanism():
    rows = [["DLA (LBR)", fmt(mean("realiad/main/lbr", R3), I + P)]]
    for k, name in (("include_self", "Context includes the token itself"), ("full_qk", "All query/key channels for context"),
                    ("no_head_norm", "No per-head RMSNorm"), ("linear_rmsnorm", "Linear attention + per-head RMSNorm")):
        rows.append([name, fmt(mean(f"realiad/mechanism/lbr_{k}", R3), I + P)])
    for k, name in (("dla_self_value", "Self branch replaced by v_i"), ("dla_zero_subtraction", "No self subtraction")):
        rows.append([name + " (two runs)", fmt(mean(f"realiad/controls/{k}", R2), I + P)])
    table("Attention-mechanism controls for LBR on Real-IAD (mean over three runs unless noted)",
          ["Setting", "I_AUROC", "P_AP"], rows)

def t_highres():
    rows = []
    for det in ("dinomaly", "inpformer"):
        rows.append([f"HiAD + {det}"] + [fmt(run_mean(f"hiad/{det}_{d}_run1.csv"), I + P) for d in ("mvtec", "visa", "mpdd", "btad")])
    for k in ("baseline448", "lbr"):
        rows.append([f"Ours, {k}"] + [fmt(mean(f"benchmarks/{d}/{k}", R3), I + P) for d in ("mvtec", "visa", "mpdd", "btad")])
    table("Comparison with HiAD", ["Method"] + [f"{d} {m}" for d in ("MVTec AD", "VisA", "MPDD", "BTAD") for m in ("I_AUROC", "P_AP")], rows)
    rows = [["HiAD + dinomaly (one run)", fmt(run_mean("hiad/dinomaly_realiad_run1.csv"))],
            ["Ours, LBR", fmt(mean("realiad/main/lbr", R3))]]
    table("Comparison with HiAD on Real-IAD (HiAD + INP-Former not run)", ["Method"] + METRICS, rows)


def t_subsets():
    rows = []
    for c in (1, 2):
        for n in (47, 95, 190):
            a = run_mean(f"adnet/subsets/baseline448_chain{c}_n{n}.csv")
            b = run_mean(f"adnet/subsets/lbr_chain{c}_n{n}.csv")
            rows.append([str(c), str(n), fmt(a, I + P), fmt(b, I + P)])
    table("ADNet nested subsets, all categories of each subset (one run)", ["Chain", "Categories", "448 I_AUROC", "448 P_AP", "LBR I_AUROC", "LBR P_AP"], rows)


def category_values(rel, key):
    with open(os.path.join(ROOT, rel)) as f:
        return {r["category"]: 100 * float(r[key]) for r in csv.DictReader(f) if r["category"] != "MEAN"}


def t_subsets_core():
    cfg = os.path.join(os.path.dirname(ROOT), "configs", "adnet_subsets")
    rows = []
    for c in (1, 2):
        core = [l.strip() for l in open(os.path.join(cfg, f"chain{c}_n47.txt")) if l.strip()]
        for n in (47, 95, 190, 380):
            cells = [str(c), str(n)]
            for k in ("baseline448", "lbr"):
                files = [f"adnet/subsets/{k}_chain{c}_n{n}.csv"] if n < 380 else [f"adnet/{k}_run{i}.csv" for i in R3]
                vals = []
                for key in ("I_AUROC", "P_AP"):
                    per_run = [round(sum(category_values(f, key)[x] for x in core) / len(core), 2) for f in files]
                    vals.append(f"{sum(per_run) / len(per_run):.2f}")
                cells += vals
            rows.append(cells)
    table("ADNet nested subsets: mean over the 47 core categories of each chain "
          "(subset models: one run; 380 categories: mean over three runs)",
          ["Chain", "Training categories", "448 I_AUROC", "448 P_AP", "LBR I_AUROC", "LBR P_AP"], rows)


def t_assignment():
    """Validation-based split selection (output of tools/assignment_validation.py)."""
    import pandas as pd
    d = os.path.join(ROOT, "analysis", "assignment_validation")
    m = pd.read_csv(os.path.join(d, "withlatency_main.csv"))
    rows = []
    for _, r in m.iterrows():
        k = "none" if pd.isna(r["k_selected"]) else str(int(r["k_selected"]))
        rows.append([str(int(r["run"])), f"{r['delta']:g}", k, f"{r['sel_P_AP']:.2f}" if k != "none" else "-",
                     f"{r['k5_LBR_P_AP']:.2f}", f"{r['k8_448_P_AP']:.2f}", f"{r['k0_896_P_AP']:.2f}",
                     f"{r['sel_Q_small']:.1f}" if k != "none" else "-", f"{r['k5_LBR_Q_small']:.1f}", f"{r['k8_448_Q_small']:.1f}"])
    table("Split chosen on 15 validation categories, reported on the 15 test categories (latency budget 1.5 x uniform 896)",
          ["Run", "delta", "k chosen", "P_AP", "P_AP k=5", "P_AP 448", "P_AP 896", "Q", "Q k=5", "Q 448"], rows,
          note="k: number of layers, starting from layer 2, that read the 448 view (k = 5 is LBR). Q: recall (%) of defects "
               "covering at most one 448-grid token at a 1% false-positive rate. δ: largest allowed drop of Q below uniform 448 "
               "(points); inf = no constraint.")


def t_split_halves():
    """1,000 random halvings of the 30 Real-IAD categories; split k chosen by three-run mean P-AP on one half."""
    import numpy as np
    def cat_pap(f):
        return {r["category"]: float(r["P_AP"]) for r in csv.DictReader(open(os.path.join(ROOT, f))) if r["category"] != "MEAN"}
    src = {0: "realiad/main/uniform896", 5: "realiad/main/lbr", 8: "realiad/main/baseline448"}
    runs = {k: [cat_pap(f"{src.get(k, f'realiad/split/k{k}')}_run{r}.csv") for r in R3] for k in range(9)}
    cats = sorted(runs[5][0])
    m = np.array([[np.mean([runs[k][r][c] for r in range(3)]) for c in cats] for k in range(9)])
    rng, cnt = np.random.default_rng(0), np.zeros(9)
    for _ in range(1000):
        half = rng.permutation(len(cats))[:len(cats) // 2]
        cnt[int(np.argmax(m[:, half].mean(1)))] += 1
    table("Split chosen by P-AP on one half of the categories (1,000 random halvings; k = layers at 448)",
          ["k"] + [str(k) for k in range(9)], [["chosen (%)"] + [f"{100 * c / 1000:.1f}" for c in cnt]])


TABLES = {"main": t_main, "tradeoff": t_tradeoff, "resolution": t_resolution, "split": t_split,
          "benchmarks": t_benchmarks, "decoder": t_decoder, "ablation": t_ablation, "mechanism": t_mechanism, "highres": t_highres, "assignment": t_assignment, "split_halves": t_split_halves,
          "subsets": t_subsets, "subsets_core": t_subsets_core}


def main():
    global ROUNDING
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", choices=sorted(TABLES), default=None)
    ap.add_argument("--rounding", choices=["per_run", "none"], default="per_run")
    a = ap.parse_args()
    ROUNDING = a.rounding
    for name, fn in TABLES.items():
        if a.table in (None, name):
            fn()


if __name__ == "__main__":
    sys.exit(main())
