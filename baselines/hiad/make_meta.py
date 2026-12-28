"""Write HiAD meta files (jsonl) for one dataset; no image is copied or changed.

    python baselines/hiad/make_meta.py --dataset realiad --data_root data/Real-IAD --out hiad_data/RealIAD
    python baselines/hiad/make_meta.py --dataset folder  --data_root data/MVTec    --out hiad_data/MVTec

Output: <out>/<category>/{train,test}.jsonl and <out>/uni/{train,test}.jsonl
(all categories together, the multi-class setting). File names are written as
absolute paths, which HiAD uses as given.

Real-IAD: the official full split of realiad_jsons; an image is normal when its
anomaly_class equals meta.normal_class. Folder layout: train/good (or ok) for
training; test/<type> with masks in ground_truth/<type>.
"""

import argparse
import glob
import json
import os

NORMAL = ("good", "ok")
IMG = (".png", ".jpg", ".jpeg", ".bmp", ".JPG", ".PNG")


def realiad_rows(root):
    js = os.path.join(root, "realiad_jsons", "realiad_jsons")
    img = os.path.join(root, "realiad_1024")
    files = sorted(glob.glob(os.path.join(js, "*.json")))
    assert len(files) == 30, f"expected 30 category files in {js}, found {len(files)}"
    for fp in files:
        d = json.load(open(fp))
        pre, ok = d["meta"]["prefix"], d["meta"]["normal_class"]
        rows = {"train": [], "test": []}
        for split in rows:
            for s in d[split]:
                p = os.path.join(img, pre, s["image_path"])
                if s["anomaly_class"] == ok:
                    rows[split].append(dict(filename=p, clsname=s["category"], label=0, label_name="good"))
                else:
                    assert split == "test", f"anomalous image in train: {p}"
                    rows[split].append(dict(filename=p, mask=os.path.join(img, pre, s["mask_path"]),
                                            clsname=s["category"], label=1, label_name=s["anomaly_class"]))
        yield rows["train"][0]["clsname"], rows


def folder_rows(root):
    def imgs(d):
        return sorted(f for f in glob.glob(os.path.join(d, "*")) if f.endswith(IMG))

    def find_mask(cr, typ, path):
        stem = os.path.splitext(os.path.basename(path))[0]
        for c in (f"{stem}_mask.png", f"{stem}.png", f"{stem}.bmp", f"{stem}_mask.bmp"):
            p = os.path.join(cr, "ground_truth", typ, c)
            if os.path.exists(p):
                return p
        raise FileNotFoundError(f"mask not found for {path}")

    for c in sorted(c for c in os.listdir(root) if os.path.isdir(os.path.join(root, c, "train"))):
        cr = os.path.join(root, c)
        rows = {"train": [], "test": []}
        for t in sorted(os.listdir(os.path.join(cr, "train"))):
            assert t in NORMAL, f"unexpected train folder {cr}/train/{t}"
            rows["train"] += [dict(filename=p, clsname=c, label=0, label_name="good") for p in imgs(os.path.join(cr, "train", t))]
        for t in sorted(os.listdir(os.path.join(cr, "test"))):
            for p in imgs(os.path.join(cr, "test", t)):
                if t in NORMAL:
                    rows["test"].append(dict(filename=p, clsname=c, label=0, label_name="good"))
                else:
                    rows["test"].append(dict(filename=p, mask=find_mask(cr, t, p), clsname=c, label=1, label_name=t))
        yield c, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["realiad", "folder"])
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = os.path.abspath(a.data_root)
    assert not os.path.exists(a.out), f"{a.out} exists"
    uni = {"train": [], "test": []}
    missing = 0
    for cat, rows in (realiad_rows(root) if a.dataset == "realiad" else folder_rows(root)):
        os.makedirs(os.path.join(a.out, cat))
        for split in ("train", "test"):
            missing += sum(not os.path.isfile(r["filename"]) + ("mask" in r and not os.path.isfile(r["mask"])) for r in rows[split])
            with open(os.path.join(a.out, cat, f"{split}.jsonl"), "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows[split])
            uni[split] += rows[split]
        print(f"{cat:20s} train {len(rows['train']):5d}  test {len(rows['test']):5d}  "
              f"anomalous {sum(r['label'] for r in rows['test']):5d}")
    os.makedirs(os.path.join(a.out, "uni"))
    for split in ("train", "test"):
        with open(os.path.join(a.out, "uni", f"{split}.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in uni[split])
    print(f"TOTAL train {len(uni['train'])}  test {len(uni['test'])}  missing files {missing}")
    if a.dataset == "realiad":
        assert (len(uni["train"]), len(uni["test"])) == (36465, 114585), "counts differ from the official split"
    assert missing == 0, "some image or mask files are missing"


if __name__ == "__main__":
    main()
