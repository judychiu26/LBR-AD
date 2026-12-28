"""Split MANTA-Tiny into single views.

Every MANTA-Tiny image holds five 256 x 256 views of one object side by side
(256 x 1280). Each view becomes a separate image in the folder layout:
    <dst>/<domain>/<category>/{train/good, test/<type>, ground_truth/<type>}/<stem>_v{1..5}.png
A view of a defective object is defective if its part of the mask has any
defect pixel (> 127); otherwise it is placed in test/good and evaluated as
normal. Also writes <dst>/views_index.csv (source image, view, original and
assigned type, defect pixels) and <dst>/categories.txt.

    python tools/prepare_manta_views.py --src data/MANTA_tiny --dst data/MANTA_tiny_views
"""

import argparse
import csv
import glob
import os

import numpy as np
from PIL import Image

DOMAINS = ["agriculture", "electronics", "groceries", "mechanics", "medicine"]
N_VIEWS, SIDE = 5, 256


def views(im):
    return [im.crop((k * SIDE, 0, (k + 1) * SIDE, im.size[1])) for k in range(N_VIEWS)]


def save(im, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    im.save(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    assert not os.path.exists(a.dst), f"{a.dst} exists"
    rows, cats = [], []
    cnt = {"train": 0, "test_good_object": 0, "test_good_view_of_defective_object": 0, "test_defective": 0}
    for d in DOMAINS:
        for c in sorted(os.listdir(os.path.join(a.src, d))):
            base = os.path.join(a.src, d, c)
            if not os.path.isdir(os.path.join(base, "train")):
                continue
            cats.append(f"{d}/{c}")
            out = os.path.join(a.dst, d, c)
            for p in sorted(glob.glob(os.path.join(base, "train", "good", "*"))):
                im = Image.open(p).convert("RGB")
                assert im.size == (N_VIEWS * SIDE, SIDE), (p, im.size)
                st = os.path.splitext(os.path.basename(p))[0]
                for k, v in enumerate(views(im), 1):
                    save(v, os.path.join(out, "train", "good", f"{st}_v{k}.png"))
                    cnt["train"] += 1
            for t in sorted(os.listdir(os.path.join(base, "test"))):
                for p in sorted(glob.glob(os.path.join(base, "test", t, "*"))):
                    im = Image.open(p).convert("RGB")
                    assert im.size == (N_VIEWS * SIDE, SIDE), (p, im.size)
                    st = os.path.splitext(os.path.basename(p))[0]
                    src = os.path.relpath(p, a.src)
                    if t == "good":
                        for k, v in enumerate(views(im), 1):
                            save(v, os.path.join(out, "test", "good", f"{st}_v{k}.png"))
                            cnt["test_good_object"] += 1
                            rows.append([f"{d}/{c}", src, k, "good", "good", 0])
                        continue
                    mp = os.path.join(base, "ground_truth", t, os.path.basename(p))
                    assert os.path.exists(mp), f"missing mask {mp}"
                    m = np.array(Image.open(mp).convert("L")) > 127
                    for k, v in enumerate(views(im), 1):
                        mv = m[:, (k - 1) * SIDE:k * SIDE]
                        n = int(mv.sum())
                        if n > 0:
                            save(v, os.path.join(out, "test", t, f"{st}_v{k}.png"))
                            save(Image.fromarray((mv * 255).astype(np.uint8)), os.path.join(out, "ground_truth", t, f"{st}_v{k}.png"))
                            cnt["test_defective"] += 1
                            rows.append([f"{d}/{c}", src, k, t, t, n])
                        else:
                            save(v, os.path.join(out, "test", "good", f"{st}_v{k}.png"))
                            cnt["test_good_view_of_defective_object"] += 1
                            rows.append([f"{d}/{c}", src, k, t, "good", 0])
    with open(os.path.join(a.dst, "views_index.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "source_image", "view", "source_type", "view_type", "defect_pixels"])
        w.writerows(rows)
    open(os.path.join(a.dst, "categories.txt"), "w").write("\n".join(cats) + "\n")
    print(f"categories {len(cats)}; " + ", ".join(f"{k} {v}" for k, v in cnt.items()))


if __name__ == "__main__":
    main()
