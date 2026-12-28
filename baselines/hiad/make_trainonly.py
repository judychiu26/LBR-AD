"""Create runs/run_dinomaly_trainonly.py inside a HiAD checkout.

The script is HiAD's runs/run_dinomaly.py with the built-in test inference at
the end removed; maps are exported afterwards with export_maps.py, one
category at a time, so that host memory stays bounded on Real-IAD.

    python baselines/hiad/make_trainonly.py --hiad_dir path/to/HiAD
"""

import argparse
import os

ap = argparse.ArgumentParser()
ap.add_argument("--hiad_dir", required=True)
a = ap.parse_args()
src = os.path.join(a.hiad_dir, "runs", "run_dinomaly.py")
dst = os.path.join(a.hiad_dir, "runs", "run_dinomaly_trainonly.py")
assert not os.path.exists(dst), f"{dst} exists"
s = open(src).read()
cut = "    evaluators = [\n        metrics_gpu.compute_imagewise_metrics_gpu,"
assert s.count(cut) == 1, "unexpected run_dinomaly.py (the inference block was not found exactly once)"
tail = s[s.index(cut):]
assert "trainer.inference(" in tail and "trainer.train(" not in tail, "unexpected run_dinomaly.py"
open(dst, "w").write(s[:s.index(cut)] + 'print("[TRAIN-ONLY DONE] skipped built-in test inference", flush=True)\n')
print("wrote", dst)
