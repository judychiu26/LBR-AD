"""Inference cost of uniform 896, LBR and the averaging control (both views at every layer),
measured in one run under the conditions of tools/cost.py: batch 1, FP32, one preprocessed 896 input,
median latency over 200 timed runs after 30 warm-up runs, anomaly map and image score included.

Unlike tools/cost.py, the models are built and measured one at a time, so the peak memory of a row
contains the weights of that model only. "EE" rows stop the encoder after the deepest block that is
read (block 9; block 6 for the 448 view of LBR); the averaging control reads blocks 2-9 of both views,
so its early exit stops both views after block 9. Each early-exit model must give the same map as the
full encoder (checked before timing).

    python tools/cost_mix.py --weights weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth \
        --out results/analysis/inference_cost/cost_mix_rtx5090.txt
"""

import argparse
import gc
import os
import statistics
import sys
import time
import types

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lbr.evaluation import gaussian_kernel  # noqa: E402
from lbr.model import build_model  # noqa: E402
from tools.cost import early_exit  # noqa: E402

LAYERS = [2, 3, 4, 5, 6, 7, 8, 9]
U896 = {l: 896 for l in LAYERS}
LBR = {**{l: 448 for l in range(2, 7)}, **{l: 896 for l in (7, 8, 9)}}
CONFIGS = [("uniform 896", dict(layer_res=U896)),
           ("LBR (2-6 at 448, 7-9 at 896)", dict(layer_res=LBR)),
           ("both views at every layer", dict(layer_res=U896, mix_views=True, mix_low_res=448))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--weights", default="weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert not os.path.exists(a.out), f"{a.out} exists"
    dev = "cuda:0"
    torch.backends.cudnn.benchmark = False
    lines = []

    def P(s):
        print(s, flush=True)
        lines.append(str(s))

    gk = gaussian_kernel(5, 4).to(dev)

    def amap(m, x):
        en, de = m(x)
        maps = [F.interpolate((1 - F.cosine_similarity(e, d, dim=1)).unsqueeze(1), size=256, mode="bilinear",
                              align_corners=False) for e, d in zip(en, de)]
        return gk(torch.stack(maps, 0).mean(0))

    def score(mp):
        return torch.topk(mp.flatten(1), int(256 * 256 * 0.01), dim=1)[0].mean(1)

    torch.manual_seed(0)
    x896 = torch.randn(1, 3, 896, 896, device=dev)
    P(f"torch {torch.__version__}  GPU {torch.cuda.get_device_name(0)}  iters {a.iters} warmup {a.warmup}  batch 1  fp32")

    from torch.utils.flop_counter import FlopCounterMode
    for name, cfg in CONFIGS:
        torch.manual_seed(0)
        full = build_model(dict(cfg, encoder_weight=a.weights, recipe="realiad")).to(dev).eval()
        ee = build_model(dict(cfg, encoder_weight=a.weights, recipe="realiad"))
        ee.load_state_dict(full.state_dict())
        ee.encoder._get_intermediate_layers_not_chunked = types.MethodType(early_exit, ee.encoder)
        ee = ee.to(dev).eval()
        with torch.inference_mode():
            d = (amap(full, x896) - amap(ee, x896)).abs().max().item()
        P(f"[check] early exit, {name}: max |map difference| = {d:.3e}")
        assert d < 1e-4
        n_all = sum(p.numel() for p in full.parameters()) / 1e6
        n_train = sum(p.numel() for p in list(full.bottleneck.parameters()) + list(full.decoder.parameters())) / 1e6
        for tag, m, other in (("", full, ee), (" EE", ee, full)):
            other.cpu()                                      # one model on the GPU at a time
            m.to(dev)
            gc.collect()
            torch.cuda.empty_cache()

            def f():
                mp = amap(m, x896)
                return score(mp), mp
            with torch.inference_mode():
                for _ in range(a.warmup):
                    f()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                ts = []
                for _ in range(a.iters):
                    t0 = time.perf_counter()
                    f()
                    torch.cuda.synchronize()
                    ts.append((time.perf_counter() - t0) * 1e3)
                peak = torch.cuda.max_memory_allocated() / 2 ** 20
            with torch.inference_mode(), FlopCounterMode(display=False) as fc:
                f()
            gmac = fc.get_total_flops() / 2 / 1e9
            P(f"{name + tag:36s} median {statistics.median(ts):7.2f} ms  p90 {sorted(ts)[int(0.9 * len(ts)) - 1]:7.2f} ms  "
              f"GMACs {gmac:7.1f}  peak {peak:7.0f} MiB  params {n_all:6.1f} M  trained {n_train:5.1f} M")
        del full, ee
        gc.collect()
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
