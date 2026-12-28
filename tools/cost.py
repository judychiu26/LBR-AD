"""Inference cost per preprocessed image (batch 1, FP32): median latency over
200 timed runs after 30 warm-up runs (anomaly map and image score included),
multiply-accumulate operations, peak GPU memory and parameter counts.

Rows: uniform 448, 672 and 896, LBR, and a two-model system that takes the
image score from the 448 model and the map from the 896 model (sequential and
on two CUDA streams). "EE" rows stop the encoder after the deepest block that
is read (block 9; block 6 for the 448 view of LBR), which gives identical maps.

    python tools/cost.py --out results/analysis/cost.txt
"""

import argparse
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

LAYERS = [2, 3, 4, 5, 6, 7, 8, 9]
ASSIGN = {"448": {l: 448 for l in LAYERS}, "672": {l: 672 for l in LAYERS}, "896": {l: 896 for l in LAYERS},
          "lbr": {**{l: 448 for l in range(2, 7)}, **{l: 896 for l in (7, 8, 9)}}}


def early_exit(self, x, n=1):
    """DinoVisionTransformer._get_intermediate_layers_not_chunked that stops after the deepest requested block."""
    x, (H, W) = self.prepare_tokens_with_masks(x)
    output, total = [], len(self.blocks)
    take = range(total - n, total) if isinstance(n, int) else n
    last = max(take)
    for i, blk in enumerate(self.blocks):
        rope = self.rope_embed(H=H, W=W) if self.rope_embed is not None else None
        x = blk(x, rope)
        if i in take:
            output.append(x)
        if i == last:
            break
    return output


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

    def build(assign, ee=False):
        # Real-IAD configuration (the reported latencies include the evaluation of the unused gate MLP).
        m = build_model(dict(layer_res=assign, encoder_weight=a.weights, recipe="realiad"))
        if ee:
            m.encoder._get_intermediate_layers_not_chunked = types.MethodType(early_exit, m.encoder)
        return m.to(dev).eval()

    gk = gaussian_kernel(5, 4).to(dev)

    def amap(m, x):
        en, de = m(x)
        maps = [F.interpolate((1 - F.cosine_similarity(e, d, dim=1)).unsqueeze(1), size=256, mode="bilinear",
                              align_corners=False) for e, d in zip(en, de)]
        return gk(torch.stack(maps, 0).mean(0))

    def score(mp):
        return torch.topk(mp.flatten(1), int(256 * 256 * 0.01), dim=1)[0].mean(1)

    def resize(x, r):
        return F.interpolate(x, size=r, mode="bilinear", align_corners=False, antialias=True)

    torch.manual_seed(0)
    x896 = torch.randn(1, 3, 896, 896, device=dev)
    x448, x672 = resize(x896, 448), resize(x896, 672)          # inputs prepared outside the timed region
    M = {k: build(v) for k, v in ASSIGN.items()}
    M_EE = {k: build(v, True) for k, v in ASSIGN.items()}
    for k in M_EE:
        M_EE[k].load_state_dict(M[k].state_dict())
    for G in (M, M_EE):                                        # one shared frozen encoder
        for k in ("672", "896", "lbr"):
            G[k].encoder = G["448"].encoder
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()

    def single(k, mm):
        x = {"448": x448, "672": x672}.get(k, x896)

        def f():
            mp = amap(mm[k], x)
            return score(mp), mp
        return f

    def two_seq(mm):
        def f():
            s = score(amap(mm["448"], x448))
            return s, amap(mm["896"], x896)
        return f

    def two_par(mm):
        def f():
            cur = torch.cuda.current_stream()
            s1.wait_stream(cur)
            s2.wait_stream(cur)
            with torch.cuda.stream(s1):
                s = score(amap(mm["448"], x448))
            with torch.cuda.stream(s2):
                mp = amap(mm["896"], x896)
            cur.wait_stream(s1)
            cur.wait_stream(s2)
            return s, mp
        return f

    rows_cfg = [("448 model", single("448", M), [M["448"]]),
                ("uniform 672", single("672", M), [M["672"]]),
                ("uniform 896", single("896", M), [M["896"]]),
                ("layer-wise", single("lbr", M), [M["lbr"]]),
                ("two-model seq (448 score + 896 map)", two_seq(M), [M["448"], M["896"]]),
                ("two-model par (2 CUDA streams)", two_par(M), [M["448"], M["896"]]),
                ("448 model EE (to block 9)", single("448", M_EE), [M_EE["448"]]),
                ("uniform 672 EE (to block 9)", single("672", M_EE), [M_EE["672"]]),
                ("uniform 896 EE (to block 9)", single("896", M_EE), [M_EE["896"]]),
                ("layer-wise EE (448 to 6, 896 to 9)", single("lbr", M_EE), [M_EE["lbr"]]),
                ("two-model seq EE", two_seq(M_EE), [M_EE["448"], M_EE["896"]]),
                ("two-model par EE", two_par(M_EE), [M_EE["448"], M_EE["896"]])]

    P(f"torch {torch.__version__}  GPU {torch.cuda.get_device_name(0)}  iters {a.iters} warmup {a.warmup}  batch 1  fp32")
    with torch.inference_mode():
        for k in M:
            x = {"448": x448, "672": x672}.get(k, x896)
            d = (amap(M[k], x) - amap(M_EE[k], x)).abs().max().item()
            P(f"[check] early exit {k}: max |map difference| = {d:.3e}")
            assert d < 1e-4

    def uniq(ps):
        return sum({id(p): p.numel() for p in ps}.values()) / 1e6

    for name, f, mods in rows_cfg:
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
        from torch.utils.flop_counter import FlopCounterMode
        with torch.inference_mode(), FlopCounterMode(display=False) as fc:
            f()
        gmac = fc.get_total_flops() / 2 / 1e9
        n_all = uniq([p for m in mods for p in m.parameters()])
        n_train = uniq([p for m in mods for p in list(m.bottleneck.parameters()) + list(m.decoder.parameters())])
        P(f"{name:38s} median {statistics.median(ts):7.2f} ms  p90 {sorted(ts)[int(0.9 * len(ts)) - 1]:7.2f} ms  "
          f"GMACs {gmac:7.1f}  peak {peak:7.0f} MiB  params {n_all:6.1f} M  trained {n_train:5.1f} M")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
