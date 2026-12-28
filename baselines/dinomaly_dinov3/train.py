"""Dinomaly with a DINOv3 ViT-B/16 encoder on Real-IAD (multi-class), 448 input.

This is the Dinomaly reproduction reported in the paper: the original Dinomaly
recipe (ViTill with linear attention, layers 2-9 in two groups, batch 16,
50,000 iterations, StableAdamW with AMSGrad, hard-mined cosine loss with
p ramped to 0.9 over 1,000 iterations) with the DINOv2 encoder replaced by
DINOv3. Class and register tokens pass through the bottleneck and decoder, as
in Dinomaly, and are removed before scoring. Evaluation uses tools/test.py.

    python baselines/dinomaly_dinov3/train.py --data_root data/Real-IAD \
        --save_dir runs/realiad/dinomaly_dinov3_run1 --seed 1

Adapted from Dinomaly (https://github.com/guojiajeremy/Dinomaly), Apache-2.0.
"""

import argparse
import importlib.util
import math
import os
import random
import sys
import time
import warnings
from functools import partial

import numpy as np
import torch
import torch.nn as nn
from torch.nn.init import trunc_normal_

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from dinov3.hub.backbones import load_dinov3_model  # noqa: E402
from lbr.attention import LinearAttention  # noqa: E402
from lbr.blocks import Block, bMlp  # noqa: E402
from lbr.data import REALIAD_CATEGORIES, RealIADTrain, get_transforms  # noqa: E402
from lbr.evaluation import METRICS  # noqa: E402
from lbr.losses import hard_mined_cosine  # noqa: E402
from lbr.optim.stable_adamw import StableAdamW  # noqa: E402
from lbr.schedule import WarmCosineScheduler  # noqa: E402

warnings.filterwarnings("ignore")
TARGET_LAYERS = [2, 3, 4, 5, 6, 7, 8, 9]
GROUPS = [[0, 1, 2, 3], [4, 5, 6, 7]]


class DINOv3Blocks(nn.Module):
    """Gives DINOv3 the interface ViTill uses: prepare_tokens(x), blocks[i](x)."""

    def __init__(self, m):
        super().__init__()
        self.m = m
        self.num_register_tokens = m.n_storage_tokens
        self._rope = None
        self.blocks = [self._wrap(b) for b in m.blocks]          # plain list: parameters are registered once, in m

    def _wrap(self, b):
        return lambda x: b(x, self._rope)

    def prepare_tokens(self, x):
        x, (H, W) = self.m.prepare_tokens_with_masks(x)
        self._rope = self.m.rope_embed(H=H, W=W) if self.m.rope_embed is not None else None
        return x


class ViTill(nn.Module):
    """Dinomaly's ViTill (no neighbor masking, class token kept)."""

    def __init__(self, encoder, bottleneck, decoder, target_layers=TARGET_LAYERS, groups=GROUPS):
        super().__init__()
        self.encoder, self.bottleneck, self.decoder = encoder, bottleneck, decoder
        self.target_layers, self.groups = target_layers, groups

    def forward(self, x):
        x = self.encoder.prepare_tokens(x)
        en_list = []
        for i, blk in enumerate(self.encoder.blocks):
            if i > self.target_layers[-1]:
                continue
            with torch.no_grad():
                x = blk(x)
            if i in self.target_layers:
                en_list.append(x)
        side = int(math.sqrt(en_list[0].shape[1] - 1 - self.encoder.num_register_tokens))
        x = self.fuse(en_list)
        for blk in self.bottleneck:
            x = blk(x)
        de_list = []
        for blk in self.decoder:
            x = blk(x)
            de_list.append(x)
        de_list = de_list[::-1]
        en = [self.fuse([en_list[i] for i in g]) for g in self.groups]
        de = [self.fuse([de_list[i] for i in g]) for g in self.groups]
        r = 1 + self.encoder.num_register_tokens
        en = [e[:, r:, :].permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous() for e in en]
        de = [d[:, r:, :].permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous() for d in de]
        return en, de

    @staticmethod
    def fuse(feats):
        return torch.stack(feats, dim=1).mean(dim=1)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


@torch.no_grad()
def self_check(enc, wrap, device):
    """Layer outputs through the wrapper must match get_intermediate_layers."""
    x = torch.randn(2, 3, 448, 448, device=device)
    ref = enc.get_intermediate_layers(x, n=TARGET_LAYERS, norm=False, return_class_token=False)
    t, out = wrap.prepare_tokens(x), []
    for i, b in enumerate(wrap.blocks):
        if i > TARGET_LAYERS[-1]:
            break
        t = b(t)
        if i in TARGET_LAYERS:
            out.append(t[:, 1 + wrap.num_register_tokens:, :])
    return max((a - r).abs().max().item() for a, r in zip(out, ref))


def build(encoder_weight, device):
    enc = load_dinov3_model("dinov3_vitb16", layers_to_extract_from=TARGET_LAYERS,
                            pretrained_weight_path=encoder_weight).to(device).eval()
    for p in enc.parameters():
        p.requires_grad = False
    wrap = DINOv3Blocks(enc)
    return enc, wrap


def make_model(wrap, device):
    embed_dim, num_heads = 768, 12
    bottleneck = nn.ModuleList([bMlp(embed_dim, embed_dim * 4, embed_dim, drop=0.4)])
    decoder = nn.ModuleList([Block(embed_dim, num_heads, LinearAttention, mlp_ratio=4.0, qkv_bias=True,
                                   norm_layer=partial(nn.LayerNorm, eps=1e-8)) for _ in range(8)])
    model = ViTill(wrap, bottleneck, decoder)
    model.bottleneck.to(device)
    model.decoder.to(device)
    return model, nn.ModuleList([bottleneck, decoder])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--total_iters", type=int, default=50000)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--categories", default="", help="comma-separated subset (default: all 30)")
    ap.add_argument("--encoder_weight", default="weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth")
    ap.add_argument("--no_test", action="store_true")
    a = ap.parse_args()
    assert not os.path.exists(os.path.join(a.save_dir, "checkpoint.pth")), f"{a.save_dir}/checkpoint.pth exists"
    os.makedirs(a.save_dir, exist_ok=True)
    log = open(os.path.join(a.save_dir, "log.txt"), "a")

    def say(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    setup_seed(a.seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cats = a.categories.split(",") if a.categories else REALIAD_CATEGORIES
    tf, _ = get_transforms(512, 448)
    train_data = torch.utils.data.ConcatDataset([RealIADTrain(a.data_root, c, tf) for c in cats])
    loader = torch.utils.data.DataLoader(train_data, batch_size=a.batch_size, shuffle=True,
                                         num_workers=a.num_workers, drop_last=True)
    enc, wrap = build(a.encoder_weight, device)
    d = self_check(enc, wrap, device)
    say(f"wrapper vs get_intermediate_layers: max difference {d:.2e}")
    assert d < 1e-4, "self-check failed"
    model, trainable = make_model(wrap, device)
    for m in trainable.modules():
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    optimizer = StableAdamW([{"params": trainable.parameters()}], lr=2e-3, betas=(0.9, 0.999),
                            weight_decay=1e-4, amsgrad=True, eps=1e-10)
    sched = WarmCosineScheduler(optimizer, base_value=2e-3, final_value=2e-4, total_iters=a.total_iters, warmup_iters=100)
    say(f"train images {len(train_data)}  categories {len(cats)}  iterations {a.total_iters}  batch {a.batch_size}  seed {a.seed}")
    it, t0, losses = 0, time.time(), []
    while it < a.total_iters:
        trainable.train()
        for img in loader:
            en, de = model(img.to(device))
            p = min(0.9 * it / 1000, 0.9)
            loss = hard_mined_cosine(en, de, p=p, factor=0.1)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable.parameters(), max_norm=0.1)
            optimizer.step()
            sched.step()
            losses.append(loss.item())
            it += 1
            if it == 1 or it % 1000 == 0 or it == a.total_iters:
                if not math.isfinite(losses[-1]):
                    say("loss is NaN, stopping")
                    raise SystemExit(1)
                el = time.time() - t0
                say(f"iter {it}/{a.total_iters}  loss {np.mean(losses):.6f}  elapsed {el / 60:.1f} min")
                losses = []
            if it == a.total_iters:
                break
    torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("encoder.")},
               os.path.join(a.save_dir, "checkpoint.pth"))
    if a.no_test:
        return
    spec = importlib.util.spec_from_file_location("lbr_test", os.path.join(ROOT, "tools", "test.py"))
    test = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(test)
    trainable.eval()
    per_cat, per_img = test.evaluate(model, "realiad", a.data_root, cats, 448, 0.01, a.batch_size, a.num_workers,
                                     device=device)
    test.write_results(os.path.join(a.save_dir, "test"), per_cat, per_img)
    say("MEAN " + " ".join(f"{k} {100 * np.mean([r[1 + j] for r in per_cat]):.2f}" for j, k in enumerate(METRICS)))


if __name__ == "__main__":
    main()
