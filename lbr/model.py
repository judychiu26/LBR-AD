"""Layer-wise Bi-resolution Reconstruction (LBR).

A frozen DINOv3 ViT-B/16 encoder reads the same center crop at two
resolutions. Each target layer takes its features from the view assigned to it
(`layer_res`); features of the lower-resolution view are bilinearly resampled to
the token grid of the decoder. Patch tokens are recentered by the class token of
their layer and passed through a frozen per-layer LayerNorm (the context-aware
layer calibrator, CLC). The fused features feed a dropout bottleneck and an
eight-block decoder of differential linear attention; two groups of layers are
reconstructed (layers 2-5 and 6-9 by default).

With every layer at the same resolution the model reduces to the
single-resolution baseline.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from dinov3.hub.backbones import load_dinov3_model

from .attention import DifferentialLinearAttention, LinearAttention
from .blocks import Block, CheckpointedBlock, bMlp

PATCH = 16
TARGET_LAYERS = [2, 3, 4, 5, 6, 7, 8, 9]
DEFAULT_GROUPS = [[0, 1, 2, 3], [4, 5, 6, 7]]


def parse_layer_res(spec):
    """'2:448,3:448,...,9:896' -> {2: 448, ..., 9: 896}."""
    if isinstance(spec, dict):
        return {int(k): int(v) for k, v in spec.items()}
    return {int(a): int(b) for a, b in (kv.split(":") for kv in spec.split(","))}


def resample_tokens(f, side):
    """Bilinearly resample [B, s*s, C] patch tokens to a side x side grid."""
    B, N, C = f.shape
    s = int(round(math.sqrt(N)))
    if s == side:
        return f
    f = F.interpolate(f.transpose(1, 2).reshape(B, C, s, s), size=(side, side), mode="bilinear", align_corners=False)
    return f.reshape(B, C, side * side).transpose(1, 2).contiguous()


class LBR(nn.Module):
    """Reconstruction model with a per-layer input resolution.

    Args:
        layer_res: {layer index: resolution of the view it reads}. Views other than
            the input are resized from the input crop.
        input_res: side of the input crop (default: the highest resolution in
            `layer_res`; set it only for the decoder-grid controls).
        grid_res: resolution whose token grid the decoder operates on
            (default: the highest resolution in `layer_res`).
        clc: "per_layer" (recenter, LayerNorm per layer, then average; default),
            "after_fusion" (recenter, average, then a parameter-free LayerNorm) or
            "none" (recentering only).
        mix_views: if True, every layer averages the calibrated features of both
            views (`mix_low_res`, default 448, and the input resolution) instead of
            using one view.
        groups: indices into the target layers that form the reconstruction groups.
    """

    def __init__(self, encoder, bottleneck, decoder, layer_res, input_res=None, grid_res=None, target_layers=TARGET_LAYERS,
                 groups=DEFAULT_GROUPS, clc="per_layer", use_recenter=True, mix_views=False, mix_low_res=448,
                 clc_projection=False):
        super().__init__()
        assert clc in ("per_layer", "after_fusion", "none"), clc
        self.encoder = encoder
        self.bottleneck = bottleneck
        self.decoder = decoder
        self.target_layers = list(target_layers)
        self.layer_res = parse_layer_res(layer_res)
        assert sorted(self.layer_res) == sorted(self.target_layers), self.layer_res
        self.input_res = int(input_res or max(self.layer_res.values()))
        self.grid_res = int(grid_res or self.input_res)
        self.groups = [list(g) for g in groups]
        self.clc_mode = clc
        self.use_recenter = use_recenter
        self.mix_views = mix_views
        self.mix_low_res = mix_low_res
        self.output_mode = "two_group"
        self.embed_dim = getattr(encoder, "embed_dim", 768)

        # Per-layer calibrators. With `clc_projection` each LayerNorm is followed by a
        # frozen linear projection fixed at the identity (see `build_model`, recipe
        # "realiad"); the "after_fusion" control keeps these modules but does not use them.
        def calibrator():
            ln = nn.LayerNorm(self.embed_dim)
            return nn.Sequential(ln, nn.Linear(self.embed_dim, self.embed_dim)) if clc_projection else ln
        make = clc == "per_layer" or (clc == "after_fusion" and clc_projection)
        self.clc = nn.ModuleList([calibrator() for _ in self.target_layers]) if make else None
        # Frozen fusion weights: softmax of zeros, i.e. a uniform average of the layers.
        self.layer_weights = nn.Parameter(torch.zeros(len(self.target_layers)))

    # ------------------------------------------------------------------ features
    def _patch_tokens(self, x, layers):
        out = []
        for p, c in self.encoder.get_intermediate_layers(x, n=layers, norm=False, return_class_token=True):
            out.append(p - c.unsqueeze(1) if self.use_recenter else p)
        return out

    def encoder_features(self, x):
        """Recentered patch tokens of every target layer on the decoder grid."""
        assert x.shape[-1] == self.input_res, f"expected a {self.input_res} input, got {x.shape[-1]}"
        side = self.grid_res // PATCH
        if self.mix_views:
            x_low = F.interpolate(x, size=self.mix_low_res, mode="bilinear", align_corners=False, antialias=True)
            views = [[resample_tokens(f, side) for f in self._patch_tokens(xr, self.target_layers)]
                     for xr in (x_low, x)]
            return list(zip(views[0], views[1]))
        feats = {}
        for r in sorted(set(self.layer_res.values())):
            xr = x if r == self.input_res else F.interpolate(x, size=r, mode="bilinear", align_corners=False,
                                                             antialias=True)
            layers = [l for l in self.target_layers if self.layer_res[l] == r]
            for l, f in zip(layers, self._patch_tokens(xr, layers)):
                feats[l] = f
        return [resample_tokens(feats[l], side) for l in self.target_layers]

    def calibrate(self, feats):
        if self.mix_views:
            if self.clc_mode != "per_layer":
                return [0.5 * (a + b) for a, b in feats]
            return [0.5 * (self.clc[i](a) + self.clc[i](b)) for i, (a, b) in enumerate(feats)]
        if self.clc_mode != "per_layer":
            return feats
        return [self.clc[i](f) for i, f in enumerate(feats)]

    @staticmethod
    def _average(feats):
        return torch.stack(feats, dim=1).mean(dim=1)

    @staticmethod
    def _norm(t):
        return F.layer_norm(t, (t.shape[-1],), eps=1e-5)

    # ------------------------------------------------------------------ forward
    def forward(self, x):
        with torch.no_grad():
            en_list = self.encoder_features(x)
        en_list = self.calibrate(en_list)

        w = F.softmax(self.layer_weights, dim=0).view(1, -1, 1, 1)
        fused = (torch.stack(en_list, dim=1) * w).sum(dim=1)
        if self.clc_mode == "after_fusion":
            fused = self._norm(fused)

        h = fused
        for blk in self.bottleneck:
            h = blk(h)
        de_list = []
        for blk in self.decoder:
            h = blk(h)
            de_list.append(h)
        de_list = de_list[::-1]       # the deepest decoder block reconstructs the shallowest group

        side = int(math.sqrt(fused.shape[1]))
        if self.clc_mode == "after_fusion":
            en = [self._norm(self._average([en_list[i] for i in g])) for g in self.groups]
        else:
            en = [self._average([en_list[i] for i in g]) for g in self.groups]
        de = [self._average([de_list[i] for i in g]) for g in self.groups]
        to_map = lambda t: t.permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous()
        return [to_map(e) for e in en], [to_map(d) for d in de]


# ---------------------------------------------------------------------- builder
def build_model(cfg, device="cpu", checkpointing=False):
    """Build an LBR model from a config namespace/dict.

    Recognized keys (defaults in brackets): encoder_name [dinov3_vitb16],
    encoder_weight [None], layer_res [required], input_res [None], grid_res [None],
    attention [dla | linear | linear_rmsnorm], lambda_mode [fixed],
    lambda_value [0.5], dla_variant [default], clc [per_layer],
    use_recenter [True], groups [2-5 / 6-9], mix_views [False],
    recipe [folder | realiad].

    The two recipes mirror the two code paths that produced the reported runs and
    give identical outputs:
      realiad (Real-IAD, Real-IAD Variety): each CLC LayerNorm is followed by a
        frozen linear projection fixed at the identity, and the gate MLP of DLA
        stays registered and is evaluated although its output is not used when
        lambda is fixed.
      folder (MVTec AD, VisA, MPDD, BTAD, MVTec AD 2, ADNet, MANTA-Tiny): neither.
    They differ only in initialization bookkeeping (random numbers consumed, and
    DINO's inverse-CDF truncated normal for realiad versus
    torch.nn.init.trunc_normal_ for folder), in parameter count and in compute.
    """
    get = (lambda k, d=None: cfg.get(k, d)) if isinstance(cfg, dict) else (lambda k, d=None: getattr(cfg, k, d))
    encoder_name = get("encoder_name", "dinov3_vitb16")
    assert encoder_name == "dinov3_vitb16", "all reported models use DINOv3 ViT-B/16"
    embed_dim, num_heads = 768, 12
    recipe = get("recipe", "folder")
    assert recipe in ("folder", "realiad"), recipe

    encoder = load_dinov3_model(encoder_name, layers_to_extract_from=TARGET_LAYERS,
                                pretrained_weight_path=get("encoder_weight"))
    bottleneck = nn.ModuleList([bMlp(embed_dim, embed_dim * 4, embed_dim, drop=0.4)])

    attention = get("attention", "dla")
    if attention == "dla":
        lam_mode = get("lambda_mode", "fixed")
        attn = lambda dim, **kw: DifferentialLinearAttention(
            dim, lambda_mode=lam_mode, lambda_value=get("lambda_value", 0.5),
            variant=get("dla_variant", "default"), keep_lambda_mlp=(recipe == "realiad"), **kw)
    elif attention == "linear":
        attn = LinearAttention
    elif attention == "linear_rmsnorm":
        attn = lambda dim, **kw: LinearAttention(dim, head_norm=True, **kw)
    else:
        raise ValueError(attention)
    block_cls = CheckpointedBlock if checkpointing else Block
    norm = lambda dim: nn.LayerNorm(dim, eps=1e-8)
    decoder = nn.ModuleList([block_cls(embed_dim, num_heads, attn, mlp_ratio=4.0, qkv_bias=True, norm_layer=norm)
                             for _ in range(8)])

    model = LBR(encoder, bottleneck, decoder, layer_res=get("layer_res"), input_res=get("input_res"),
                grid_res=get("grid_res"),
                groups=get("groups", DEFAULT_GROUPS), clc=get("clc", "per_layer"),
                use_recenter=get("use_recenter", True), mix_views=get("mix_views", False),
                mix_low_res=get("mix_low_res", 448), clc_projection=(recipe == "realiad"))
    if model.clc is not None:                 # frozen: identity LayerNorm affine and identity projection
        for m in model.clc.modules():
            if isinstance(m, nn.Linear):
                nn.init.eye_(m.weight)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
    return model.to(device)


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    """Truncated normal by inverse-CDF sampling, as implemented in DINO.

    Used by the "realiad" recipe; the "folder" recipe uses
    `torch.nn.init.trunc_normal_`, whose sampling differs between PyTorch releases.
    """
    def norm_cdf(x):
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0
    with torch.no_grad():
        lo, hi = norm_cdf((a - mean) / std), norm_cdf((b - mean) / std)
        tensor.uniform_(2 * lo - 1, 2 * hi - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


def init_trainable(modules, recipe="folder"):
    """Truncated-normal initialization of the bottleneck and decoder (std 0.01, [-0.03, 0.03])."""
    tn = trunc_normal_ if recipe == "realiad" else nn.init.trunc_normal_
    for m in modules.modules():
        if isinstance(m, nn.Linear):
            tn(m.weight, std=0.01, a=-0.03, b=0.03)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


# ------------------------------------------------------------------- checkpoints
def load_checkpoint(model, path):
    """Load trained weights; accepts checkpoints written by this code and by the
    earlier training scripts (whose calibrators were named `adapters` or
    `clc_calibrators`)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    out = {}
    for k, v in sd.items():
        if k.startswith("adapters."):
            k = "clc." + k[len("adapters."):]
        elif k.startswith("clc_calibrators."):
            k = "clc." + k[len("clc_calibrators."):]
        out[k] = v
    own = model.state_dict()
    if not any(k.startswith("encoder.") for k in out):  # checkpoints of this code omit the frozen encoder
        out.update({k: v for k, v in own.items() if k.startswith("encoder.")})
    model.load_state_dict(out, strict=True)
    return ck
